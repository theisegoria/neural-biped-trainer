import Foundation

/// Biped locomotion environments on MuJoCo, stepped in parallel.
///
/// Each environment has its own model copy (for domain randomisation), simulation data and random stream, split
/// from the seed by environment index, so results do not depend on the thread count. Actions are one value in
/// [-1, 1] per actuator, mapped to PD targets around the default pose. Environments reset themselves: a fall sets
/// `terminated`, the time limit or a physics instability sets `truncated`, and either fills `finalObservations`.
///
/// Like every `VectorEnvironment`, one caller at a time: do not call into it while a step is running.
public final class BipedVectorEnvironment: VectorEnvironment {
    public let environmentCount: Int
    public let observationCount: Int
    public let actionCount: Int
    /// Where each part of an observation lives.
    public let layout: ObservationLayout
    public let configuration: BipedEnvironmentConfiguration
    /// Action dimensions that mirror each other, from `CharacterRoles.mirrorPairs`.
    public let mirroredActionPairs: [MirroredActionPair]
    /// Seconds per control step.
    public let controlTimestep: Double
    /// Worker threads stepping the environments.
    public var threadCount: Int { pool.threadCount }
    /// Strength of the balance assist, changeable between steps (see `BipedEnvironmentConfiguration.assistStrength`).
    public var assistStrength: Double {
        didSet { precondition(assistStrength >= 0 && assistStrength.isFinite, "assistStrength must be zero or positive") }
    }

    private let instances: [EnvironmentInstance]
    private let pool: WorkerPool
    private let job: EnvironmentJob

    func push(environment: Int, force: SIMD3<Double>) {
        instances[environment].push(force)
    }

    /// Builds `environmentCount` environments of `model` (which is copied, not retained).
    /// - Parameter threadCount: worker threads; defaults to the number of performance cores.
    public convenience init(model: MuJoCoModel, roles: CharacterRoles,
                configuration: BipedEnvironmentConfiguration = BipedEnvironmentConfiguration(),
                environmentCount: Int, threadCount: Int = ProcessorInfo.performanceCoreCount) throws {
        try self.init(model: model, roles: roles, configuration: configuration, environmentCount: environmentCount,
                      threadCount: threadCount, additionalCourses: [])
    }

    init(model: MuJoCoModel, roles: CharacterRoles, configuration: BipedEnvironmentConfiguration,
         environmentCount: Int, threadCount: Int, additionalCourses: [(MuJoCoModel, BipedEnvironmentConfiguration)]) throws {
        guard environmentCount > 0 else { throw BipedError("environmentCount must be at least 1.") }
        let settings = try EnvironmentSettings(model: model, roles: roles, configuration: configuration)
        self.environmentCount = environmentCount
        self.configuration = configuration
        layout = settings.layout
        observationCount = settings.layout.count
        actionCount = settings.topology.actuatedJoints.count
        mirroredActionPairs = settings.topology.mirroredActionPairs
        controlTimestep = settings.controlTimestep
        assistStrength = configuration.assistStrength
        var worlds = [(model, settings)]
        for (course, setup) in additionalCourses {
            let other = try EnvironmentSettings(model: course, roles: roles, configuration: setup)
            guard other.layout == settings.layout, other.controlTimestep == settings.controlTimestep,
                  other.topology.actuatedJoints.count == settings.topology.actuatedJoints.count else {
                throw BipedError("The training courses have incompatible controls.")
            }
            worlds.append((course, other))
        }
        instances = try (0..<environmentCount).map { index in
            let (original, setup) = worlds[index % worlds.count]
            return try EnvironmentInstance(settings: setup, original: original)
        }
        pool = WorkerPool(threadCount: min(max(1, threadCount), environmentCount))
        job = EnvironmentJob(instances: instances, observationCount: observationCount, actionCount: actionCount)
    }

    /// Loads the model from an MJCF file and builds the environments.
    public convenience init(contentsOf url: URL, roles: CharacterRoles,
                            configuration: BipedEnvironmentConfiguration = BipedEnvironmentConfiguration(),
                            environmentCount: Int, threadCount: Int = ProcessorInfo.performanceCoreCount) throws {
        try self.init(model: MuJoCoModel(contentsOf: url), roles: roles, configuration: configuration,
                      environmentCount: environmentCount, threadCount: threadCount)
    }

    /// Compiles the model from an MJCF string and builds the environments.
    public convenience init(xml: String, roles: CharacterRoles,
                            configuration: BipedEnvironmentConfiguration = BipedEnvironmentConfiguration(),
                            environmentCount: Int, threadCount: Int = ProcessorInfo.performanceCoreCount) throws {
        try self.init(model: MuJoCoModel(xml: xml), roles: roles, configuration: configuration,
                      environmentCount: environmentCount, threadCount: threadCount)
    }

    /// Spreads the time limits of the first episodes after a `reset(seed:)` across one episode length. Without it
    /// every environment reaches its time limit on the same step: a learner then sees no episode starts for a whole
    /// episode, and afterwards all of them at once. For training; evaluation needs whole episodes and leaves it off.
    public var staggersFirstEpisodes = false

    // MARK: VectorEnvironment

    public func reset(seed: UInt64, into buffers: StepBuffers) {
        checkShape(buffers)
        let root = SeededGenerator(seed: seed)
        for (index, instance) in instances.enumerated() { instance.generator = root.split(UInt64(index)) }
        dispatch(.reset, actions: [], buffers: buffers)
        if staggersFirstEpisodes {
            // Environment e's first episode ends e/n of an episode early, so time limits are spread evenly.
            for (index, instance) in instances.enumerated() {
                instance.timeLimitLead = index * instance.settings.episodeSteps / environmentCount
            }
        }
        for e in 0..<environmentCount {
            buffers.rewards[e] = 0
            buffers.terminated[e] = false
            buffers.truncated[e] = false
        }
    }

    public func step(actions: [Float], into buffers: StepBuffers) {
        checkShape(buffers)
        precondition(actions.count == environmentCount * actionCount, "expected \(environmentCount * actionCount) actions")
        dispatch(.step, actions: actions, buffers: buffers)
    }

    private func checkShape(_ buffers: StepBuffers) {
        precondition(buffers.environmentCount == environmentCount && buffers.observationCount == observationCount,
                     "step buffers do not match the environment")
    }

    private func dispatch(_ mode: EnvironmentJob.Mode, actions: [Float], buffers: StepBuffers) {
        job.mode = mode
        job.assistStrength = assistStrength
        actions.withUnsafeBufferPointer { actions in
            buffers.observations.withUnsafeMutableBufferPointer { observations in
                buffers.finalObservations.withUnsafeMutableBufferPointer { finals in
                    buffers.rewards.withUnsafeMutableBufferPointer { rewards in
                        buffers.terminated.withUnsafeMutableBufferPointer { terminated in
                            buffers.truncated.withUnsafeMutableBufferPointer { truncated in
                                job.io = EnvironmentJob.IO(actions: actions.baseAddress, observations: observations.baseAddress,
                                                           finalObservations: finals.baseAddress,
                                                           rewards: rewards.baseAddress,
                                                           terminated: terminated.baseAddress,
                                                           truncated: truncated.baseAddress)
                                pool.run(job, count: environmentCount)
                                job.io = EnvironmentJob.IO()
                            }
                        }
                    }
                }
            }
        }
    }

    // MARK: Curriculum hooks

    /// Starts environment `environment` on a new episode from `state` (for example a failure state or a reference
    /// pose) and writes its first observation into `buffers`. Domain randomisation is drawn as at any reset.
    public func reset(environment: Int, to state: PhysicsState, into buffers: StepBuffers) throws {
        checkShape(buffers)
        let instance = instances[environment]
        guard state.qpos.count == instance.model.positionCount, state.qvel.count == instance.model.velocityCount else {
            throw BipedError("The state has \(state.qpos.count) positions and \(state.qvel.count) velocities; the model "
                             + "needs \(instance.model.positionCount) and \(instance.model.velocityCount).")
        }
        guard state.qpos.allSatisfy(\.isFinite), state.qvel.allSatisfy(\.isFinite) else {
            throw BipedError("The state contains non-finite values.")
        }
        instance.beginEpisode(from: state)
        buffers.observations.withUnsafeMutableBufferPointer { observations in
            guard let base = observations.baseAddress else { return }
            instance.writeObservation(base + environment * observationCount, root: instance.rootKinematics())
        }
    }

    /// The current simulation state of one environment.
    public func physicsState(environment: Int) -> PhysicsState { instances[environment].physicsState() }

    // MARK: Metrics and viewing

    /// How many times an environment was reset because its physics became unstable, summed over environments.
    public var instabilityCount: Int { instances.reduce(0) { $0 + $1.instabilityCount } }

    /// The weighted reward terms of the last step for one environment, in `RewardTerm.allCases` order.
    public func rewardTerms(environment: Int) -> [Double] { instances[environment].lastRewardTerms }

    /// Running sums of the weighted reward terms over the current episode, in `RewardTerm.allCases` order.
    public func episodeRewardTermSums(environment: Int) -> [Double] { instances[environment].episodeRewardTermSums }

    /// The most recently finished episode of one environment, if any has finished since construction.
    public func lastCompletedEpisode(environment: Int) -> EpisodeSummary? {
        let instance = instances[environment]
        guard instance.hasCompletedEpisode else { return nil }
        return EpisodeSummary(length: instance.completedLength, terminated: instance.completedTerminated,
                              rewardTermSums: instance.completedRewardTermSums)
    }

    /// The current command of one environment: forward and lateral velocity (m/s), yaw rate (rad/s).
    public func command(environment: Int) -> SIMD3<Double> { instances[environment].command }

    /// The gait-clock phase of one environment in [0, 1) (foot `f` sees it shifted by `f / footCount`), or nil
    /// without `BipedEnvironmentConfiguration.gaitClock`.
    public func gaitPhase(environment: Int) -> Double? {
        let instance = instances[environment]
        return instance.settings.natural.clock == nil ? nil : instance.motion.phase
    }

    /// A copy of what the viewer draws for one environment.
    public func viewerFrame(environment: Int) -> ViewerFrame { instances[environment].viewerFrame() }

    /// Test access to an environment's simulation.
    func instance(_ environment: Int) -> EnvironmentInstance { instances[environment] }
}

/// The per-dispatch work: reset or step every environment, writing its row of the step buffers.
///
/// `@unchecked Sendable` is safe because `WorkerPool.run` hands each index to exactly one worker, each index touches
/// only its own `EnvironmentInstance` and its own rows behind `io`, and `run` returns only after every worker is done;
/// `mode`, `assistStrength` and `io` are written only by the dispatching thread between runs.
private final class EnvironmentJob: ParallelJob, @unchecked Sendable {
    enum Mode { case reset, step }

    struct IO {
        var actions: UnsafePointer<Float>?
        var observations: UnsafeMutablePointer<Float>?
        var finalObservations: UnsafeMutablePointer<Float>?
        var rewards: UnsafeMutablePointer<Float>?
        var terminated: UnsafeMutablePointer<Bool>?
        var truncated: UnsafeMutablePointer<Bool>?
    }

    let instances: [EnvironmentInstance]
    let observationCount: Int
    let actionCount: Int
    var mode = Mode.step
    var assistStrength = 0.0
    var io = IO()

    init(instances: [EnvironmentInstance], observationCount: Int, actionCount: Int) {
        self.instances = instances
        self.observationCount = observationCount
        self.actionCount = actionCount
    }

    func perform(index: Int) {
        guard let observations = io.observations, let finals = io.finalObservations else { return }
        let instance = instances[index]
        let row = observations + index * observationCount
        switch mode {
        case .reset:
            instance.beginEpisode(from: nil)
            instance.writeObservation(row, root: instance.rootKinematics())
        case .step:
            guard let actions = io.actions, let rewards = io.rewards, let terminated = io.terminated,
                  let truncated = io.truncated else { return }
            let outcome = instance.step(action: actions + index * actionCount, assistStrength: assistStrength,
                                        observation: row, finalObservation: finals + index * observationCount)
            rewards[index] = outcome.reward
            terminated[index] = outcome.terminated
            truncated[index] = outcome.truncated
        }
    }
}
