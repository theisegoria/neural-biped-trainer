import CMuJoCo
import Foundation

/// What one scenario measured, before thresholds are applied.
struct ScenarioMeasurement {
    var metrics: [String: Double]
    var notes: [String]
}

/// Builds a scenario's environment and runs its episodes. One instance per evaluation; single-threaded apart from the
/// environment's own worker threads.
struct ScenarioRunner {
    let character: EvaluationCharacter
    let threadCount: Int

    /// The evaluation configuration for `scenario`: the training task without randomness or assist, a fixed command,
    /// an episode a second longer than the scenario (so nothing truncates it), then the scenario's overrides.
    func configuration(for scenario: EvaluationScenario, push: PushLevel?) -> BipedEnvironmentConfiguration {
        var c = character.environment.withoutPerturbations()
        c.assistStrength = 0
        c.terrain = scenario.course ?? (scenario.name == EvaluationSuite.roughGroundScenario ? character.environment.terrain : nil)
        c.episodeSeconds = scenario.durationSeconds + 1
        let first = scenario.commands[0]
        c.commands.forwardVelocity = first.forward...first.forward
        c.commands.lateralVelocity = first.lateral...first.lateral
        c.commands.yawRate = first.yawRate...first.yawRate
        c.commands.standingProbability = 0
        c.commands.resampleSeconds = scenario.durationSeconds + 10
        let o = scenario.overrides
        if let friction = o.frictionScale { c.randomization.frictionScale = friction...friction }
        if let delay = o.actionDelaySteps { c.actionDelaySteps = delay...delay }
        if let scale = o.observationNoiseScale {
            let trained = character.environment.observation
            c.observation.gravityNoise = scale * trained.gravityNoise
            c.observation.linearVelocityNoise = scale * trained.linearVelocityNoise
            c.observation.angularVelocityNoise = scale * trained.angularVelocityNoise
            c.observation.heightNoise = scale * trained.heightNoise
            c.observation.jointPositionNoise = scale * trained.jointPositionNoise
            c.observation.jointVelocityNoise = scale * trained.jointVelocityNoise
        }
        if let push {
            c.pushes.forceNewtons = push.newtons...push.newtons
            let interval = o.pushIntervalSeconds ?? 2
            c.pushes.intervalSeconds = interval...interval
        }
        return c
    }

    /// A compiled model with the scenario's model edits (added mass, actuator strength) applied.
    func model(for scenario: EvaluationScenario) throws -> MuJoCoModel {
        let model: MuJoCoModel
        if let course = scenario.course {
            var setup = character.environment
            setup.terrain = course
            setup.trainingCourseSeed = nil
            model = try MuJoCoModel(xml: MJCFBuilder(options: setup.world(character.simulation)).build(character.description))
        } else if scenario.name == EvaluationSuite.roughGroundScenario, let terrain = character.terrainMJCF {
            model = try MuJoCoModel(xml: terrain)
        } else { model = try MuJoCoModel(xml: character.mjcf) }
        let o = scenario.overrides
        guard o.addedMass != nil || o.actuatorStrengthScale != nil else { return model }
        let m = model.pointer
        if let added = o.addedMass {
            let body = try model.requireID(of: .body, named: added.body)
            let original = m.pointee.body_mass[body]
            let ratio = original > 0 ? (original + added.kilograms) / original : 1
            m.pointee.body_mass[body] = original + added.kilograms
            for axis in 0..<3 { m.pointee.body_inertia[3 * body + axis] *= ratio }
        }
        if let scale = o.actuatorStrengthScale {
            for a in 0..<model.actuatorCount {
                m.pointee.actuator_gainprm[Int(mjNGAIN) * a] *= scale
                m.pointee.actuator_biasprm[Int(mjNBIAS) * a + 1] *= scale
                m.pointee.actuator_biasprm[Int(mjNBIAS) * a + 2] *= scale
                m.pointee.actuator_forcerange[2 * a] *= scale
                m.pointee.actuator_forcerange[2 * a + 1] *= scale
            }
        }
        // Masses feed subtree masses and the solver's inverse weights; recompute the derived constants.
        let data = try MuJoCoData(model: model)
        mj_setConst(m, data.pointer)
        return model
    }

    func makeEnvironment(_ scenario: EvaluationScenario, push: PushLevel?) throws -> BipedVectorEnvironment {
        try BipedVectorEnvironment(model: model(for: scenario), roles: character.roles,
                                   configuration: configuration(for: scenario, push: push),
                                   environmentCount: scenario.episodes, threadCount: threadCount)
    }

    /// Runs every episode of `scenario` (every push level, for a push scenario). With `gait` options (and no push
    /// levels), it also records each episode's gait and adds the `gait.*` metrics.
    func run(_ scenario: EvaluationScenario, policy: some EvaluationPolicy,
             recorder: EvaluationRecorder?, gait: GaitAnalysisOptions? = nil) throws -> ScenarioMeasurement {
        guard let levels = scenario.pushLevels else {
            let total = try runEpisodes(scenario, push: nil, seed: scenario.seed, policy: policy, recorder: recorder,
                                        captureGait: gait != nil)
            var metrics = total.metrics(duration: scenario.durationSeconds, standing: scenario.isStanding,
                                        scales: scenario.scoreScales)
            metrics.merge(total.courseMetrics) { _, value in value }
            if let gait, let scales = total.gaitScales {
                if let length = total.ankleToHip, length > 0.05 {
                    var comparable = ComparableGait(length: length, gravity: scales.gravity)
                    for trace in total.gaitTraces { comparable.append(trace, scales: scales) }
                    metrics.merge(comparable.metrics) { _, new in new }
                }
                metrics.merge(GaitAnalyzer(scales: scales, options: gait).metrics(total.gaitTraces)) { _, new in new }
            }
            let notes: [String] = scenario.commands.count > 1 ? scenario.commands.enumerated().map { i, command in
                let end = i + 1 < scenario.commands.count ? scenario.commands[i + 1].startSeconds : scenario.durationSeconds
                return "segment\(i + 1): \(EvaluationFormat.number(command.startSeconds))–\(EvaluationFormat.number(end)) s"
            } : []
            return ScenarioMeasurement(metrics: metrics, notes: notes)
        }
        var total = MetricAccumulator()
        var largest: PushLevel?
        var notes: [String] = []
        for (index, level) in levels.enumerated() {
            let result = try runEpisodes(scenario, push: level, seed: scenario.seed &+ UInt64(index),
                                         policy: policy, recorder: index == 0 ? recorder : nil)
            total.merge(result)
            let f = EvaluationFormat.number
            notes.append("push \(f(level.speedChange)) m/s (\(f(level.newtons)) N): survived \(result.survivors)/\(result.episodes)")
            guard result.survivalFraction >= scenario.pushSurvivalFraction else { break }
            largest = level
        }
        var metrics = total.metrics(duration: scenario.durationSeconds, standing: scenario.isStanding,
                                    scales: scenario.scoreScales)
        metrics[EvaluationMetric.largestPushSurvived.rawValue] = largest?.speedChange ?? 0
        metrics[EvaluationMetric.largestPushSurvivedNewtons.rawValue] = largest?.newtons ?? 0
        let survivedLevels = largest.flatMap { level in levels.firstIndex(of: level) }.map { $0 + 1 } ?? 0
        metrics[EvaluationMetric.score.rawValue] = Double(survivedLevels) / Double(levels.count)
        return ScenarioMeasurement(metrics: metrics, notes: notes)
    }

    /// Runs `scenario.episodes` episodes side by side for the scenario's duration and sums what they measured.
    func runEpisodes(_ scenario: EvaluationScenario, push: PushLevel?, seed: UInt64, policy: some EvaluationPolicy,
                     recorder: EvaluationRecorder?, captureGait: Bool = false) throws -> MetricAccumulator {
        let env = try makeEnvironment(scenario, push: push)
        guard env.assistStrength == 0, env.configuration.assistStrength == 0,
              env.configuration.referenceStride == nil, env.configuration.referenceInitialisation == nil else {
            throw BipedError("Independent evaluation must run without training assistance.")
        }
        guard policy.observationCount == env.observationCount, policy.actionCount == env.actionCount else {
            throw BipedError("The policy takes \(policy.observationCount) observations and gives \(policy.actionCount) actions; "
                             + "\(character.name) in this environment has \(env.observationCount) and \(env.actionCount).",
                             recovery: "Evaluate the policy with the character (and environment configuration) it was trained on.")
        }
        let count = env.environmentCount, actionCount = env.actionCount, obsCount = env.observationCount
        let steps = max(1, Int((scenario.durationSeconds / env.controlTimestep).rounded()))
        let commandRange = env.layout.range(of: .command)
        let contactRange = env.layout.range(of: .footContacts)
        let buffers = StepBuffers(environmentCount: count, observationCount: obsCount)
        env.reset(seed: seed, into: buffers)
        let audit = policy as? AuditedPolicy
        audit?.begin(scenario, seed: seed)

        let topology = env.instance(0).settings.topology
        let limited = topology.observedJoints.filter { $0.limited && $0.upper > $0.lower }
        var actions = [Float](repeating: 0, count: count * actionCount)
        var previous = actions
        var alive = [Bool](repeating: true, count: count)
        let start = (0..<count).map { env.instance($0).rootKinematics().position }
        let initialHeading = (0..<count).map { index in
            let forward = env.instance(index).rootKinematics().toWorld(topology.forwardAxis)
            return atan2(forward.y, forward.x)
        }
        var previousHeading = initialHeading
        var last = start
        var stableExitSteps = [Int](repeating: 0, count: count)
        var missedRoute = [Bool](repeating: false, count: count)
        var riserContacts = [Int](repeating: 0, count: count)
        var total = MetricAccumulator()
        total.episodes = count
        if scenario.commands.count > 1 {
            total.commandSegments = Array(repeating: CommandSegmentAccumulator(episodes: count), count: scenario.commands.count)
        }
        var lived = [Int](repeating: 0, count: count)
        var failed = [Bool](repeating: false, count: count)
        var velocity = [Double](repeating: 0, count: 6)
        let probe = captureGait ? try GaitProbe(character: character, model: env.instance(0).model, topology: topology) : nil
        var traces = probe == nil ? [] : [GaitTrace](repeating: GaitTrace(timestep: env.controlTimestep), count: count)

        if let recorder {
            guard (0..<count).contains(recorder.episode) else { throw BipedError("Recording episode is out of range.") }
            try recorder.prepare(model: env.instance(recorder.episode).model)
            recorder.beginSegment(scenario.name, terrain: env.configuration.terrain, seed: seed)
            try recorder.record(env, index: recorder.episode, command: scenario.command(at: 0).vector)
        }

        for step in 0..<steps {
            let time = Double(step) * env.controlTimestep
            let segmentIndex = scenario.commandIndex(at: time)
            let command = scenario.commands[segmentIndex].vector
            for e in 0..<count {
                // Rewards and the gait clock read the simulator's command, while the
                // policy reads the current observation. Switch both on the same step.
                if scenario.commands.count > 1 { env.instance(e).setEvaluationCommand(command) }
                let row = e * obsCount + commandRange.lowerBound
                buffers.observations[row] = Float(command.x)
                buffers.observations[row + 1] = Float(command.y)
                buffers.observations[row + 2] = Float(command.z)
            }
            guard buffers.observations.allSatisfy(\.isFinite) else {
                throw BipedError("Cannot evaluate a non-finite observation.")
            }
            audit?.selectEpisode(alive)
            try policy.actions(observations: buffers.observations, rows: count, into: &actions)
            env.step(actions: actions, into: buffers)

            for e in 0..<count where alive[e] {
                lived[e] += 1
                if buffers.terminated[e] || buffers.truncated[e] {
                    alive[e] = false
                    failed[e] = true
                    if buffers.truncated[e] { total.unstable += 1 }
                    continue
                }
                let instance = env.instance(e)
                let root = instance.rootKinematics()
                last[e] = root.position
                // Heading-frame velocity and yaw rate, as the environment's tracking rewards measure them.
                let velocityWorld = root.toWorld(root.linearVelocityLocal)
                let forwardWorld = root.toWorld(topology.forwardAxis)
                var heading = SIMD2(forwardWorld.x, forwardWorld.y)
                let length = (heading * heading).sum().squareRoot()
                heading = length > 1e-6 ? heading / length : SIMD2(1, 0)
                if let course = scenario.course {
                    if abs(root.position.y) >= BipedEnvironmentConfiguration.Terrain.halfWidth - 0.25 {
                        missedRoute[e] = true
                    }
                    let stable = root.position.x > course.exitX + 0.25 && heading.x > 0.7
                        && (root.row2 * topology.upAxis).sum() > 0.8
                        && instance.relativeHeight(root) > 0.75 * topology.nominalHeight
                    stableExitSteps[e] = stable ? stableExitSteps[e] + 1 : 0
                    if course.kind?.usesSteps == true {
                        for hit in instance.data.contacts where abs(hit.frame.2) <= 0.5 {
                            let a = Int(hit.geom.0), b = Int(hit.geom.1)
                            guard a >= 0, b >= 0 else { continue }
                            if (topology.geomIsGround[a] && topology.geomFoot[b] >= 0)
                                || (topology.geomIsGround[b] && topology.geomFoot[a] >= 0) {
                                riserContacts[e] += 1
                                break
                            }
                        }
                    }
                }
                if length > 1e-6 {
                    let angle = atan2(heading.y, heading.x)
                    let delta = angle - previousHeading[e]
                    total.signedHeadingRadians += atan2(sin(delta), cos(delta))
                    previousHeading[e] = angle
                }
                let forwardSpeed = velocityWorld.x * heading.x + velocityWorld.y * heading.y
                let lateralSpeed = -velocityWorld.x * heading.y + velocityWorld.y * heading.x
                let yawRate = (root.row2 * root.angularVelocityLocal).sum()
                let ex = forwardSpeed - command.x, ey = lateralSpeed - command.y
                total.planarError += (ex * ex + ey * ey).squareRoot()
                total.yawError += abs(yawRate - command.z)
                if !total.commandSegments.isEmpty {
                    total.commandSegments[segmentIndex].measuredSteps += 1
                    total.commandSegments[segmentIndex].absoluteError += SIMD3(abs(ex), abs(ey), abs(yawRate - command.z))
                }

                let d = instance.data.pointer
                var power = 0.0, torque = 0.0
                for joint in topology.actuatedJoints {
                    let tau = d.pointee.actuator_force[joint.forceAddress]
                    power += abs(tau * d.pointee.qvel[joint.dofAddress])
                    torque += abs(tau)
                }
                total.power += power
                total.torque += actionCount > 0 ? torque / Double(actionCount) : 0

                var rate = 0.0
                for i in 0..<actionCount {
                    let delta = Double(actions[e * actionCount + i] - previous[e * actionCount + i])
                    rate += delta * delta
                }
                total.actionRate += actionCount > 0 ? rate / Double(actionCount) : 0

                for (f, body) in topology.footBodies.enumerated() where buffers.observations[e * obsCount + contactRange.lowerBound + f] > 0.5 {
                    velocity.withUnsafeMutableBufferPointer { v in
                        guard let base = v.baseAddress else { return }
                        instance.data.bodyVelocity(body, local: false, into: base)
                    }
                    total.slipSpeed += (velocity[3] * velocity[3] + velocity[4] * velocity[4]).squareRoot()
                    total.slipSamples += 1
                }

                for joint in limited {
                    let normalized = 2 * (d.pointee.qpos[joint.qposAddress] - 0.5 * (joint.lower + joint.upper)) / (joint.upper - joint.lower)
                    if abs(normalized) >= 1 - 2 * jointLimitBand { total.limitHits += 1 }
                }
                total.limitSamples += limited.count
                total.measuredSteps += 1
                if let probe {
                    traces[e].frames.append(probe.frame(instance, time: Double(step + 1) * env.controlTimestep,
                                                        actions: actions[(e * actionCount)..<((e + 1) * actionCount)]))
                }
            }
            if !total.commandSegments.isEmpty {
                let nextTime = Double(step + 1) * env.controlTimestep
                let nextSegment = scenario.commandIndex(at: nextTime)
                if step == steps - 1 || nextSegment != segmentIndex {
                    total.commandSegments[segmentIndex].completedEpisodes = alive.filter { $0 }.count
                }
            }
            previous = actions
            if let recorder, alive[recorder.episode] {
                try recorder.record(env, index: recorder.episode, command: scenario.command(at: Double(step + 1) * env.controlTimestep).vector)
            }
            if !alive.contains(true) { break }
        }

        for e in 0..<count {
            total.survivalSeconds += Double(failed[e] ? lived[e] : steps) * env.controlTimestep
            if !failed[e] { total.survivors += 1 }
            let dx = last[e].x - start[e].x, dy = last[e].y - start[e].y
            total.signedForwardMetres += dx * cos(initialHeading[e]) + dy * sin(initialHeading[e])
            total.drift += (dx * dx + dy * dy).squareRoot()
        }
        if let course = scenario.course {
            var successes = 0
            for e in 0..<count {
                let key = "course.episode\(e)"
                let stable = Double(stableExitSteps[e]) * env.controlTimestep
                let distance = last[e].x - start[e].x
                let success = !failed[e] && !missedRoute[e] && stable >= 0.5
                    && start[e].x < course.entryX && distance >= course.exitX
                if success { successes += 1 }
                total.courseMetrics[key + ".startHeading"] = initialHeading[e]
                total.courseMetrics[key + ".startX"] = start[e].x
                total.courseMetrics[key + ".passed"] = success ? 1 : 0
                total.courseMetrics[key + ".failedOrReset"] = failed[e] ? 1 : 0
                total.courseMetrics[key + ".forwardMetres"] = distance
                total.courseMetrics[key + ".leftCourse"] = missedRoute[e] ? 1 : 0
                total.courseMetrics[key + ".riserContactSteps"] = Double(riserContacts[e])
                total.courseMetrics[key + ".stableExitSeconds"] = stable
            }
            total.courseMetrics["course.entryX"] = course.entryX
            total.courseMetrics["course.exitX"] = course.exitX
            total.courseMetrics["course.successFraction"] = Double(successes) / Double(count)
            total.courseMetrics["course.successes"] = Double(successes)
            total.courseMetrics["course.episodes"] = Double(count)
        }
        total.gaitTraces = traces
        total.gaitScales = probe?.scales
        total.ankleToHip = probe?.ankleToHip
        return total
    }
}
