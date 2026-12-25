import Foundation

/// Where a run's character comes from.
public enum CharacterSource: Codable, Sendable, Equatable {
    /// A character from `CharacterRegistry`, by name, with that character's options.
    case builtIn(name: String, options: [String: Double])
    /// A `CharacterDescription` JSON file. A relative path is resolved against the run folder.
    case file(path: String)

    /// Loads and validates the description.
    public func load(relativeTo folder: URL?) throws -> CharacterDescription {
        let character: CharacterDescription
        switch self {
        case let .builtIn(name, options):
            guard let entry = CharacterRegistry.builtIns.first(where: { $0.name == name }) else {
                throw BipedError("There is no built-in character named \"\(name)\".",
                                 recovery: "Available: \(CharacterRegistry.builtIns.map(\.name).joined(separator: ", ")).")
            }
            character = try entry.make(options)
        case let .file(path):
            let url: URL
            if let folder, !path.hasPrefix("/") {
                url = folder.appendingPathComponent(path).standardizedFileURL
            } else {
                url = URL(fileURLWithPath: path)
            }
            character = try FormatsJSON.read(CharacterDescription.self, from: url)
        }
        try CharacterValidator(character).validate()
        return character
    }
}

/// How the run decides whether to train with mirror-symmetry augmentation.
public enum MirrorSetting: String, Codable, Sendable {
    /// On when the character declares mirror pairs and the maps can be derived; `ppo.mirror`, when set, is used as is.
    case automatic
    case off
}

/// When a run ends without passing. At least one limit must be set; a set limit must be positive.
public struct RunBudget: Codable, Sendable, Equatable {
    /// Whether passing evaluation ends training. Nil preserves the original stop-on-pass behavior.
    public var stopOnPass: Bool?
    /// Environment steps, all environments together, including steps discarded by rollbacks.
    public var maximumSamples: Int?
    /// Training wall-clock minutes, excluding time paused, summed across resumes.
    public var maximumMinutes: Double?

    public init(maximumSamples: Int? = 100_000_000, maximumMinutes: Double? = 240) {
        self.maximumSamples = maximumSamples
        self.maximumMinutes = maximumMinutes
    }
}

/// When checkpoints are written and how many are kept.
public struct CheckpointPolicy: Codable, Sendable, Equatable {
    /// A checkpoint after this many updates...
    public var everyUpdates: Int
    /// ...or this many seconds of training, whichever comes first. This bounds how much a killed process loses.
    public var everySeconds: Double
    /// Healthy checkpoints kept for rollback, besides `latest` and `best`.
    public var healthyWindow: Int
    /// Opt-in experiment. On demotion, recover the policy that passed the destination stage.
    public var recoverVerifiedPromotions: Bool?

    public init(everyUpdates: Int = 10, everySeconds: Double = 120, healthyWindow: Int = 5) {
        self.everyUpdates = everyUpdates
        self.everySeconds = everySeconds
        self.healthyWindow = healthyWindow
    }
}

/// When the evaluator runs (ignored without one).
public struct EvaluationCadence: Codable, Sendable, Equatable {
    public var everyUpdates: Int
    /// The built-in evaluation suite the run is judged on, by name. `nil` (and run files written before this
    /// setting existed) means the locomotion suite.
    public var suite: String?
    /// `false` when the run was started without an evaluator, so that resuming it does not add one. `nil` (and run
    /// files written before this setting existed) means evaluated.
    public var enabled: Bool?

    public init(everyUpdates: Int = 25, suite: String? = nil, enabled: Bool? = nil) {
        self.everyUpdates = everyUpdates
        self.suite = suite
        self.enabled = enabled
    }
}

/// A problem with a configuration: which setting, what is wrong, and how to fix it.
public struct ConfigurationIssue: Codable, Sendable, Equatable, CustomStringConvertible {
    public enum Severity: String, Codable, Sendable { case warning, error }
    public var severity: Severity
    /// The setting, as a path into `run.json` (`ppo.minibatchCount`).
    public var field: String
    public var message: String
    public var fix: String?

    public init(_ severity: Severity, _ field: String, _ message: String, fix: String? = nil) {
        self.severity = severity
        self.field = field
        self.message = message
        self.fix = fix
    }

    public var description: String { "\(field): \(message)" + (fix.map { " \($0)" } ?? "") }
}

/// Everything that defines a training run, written once to `run.json` at the start.
///
/// The run's `seed` replaces `ppo.seed`. `ppo.network`'s observation and action counts must match the environment
/// (`defaults(character:)` fills them in). Balance assist is set by curriculum stages only, so
/// `environment.assistStrength` must be zero.
public struct RunConfiguration: Codable, Sendable, Equatable {
    public static let currentSchema = "neural-biped-run-configuration/1"

    public var schema: String = RunConfiguration.currentSchema
    public var character: CharacterSource
    public var simulation: SimulationOptions
    public var environment: BipedEnvironmentConfiguration
    public var ppo: PPOConfiguration
    public var mirrorSymmetry: MirrorSetting
    public var environmentCount: Int
    /// Worker threads stepping the environments.
    public var threadCount: Int
    public var seed: UInt64
    public var budget: RunBudget
    public var supervisor: SupervisorConfiguration
    /// Ordered stages; empty trains on `environment` as is, with no assist.
    public var curriculum: [CurriculumStage]
    public var checkpoints: CheckpointPolicy
    public var evaluation: EvaluationCadence
    /// Memory the run may use, in bytes; nil means a quarter of this Mac's memory (it is shared with the GPU and
    /// every other app).
    public var memoryBudgetBytes: Int?

    public init(character: CharacterSource, simulation: SimulationOptions = SimulationOptions(),
                environment: BipedEnvironmentConfiguration = BipedEnvironmentConfiguration(), ppo: PPOConfiguration,
                mirrorSymmetry: MirrorSetting = .automatic, environmentCount: Int = RunConfiguration.defaultEnvironmentCount,
                threadCount: Int = ProcessorInfo.performanceCoreCount, seed: UInt64 = 0, budget: RunBudget = RunBudget(),
                supervisor: SupervisorConfiguration = SupervisorConfiguration(), curriculum: [CurriculumStage] = [],
                checkpoints: CheckpointPolicy = CheckpointPolicy(), evaluation: EvaluationCadence = EvaluationCadence(),
                memoryBudgetBytes: Int? = nil) {
        self.character = character
        self.simulation = simulation
        self.environment = environment
        self.ppo = ppo
        self.mirrorSymmetry = mirrorSymmetry
        self.environmentCount = environmentCount
        self.threadCount = threadCount
        self.seed = seed
        self.budget = budget
        self.supervisor = supervisor
        self.curriculum = curriculum
        self.checkpoints = checkpoints
        self.evaluation = evaluation
        self.memoryBudgetBytes = memoryBudgetBytes
    }

    /// Environments stepped in parallel unless a run says otherwise. With the default 24 steps a rollout this is
    /// 24,576 samples an update. Measured on the built-in humanoid, seed 0, four minutes on an M5 (ten threads here,
    /// four for 64): 64 environments (1,536 samples an update) collected 1.9 million samples, the KL-adaptive
    /// learning rate fell from 3e-4 to 2e-5 within ten updates and stayed there, the gradient norm reached 150 and
    /// the run was still in the standing stage; 1,024 collected 4.2 million, held 9e-5 with a gradient norm near 20,
    /// and reached the walking stage. Small batches overfit each update, and the per-minibatch cost of the GPU update
    /// then takes most of the wall time. Other counts were not compared.
    public static let defaultEnvironmentCount = 1024

    /// The memory budget in bytes.
    public var resolvedMemoryBudget: Int { memoryBudgetBytes ?? Int(ProcessInfo.processInfo.physicalMemory / 4) }

    /// Starting exploration noise for a character run: a standard deviation of 0.3 in normalised action. Measured on
    /// the built-in humanoid over 90 seconds: at the general default of -0.5 (0.6) the policy lost and regained
    /// unaided standing during the walking stage; at -1.2 it stood for the full 10 s at every evaluation; at -2.0
    /// the learning rate had to fall to its floor and the supervisor intervened.
    public static let characterInitialLogStd: Float = -1.2

    /// A configuration sized to a character: hidden width and action scale from its `CharacterSummary`, observation
    /// and action counts from its compiled model, and a three-stage curriculum (assisted standing, assisted walking,
    /// unassisted walking) whose fallback thresholds are fractions of the episode length.
    public static func defaults(character source: CharacterSource, environmentCount: Int = RunConfiguration.defaultEnvironmentCount,
                                threadCount: Int = ProcessorInfo.performanceCoreCount, seed: UInt64 = 0,
                                relativeTo folder: URL? = nil,
                                gaitClock: BipedEnvironmentConfiguration.GaitClock? = nil,
                                terrainSensing: BipedEnvironmentConfiguration.TerrainSensing? = nil) throws -> RunConfiguration {
        let character = try source.load(relativeTo: folder)
        let summary = character.summary
        var environment = BipedEnvironmentConfiguration()
        environment.actionScale = summary.suggestedActionScale
        environment.gaitClock = gaitClock
        environment.terrainSensing = terrainSensing
        // A built-in character brings the simulation options it was designed and tested with.
        let simulation: SimulationOptions
        if case let .builtIn(name, _) = source, let builtIn = CharacterRegistry.named(name) {
            simulation = builtIn.simulation
        } else {
            simulation = SimulationOptions()
        }
        let task = try BipedTrainingTask(character: character, simulation: simulation, environment: environment)
        let width = summary.suggestedHiddenWidth
        let network = ActorCriticConfiguration(observationCount: task.observationCount, actionCount: task.actionCount,
                                               actorHidden: [width, width], criticHidden: [width, width],
                                               initialLogStd: Self.characterInitialLogStd)
        let ppo = PPOConfiguration(network: network, seed: seed)
        let episodeSteps = environment.episodeSeconds / (simulation.timestep * Double(environment.controlDecimation))
        return RunConfiguration(character: source, simulation: simulation, environment: environment, ppo: ppo,
                                environmentCount: environmentCount, threadCount: threadCount, seed: seed,
                                curriculum: CurriculumStage.locomotionDefaults(environment: environment,
                                                                                episodeSteps: episodeSteps))
    }

    /// Every problem found without building anything. Errors make the run impossible; warnings are worth reading.
    /// `evaluatorAvailable` matters for the curriculum: without an evaluator every stage but the last needs fallback
    /// thresholds to be promoted.
    public func issues(evaluatorAvailable: Bool) -> [ConfigurationIssue] {
        var issues: [ConfigurationIssue] = []
        func error(_ field: String, _ message: String, fix: String? = nil) { issues.append(.init(.error, field, message, fix: fix)) }
        func warning(_ field: String, _ message: String, fix: String? = nil) { issues.append(.init(.warning, field, message, fix: fix)) }

        if schema != Self.currentSchema {
            error("schema", "is \"\(schema)\", expected \"\(Self.currentSchema)\".", fix: "Regenerate run.json with this version.")
        }
        do { try environment.validate() } catch let e as BipedError {
            error("environment", e.message, fix: e.recovery)
        } catch {
            issues.append(.init(.error, "environment", "\(error)"))
        }
        if environment.assistStrength != 0 {
            error("environment.assistStrength", "must be 0; the balance assist is set by curriculum stages.",
                  fix: "Set it to 0 and give the first curriculum stage an assist schedule instead.")
        }
        if environmentCount < 1 { error("environmentCount", "must be at least 1 (got \(environmentCount)).") }
        if threadCount < 1 { error("threadCount", "must be at least 1 (got \(threadCount)).") }

        if let value = ppo.entropyCoefficient, !value.isFinite || value < 0 || !Float(value).isFinite {
            error("ppo.entropyCoefficient", "must be a finite, non-negative weight.")
        }
        // PPO settings (a decoded configuration skips PPOConfiguration's own preconditions).
        let p = ppo
        let (samples, overflow) = p.stepsPerRollout.multipliedReportingOverflow(by: environmentCount)
        if p.stepsPerRollout < 1 || p.epochs < 1 || p.minibatchCount < 1 {
            error("ppo", "stepsPerRollout, epochs and minibatchCount must all be at least 1.")
        } else if overflow {
            error("ppo.stepsPerRollout", "the number of samples per rollout is too large.",
                  fix: "Reduce stepsPerRollout or environmentCount.")
        } else if environmentCount >= 1, samples % p.minibatchCount != 0 {
            let divisors = (1...min(64, samples)).filter { samples % $0 == 0 }
            let nearest = divisors.min(by: { abs($0 - p.minibatchCount) < abs($1 - p.minibatchCount) }) ?? 1
            error("ppo.minibatchCount", "a rollout of \(p.stepsPerRollout) steps × \(environmentCount) environments = \(samples) samples does not split into \(p.minibatchCount) equal minibatches.",
                  fix: "Use \(nearest) minibatches, or change stepsPerRollout or environmentCount.")
        }
        if !(p.minimumLearningRate > 0 && p.minimumLearningRate <= p.initialLearningRate
             && p.initialLearningRate <= p.maximumLearningRate) {
            error("ppo.initialLearningRate", "learning rates must satisfy 0 < minimum ≤ initial ≤ maximum.")
        }
        if !(p.targetKL > 0 && p.learningRateFactor > 1 && p.earlyStopKLMultiple > 2) {
            error("ppo.targetKL", "need targetKL > 0, learningRateFactor > 1 and earlyStopKLMultiple > 2.")
        }
        if !(p.gamma > 0 && p.gamma <= 1 && p.lambda >= 0 && p.lambda <= 1 && p.clipRange > 0) {
            error("ppo.gamma", "need 0 < gamma ≤ 1, 0 ≤ lambda ≤ 1 and clipRange > 0.")
        }
        let n = p.network
        if n.observationCount < 1 || n.actionCount < 1 || !(n.actorHidden + n.criticHidden).allSatisfy({ $0 > 0 }) {
            error("ppo.network", "observation and action counts and every hidden width must be positive.")
        }
        if n.hiddenActivation != .tanh && n.hiddenActivation != .elu {
            error("ppo.network.hiddenActivation", "must be tanh or elu (got \(n.hiddenActivation.rawValue)).")
        }
        if let mirror = p.mirror, mirror.observation.count != n.observationCount || mirror.action.count != n.actionCount {
            error("ppo.mirror", "the mirror maps do not match the network's observation and action counts.",
                  fix: "Remove ppo.mirror to derive the maps from the character.")
        }

        // Budgets and cadences.
        if budget.maximumSamples == nil && budget.maximumMinutes == nil {
            error("budget", "has no limit, so the run could only end by passing.", fix: "Set maximumSamples or maximumMinutes.")
        }
        if let s = budget.maximumSamples, s <= 0 { error("budget.maximumSamples", "must be positive (got \(s)).") }
        if let m = budget.maximumMinutes, !(m > 0) { error("budget.maximumMinutes", "must be positive (got \(m)).") }
        if let s = budget.maximumSamples, s > 0, environmentCount >= 1, p.stepsPerRollout >= 1, !overflow, s < samples {
            error("budget.maximumSamples", "\(s) samples is less than one update (\(samples)).",
                  fix: "Raise the sample budget.")
        }
        if checkpoints.everyUpdates < 1 { error("checkpoints.everyUpdates", "must be at least 1.") }
        if !(checkpoints.everySeconds > 0) { error("checkpoints.everySeconds", "must be positive.") }
        if checkpoints.healthyWindow < 1 { error("checkpoints.healthyWindow", "must be at least 1.") }
        if evaluation.everyUpdates < 1 { error("evaluation.everyUpdates", "must be at least 1.") }
        if let memory = memoryBudgetBytes, memory <= 0 { error("memoryBudgetBytes", "must be positive.") }
        issues += supervisor.issues()
        issues += CurriculumStage.issues(curriculum, environment: environment, evaluatorAvailable: evaluatorAvailable,
                                         episodeSteps: environment.episodeSeconds
                                             / (simulation.timestep * Double(max(1, environment.controlDecimation))))
        return issues
    }

    /// Throws a `BipedError` listing every error from `issues(evaluatorAvailable:)`.
    public func validate(evaluatorAvailable: Bool) throws {
        let errors = issues(evaluatorAvailable: evaluatorAvailable).filter { $0.severity == .error }
        guard !errors.isEmpty else { return }
        throw BipedError("The run configuration is invalid: " + errors.map(\.description).joined(separator: " "))
    }

    /// Reads `run.json`.
    public static func read(from url: URL) throws -> RunConfiguration {
        let config = try FormatsJSON.read(RunConfiguration.self, from: url)
        let locks = Set((config.environment.lockedJoints ?? []) + config.curriculum.flatMap { $0.overrides.lockedJoints ?? [] })
        if !locks.isEmpty {
            let character = try config.character.load(relativeTo: url.deletingLastPathComponent())
            try EnvironmentSettings.validateLocks(locks, available: character.actuators.map(\.joint))
        }
        return config
    }

    /// Writes `run.json` atomically.
    public func write(to url: URL) throws {
        try FormatsJSON.write(self, to: url)
    }
}
