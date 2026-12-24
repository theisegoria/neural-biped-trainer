import Foundation

/// A named set of scenarios a policy is judged on. Plain data: a suite can be saved, edited and loaded as JSON.
/// `EvaluationSuite.locomotion(for:)` builds the default suite with every speed, tolerance and disturbance scaled
/// to the character.
public struct EvaluationSuite: Codable, Sendable, Equatable {
    public var name: String
    /// Curriculum stages in order. Every scenario names one of them.
    public var stages: [String]
    public var scenarios: [EvaluationScenario]
    /// Conditions the suite would test but cannot yet, with the reason. Reported, never faked.
    public var notEvaluated: [String]
    /// The naturalness layer: gait metrics, reference bands and a gate for the scenarios it names. `nil` (the
    /// default) measures and judges no gait, and the suite's reports are exactly those without the layer.
    public var naturalness: NaturalnessCriteria?

    public init(name: String, stages: [String], scenarios: [EvaluationScenario], notEvaluated: [String] = [],
                naturalness: NaturalnessCriteria? = nil) {
        self.name = name
        self.stages = stages
        self.scenarios = scenarios
        self.notEvaluated = notEvaluated
        self.naturalness = naturalness
    }

    /// The scenarios of `stage`, or all of them for `nil`. An unknown stage is an error naming the known ones.
    public func scenarios(forStage stage: String?) throws -> [EvaluationScenario] {
        guard let stage else { return scenarios }
        guard stages.contains(stage) else {
            throw BipedError("The \(name) suite has no stage '\(stage)'.", recovery: "Stages: \(stages.joined(separator: ", ")).")
        }
        return scenarios.filter { $0.stage == stage }
    }

    /// Rejects suites that cannot run: no scenarios, unknown stages, empty schedules, non-positive durations.
    public func validate() throws {
        func fail(_ message: String) -> BipedError { BipedError("Invalid evaluation suite '\(name)': \(message)") }
        guard !scenarios.isEmpty else { throw fail("it has no scenarios.") }
        let names = scenarios.map(\.name)
        guard Set(names).count == names.count else { throw fail("scenario names must be unique.") }
        for s in scenarios {
            guard stages.contains(s.stage) else { throw fail("scenario \(s.name) names unknown stage '\(s.stage)'.") }
            guard s.durationSeconds > 0, s.durationSeconds.isFinite else { throw fail("scenario \(s.name) needs a positive duration.") }
            try s.course?.checkGeometry()
            guard s.episodes >= 1 else { throw fail("scenario \(s.name) needs at least one episode.") }
            guard let first = s.commands.first, first.startSeconds <= 0 else {
                throw fail("scenario \(s.name) needs a command schedule starting at 0 s.")
            }
            guard zip(s.commands, s.commands.dropFirst()).allSatisfy({ $0.startSeconds < $1.startSeconds }) else {
                throw fail("scenario \(s.name) has command segments out of order.")
            }
            if let levels = s.pushLevels {
                guard !levels.isEmpty, levels.allSatisfy({ $0.newtons > 0 }) else {
                    throw fail("scenario \(s.name) needs positive push levels.")
                }
            }
        }
        if let naturalness {
            for name in naturalness.scenarios {
                guard let scenario = scenarios.first(where: { $0.name == name }) else {
                    throw fail("the naturalness layer names unknown scenario '\(name)'.")
                }
                guard scenario.pushLevels == nil else { throw fail("naturalness cannot judge push scenario \(name).") }
            }
            guard naturalness.bands.allSatisfy({ !$0.points.isEmpty && $0.tolerance > 0 && $0.weight >= 0 }) else {
                throw fail("every naturalness band needs points, a positive tolerance and a non-negative weight.")
            }
        }
    }
}

/// One condition a policy is tested under: an environment, a command schedule, a duration, a number of episodes
/// with a fixed seed, and the thresholds it must meet.
public struct EvaluationScenario: Codable, Sendable, Equatable {
    public enum Kind: String, Codable, Sendable {
        /// The task as trained, without randomness.
        case nominal
        /// The task under a disturbance outside training.
        case robustness
    }

    public var name: String
    /// The curriculum stage this scenario gates.
    public var stage: String
    public var kind: Kind
    /// A sentence saying what is tested, written into the report.
    public var summary: String
    public var durationSeconds: Double
    /// Episodes run side by side, one per environment.
    public var episodes: Int
    /// Seeds the episodes' start states (reset noise) and any seeded disturbance. Fixed, so a policy always gets the
    /// same report.
    public var seed: UInt64
    public var commands: [CommandSegment]
    public var overrides: EnvironmentOverrides
    /// Explicit world for this scenario. Never select a course by reading the current training stage.
    public var course: BipedEnvironmentConfiguration.Terrain?
    /// Graded pushes: each level runs `episodes` episodes with pushes of that size; levels run in order until one is
    /// not survived. The scenario reports the largest survived.
    public var pushLevels: [PushLevel]?
    /// Survival fraction a push level needs to count as survived.
    public var pushSurvivalFraction: Double
    public var thresholds: [MetricThreshold]
    /// Error scales the scenario's `score` is computed with.
    public var scoreScales: ScoreScales

    public init(name: String, stage: String, kind: Kind, summary: String, durationSeconds: Double, episodes: Int,
                seed: UInt64, commands: [CommandSegment], overrides: EnvironmentOverrides = EnvironmentOverrides(),
                pushLevels: [PushLevel]? = nil, pushSurvivalFraction: Double = 0.75, thresholds: [MetricThreshold],
                scoreScales: ScoreScales) {
        self.name = name
        self.stage = stage
        self.kind = kind
        self.summary = summary
        self.durationSeconds = durationSeconds
        self.episodes = episodes
        self.seed = seed
        self.commands = commands
        self.overrides = overrides
        self.pushLevels = pushLevels
        self.pushSurvivalFraction = pushSurvivalFraction
        self.thresholds = thresholds
        self.scoreScales = scoreScales
    }

    /// The command in force at `time` seconds.
    public func command(at time: Double) -> CommandSegment {
        commands[commandIndex(at: time)]
    }

    /// Keep policy inputs, recorded commands and per-segment metrics on the same step
    /// when a decimal schedule lands just beyond the floating-point control time.
    func commandIndex(at time: Double) -> Int {
        commands.lastIndex { $0.startSeconds <= time + 1e-9 } ?? 0
    }

    /// True if every command of the schedule is zero: the policy is asked to stand still.
    public var isStanding: Bool { commands.allSatisfy(\.isZero) }
}

/// A command from `startSeconds` until the next segment: forward and lateral velocity (m/s) in the heading frame and
/// yaw rate (rad/s).
public struct CommandSegment: Codable, Sendable, Equatable {
    public var startSeconds: Double
    public var forward: Double
    public var lateral: Double
    public var yawRate: Double

    public init(startSeconds: Double = 0, forward: Double = 0, lateral: Double = 0, yawRate: Double = 0) {
        self.startSeconds = startSeconds
        self.forward = forward
        self.lateral = lateral
        self.yawRate = yawRate
    }

    public var isZero: Bool { forward == 0 && lateral == 0 && yawRate == 0 }
    public var vector: SIMD3<Double> { SIMD3(forward, lateral, yawRate) }
}

/// Changes a scenario makes to the evaluation environment. `nil` leaves a setting as trained (without randomness).
public struct EnvironmentOverrides: Codable, Sendable, Equatable {
    /// Multiplies every geom's sliding friction.
    public var frictionScale: Double?
    /// Multiplies every actuator's stiffness, damping gain and force limit.
    public var actuatorStrengthScale: Double?
    /// Mass added to one body (its inertia grows in proportion).
    public var addedMass: AddedMass?
    /// Observation noise as a multiple of the training noise levels.
    public var observationNoiseScale: Double?
    /// A fixed action delay in control steps (0...2).
    public var actionDelaySteps: Int?
    /// Seconds between pushes, when the scenario has push levels.
    public var pushIntervalSeconds: Double?

    public init(frictionScale: Double? = nil, actuatorStrengthScale: Double? = nil, addedMass: AddedMass? = nil,
                observationNoiseScale: Double? = nil, actionDelaySteps: Int? = nil, pushIntervalSeconds: Double? = nil) {
        self.frictionScale = frictionScale
        self.actuatorStrengthScale = actuatorStrengthScale
        self.addedMass = addedMass
        self.observationNoiseScale = observationNoiseScale
        self.actionDelaySteps = actionDelaySteps
        self.pushIntervalSeconds = pushIntervalSeconds
    }

    public struct AddedMass: Codable, Sendable, Equatable {
        public var body: String
        public var kilograms: Double
        public init(body: String, kilograms: Double) {
            self.body = body
            self.kilograms = kilograms
        }
    }
}

/// One push size: a horizontal force on the root body for the environment's push duration, in a random direction
/// drawn from the scenario's seed. `speedChange` is the whole-body velocity change it imparts, `F t / m`.
public struct PushLevel: Codable, Sendable, Equatable {
    public var newtons: Double
    public var speedChange: Double
    public init(newtons: Double, speedChange: Double) {
        self.newtons = newtons
        self.speedChange = speedChange
    }
}

/// A pass condition on one metric.
public struct MetricThreshold: Codable, Sendable, Equatable {
    public enum Comparison: String, Codable, Sendable {
        case atLeast, atMost
    }

    public var metric: String
    public var comparison: Comparison
    public var value: Double

    public init(_ metric: EvaluationMetric, _ comparison: Comparison, _ value: Double) {
        self.init(metric: metric.rawValue, comparison: comparison, value: value)
    }

    /// Named metrics include individual command-segment checks in mixed-motion scenarios.
    public init(metric: String, comparison: Comparison, value: Double) {
        self.metric = metric
        self.comparison = comparison
        self.value = value
    }

    /// Whether `measured` meets the threshold. A missing or non-finite value does not.
    public func isMet(by measured: Double?) -> Bool {
        guard let measured, measured.isFinite else { return false }
        switch comparison {
        case .atLeast: return measured >= value
        case .atMost: return measured <= value
        }
    }

    public var description: String { "\(metric) \(comparison == .atLeast ? "≥" : "≤") \(EvaluationFormat.number(value))" }
}

/// The error sizes at which a scenario's tracking factor halves (see `EvaluationMetric.score`).
public struct ScoreScales: Codable, Sendable, Equatable {
    public var planarVelocity: Double
    public var yawRate: Double
    public init(planarVelocity: Double, yawRate: Double) {
        self.planarVelocity = planarVelocity
        self.yawRate = yawRate
    }
}

/// Number formatting shared by notes and tables.
enum EvaluationFormat {
    static func number(_ value: Double) -> String {
        guard value.isFinite else { return value.isNaN ? "nan" : (value > 0 ? "inf" : "-inf") }
        let magnitude = abs(value)
        if magnitude != 0 && (magnitude < 0.001 || magnitude >= 100_000) { return String(format: "%.3g", value) }
        return String(format: magnitude >= 100 ? "%.1f" : "%.3f", value)
    }
}
