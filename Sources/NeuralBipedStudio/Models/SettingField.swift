import Foundation

/// A numeric setting the Setup tab edits: its range, default, units and where it lives in `StudioRunSettings`. One
/// table drives the controls, numeric entry, reset-to-default and range validation, so they cannot disagree.
struct SettingField: Identifiable, Sendable {
    enum Section: String, CaseIterable, Identifiable, Sendable {
        case task, rewards, curriculum, randomization, optimizer, budget
        var id: Self { self }
        var title: String {
            switch self {
            case .task: String(localized: "Task")
            case .rewards: String(localized: "Reward Weights")
            case .curriculum: String(localized: "Curriculum")
            case .randomization: String(localized: "Randomization")
            case .optimizer: String(localized: "Optimizer")
            case .budget: String(localized: "Budget")
            }
        }
    }

    let id: String
    let section: Section
    let title: String
    /// Shown after the value ("m/s", "%"); empty for none.
    let unit: String
    let range: ClosedRange<Double>
    let step: Double
    let isInteger: Bool
    /// Show values as a percentage of 1 (the stored value is a fraction).
    let isPercent: Bool
    let help: String
    let get: @Sendable (StudioRunSettings) -> Double
    let set: @Sendable (inout StudioRunSettings, Double) -> Void

    var defaultValue: Double { self.get(StudioRunSettings()) }

    func format(_ value: Double) -> String {
        if isPercent { return value.formatted(.percent.precision(.fractionLength(0...1))) }
        // Double(Int.max) rounds outside Int's range in a native draft.
        if isInteger, let number = Int(exactly: value.rounded()) { return number.formatted() }
        return Formatting.number(value)
    }

    /// Writes `value`, rounding integer fields.
    func apply(_ value: Double, to settings: inout StudioRunSettings) {
        set(&settings, isInteger ? value.rounded() : value)
    }

    static func fields(in section: Section) -> [SettingField] { all.filter { $0.section == section } }

    static func field(_ id: String) -> SettingField? { all.first { $0.id == id } }

    private static func make(_ id: String, _ section: Section, _ title: String, unit: String = "", _ range: ClosedRange<Double>,
                             step: Double, integer: Bool = false, percent: Bool = false, help: String,
                             _ keyPath: WritableKeyPath<StudioRunSettings, Double> & Sendable) -> SettingField {
        SettingField(id: id, section: section, title: title, unit: unit, range: range, step: step, isInteger: integer,
                     isPercent: percent, help: help, get: { $0[keyPath: keyPath] }, set: { $0[keyPath: keyPath] = $1 })
    }

    private static func makeInt(_ id: String, _ section: Section, _ title: String, unit: String = "", _ range: ClosedRange<Double>,
                                step: Double, help: String, _ keyPath: WritableKeyPath<StudioRunSettings, Int> & Sendable) -> SettingField {
        SettingField(id: id, section: section, title: title, unit: unit, range: range, step: step, isInteger: true,
                     isPercent: false, help: help, get: { Double($0[keyPath: keyPath]) },
                     set: { $0[keyPath: keyPath] = Int(exactly: $1.rounded()) ?? 0 })
    }

    static let all: [SettingField] = [
        make("task.targetSpeed", .task, String(localized: "Target speed"), unit: "m/s", 0...3, step: 0.1,
             help: String(localized: "The walking speed the velocity reward asks for."), \.task.targetSpeed),
        make("task.maxTurnRate", .task, String(localized: "Turn rate limit"), unit: "rad/s", 0...2, step: 0.1,
             help: String(localized: "The largest turn command sampled when following velocity commands."), \.task.maxTurnRate),
        make("task.terrainRoughness", .task, String(localized: "Terrain roughness"), unit: "m", 0...0.2, step: 0.01,
             help: String(localized: "Height variation of rough terrain."), \.task.terrainRoughness),
        make("task.episodeSeconds", .task, String(localized: "Episode length"), unit: "s", 2...120, step: 1,
             help: String(localized: "Episodes end after this long; the value of the last state is bootstrapped."), \.task.episodeSeconds),

        make("rewards.forwardVelocity", .rewards, String(localized: "Velocity tracking"), 0...10, step: 0.1,
             help: String(localized: "Reward for matching the commanded velocity."), \.rewards.forwardVelocity),
        make("rewards.upright", .rewards, String(localized: "Upright"), 0...10, step: 0.1,
             help: String(localized: "Reward for keeping the torso upright."), \.rewards.upright),
        make("rewards.alive", .rewards, String(localized: "Alive"), 0...5, step: 0.05,
             help: String(localized: "Reward per step for not falling."), \.rewards.alive),
        make("rewards.energy", .rewards, String(localized: "Energy penalty"), 0...0.1, step: 0.001,
             help: String(localized: "Penalty on joint power."), \.rewards.energy),
        make("rewards.actionRate", .rewards, String(localized: "Action-rate penalty"), 0...1, step: 0.005,
             help: String(localized: "Penalty on changes between consecutive actions, for smooth motion."), \.rewards.actionRate),
        make("rewards.footSlip", .rewards, String(localized: "Foot-slip penalty"), 0...2, step: 0.05,
             help: String(localized: "Penalty on feet sliding while in contact."), \.rewards.footSlip),
        make("rewards.jointLimit", .rewards, String(localized: "Joint-limit penalty"), 0...5, step: 0.1,
             help: String(localized: "Penalty on joints pressed against their limits."), \.rewards.jointLimit),
        make("rewards.feetAirTime", .rewards, String(localized: "Feet air time"), 0...2, step: 0.05,
             help: String(localized: "Reward for steps of a natural length."), \.rewards.feetAirTime),

        make("curriculum.initialAssist", .curriculum, String(localized: "Initial balance assist"), 0...1, step: 0.05, percent: true,
             help: String(localized: "How strongly the assist steadies the pelvis at first. Evaluation always runs without it."),
             \.curriculum.initialAssist),
        make("curriculum.promotionScore", .curriculum, String(localized: "Promotion score"), 0.1...1, step: 0.05, percent: true,
             help: String(localized: "The evaluation score that moves training to the next stage."), \.curriculum.promotionScore),

        make("randomization.massScale", .randomization, String(localized: "Mass variation"), 0...0.5, step: 0.01, percent: true,
             help: String(localized: "Body masses are scaled by up to this much either way."), \.randomization.massScale),
        make("randomization.motorStrength", .randomization, String(localized: "Motor strength variation"), 0...0.5, step: 0.01, percent: true,
             help: String(localized: "Motor strength is scaled by up to this much either way."), \.randomization.motorStrength),
        make("randomization.frictionLow", .randomization, String(localized: "Lowest friction"), 0.05...2, step: 0.05,
             help: String(localized: "The lowest ground friction coefficient sampled."), \.randomization.frictionLow),
        make("randomization.frictionHigh", .randomization, String(localized: "Highest friction"), 0.05...2, step: 0.05,
             help: String(localized: "The highest ground friction coefficient sampled."), \.randomization.frictionHigh),
        make("randomization.pushForce", .randomization, String(localized: "Push force"), unit: "N", 0...500, step: 10,
             help: String(localized: "Peak force of random pushes; 0 for none."), \.randomization.pushForce),
        make("randomization.pushInterval", .randomization, String(localized: "Push interval"), unit: "s", 0.5...30, step: 0.5,
             help: String(localized: "Mean time between pushes."), \.randomization.pushInterval),
        make("randomization.observationNoise", .randomization, String(localized: "Observation noise"), 0...0.2, step: 0.005,
             help: String(localized: "Standard deviation of noise added to normalised observations."), \.randomization.observationNoise),

        make("optimizer.learningRate", .optimizer, String(localized: "Learning rate"), 1e-6...1e-2, step: 1e-5,
             help: String(localized: "The starting learning rate; the adaptive rate moves it to keep KL near its target."),
             \.optimizer.learningRate),
        make("optimizer.targetKL", .optimizer, String(localized: "Target KL"), 0.001...0.1, step: 0.001,
             help: String(localized: "The KL divergence per update the adaptive rate aims for; updates stop early well above it."),
             \.optimizer.targetKL),
        make("optimizer.clipRange", .optimizer, String(localized: "Clip range"), 0.05...0.5, step: 0.01,
             help: String(localized: "PPO's policy ratio clip."), \.optimizer.clipRange),
        makeInt("optimizer.epochs", .optimizer, String(localized: "Epochs per update"), 1...20, step: 1,
                help: String(localized: "Passes over each batch of samples."), \.optimizer.epochs),
        makeInt("optimizer.minibatches", .optimizer, String(localized: "Minibatches"), 1...64, step: 1,
                help: String(localized: "Each epoch's batch is split into this many minibatches."), \.optimizer.minibatches),
        make("optimizer.discount", .optimizer, String(localized: "Discount"), 0.9...0.999, step: 0.001,
             help: String(localized: "How far ahead rewards count (gamma)."), \.optimizer.discount),
        make("optimizer.gaeLambda", .optimizer, String(localized: "GAE lambda"), 0.8...1, step: 0.01,
             help: String(localized: "Bias–variance trade-off of advantage estimation."), \.optimizer.gaeLambda),
        make("optimizer.entropyCoefficient", .optimizer, String(localized: "Entropy bonus"), 0...0.05, step: 0.001,
             help: String(localized: "A positive value overrides the native Gaussian entropy weight. Zero keeps the network setting."), \.optimizer.entropyCoefficient),
        makeInt("optimizer.hiddenWidth", .optimizer, String(localized: "Network width"), 32...1024, step: 32,
                help: String(localized: "Units per hidden layer of the actor and critic."), \.optimizer.hiddenWidth),
        makeInt("optimizer.hiddenLayers", .optimizer, String(localized: "Hidden layers"), 1...6, step: 1,
                help: String(localized: "Hidden layers of the actor and critic."), \.optimizer.hiddenLayers),

        makeInt("budget.totalSteps", .budget, String(localized: "Total steps"), 100_000...5_000_000_000, step: 10_000_000,
                help: String(localized: "Environment steps the run may spend."), \.budget.totalSteps),
        makeInt("budget.environmentCount", .budget, String(localized: "Environments"), 1...4096, step: 8,
                help: String(localized: "Environments stepped in parallel."), \.budget.environmentCount),
        makeInt("budget.horizon", .budget, String(localized: "Horizon"), unit: String(localized: "steps"), 8...512, step: 8,
                help: String(localized: "Control steps each environment collects per update."), \.budget.horizon),
        make("budget.timeLimitHours", .budget, String(localized: "Time limit"), unit: "h", 0...168, step: 0.5,
             help: String(localized: "Stop after this many hours; 0 for no limit."), \.budget.timeLimitHours),
    ]
}
