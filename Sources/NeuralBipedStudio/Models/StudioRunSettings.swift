import Foundation
import NeuralBipedKit

/// The settings a person edits before a run: what the Setup tab shows and what a project saves.
/// `RunConfigurationMapping` translates these into the native helper's `run.json`.
struct StudioRunSettings: Codable, Sendable, Equatable {
    /// What the character is asked to do.
    struct TaskSettings: Codable, Sendable, Equatable {
        enum Command: String, Codable, Sendable, CaseIterable, Identifiable {
            /// Walk forward at the target speed.
            case forward
            /// Track randomly sampled velocity and turn commands up to the limits.
            case velocityTracking
            var id: Self { self }
            var title: String {
                switch self {
                case .forward: String(localized: "Walk forward")
                case .velocityTracking: String(localized: "Follow velocity commands")
                }
            }
        }
        enum Terrain: String, Codable, Sendable, CaseIterable, Identifiable {
            case flat, rough, uneven, rampUp, rampDown, stairsUp, stairsDown, mixed
            var requiresSensor: Bool { self != .flat && self != .rough }
            var id: Self { self }
            var title: String {
                switch self {
                case .flat: String(localized: "Flat")
                case .rough: String(localized: "Rough")
                case .uneven: String(localized: "Uneven crossing")
                case .rampUp: String(localized: "Uphill")
                case .rampDown: String(localized: "Downhill")
                case .stairsUp: String(localized: "Stairs up")
                case .stairsDown: String(localized: "Stairs down")
                case .mixed: String(localized: "All surfaces")
                }
            }
        }
        var command: Command = .velocityTracking
        /// Metres per second.
        var targetSpeed: Double = 1.0
        /// Radians per second (velocity tracking only).
        var maxTurnRate: Double = 0.5
        var terrain: Terrain = .flat
        var senseTerrain: Bool?
        var layoutSeed: UInt64?
        var usesSensor: Bool { terrain.requiresSensor || senseTerrain == true }
        /// Height-field amplitude in metres (rough terrain only).
        var terrainRoughness: Double = 0.03
        /// Seconds per episode before it is truncated.
        var episodeSeconds: Double = 20
    }

    /// Weights of the reward terms, by the term names the environment reports.
    struct Rewards: Codable, Sendable, Equatable {
        var forwardVelocity: Double = 1.5
        var upright: Double = 0.5
        var alive: Double = 0.2
        var energy: Double = 0.002
        var actionRate: Double = 0.01
        var footSlip: Double = 0.1
        var jointLimit: Double = 0.5
        var feetAirTime: Double = 0.25
    }

    /// The balance assist and how it is withdrawn.
    struct Curriculum: Codable, Sendable, Equatable {
        /// Assist strength at the start, 0...1.
        var initialAssist: Double = 0.8
        /// Withdraw the assist as evaluation shows competence (otherwise over the first part of the budget).
        var advanceOnCompetence = true
        /// Opt in per run. A missing key preserves the original demotion behavior.
        var restoreStageBest: Bool?
        /// The evaluation score (0...1) that promotes to the next stage.
        var promotionScore: Double = 0.8
    }

    /// Domain randomisation applied to the model.
    struct Randomization: Codable, Sendable, Equatable {
        /// Body masses scaled by up to ± this fraction.
        var massScale: Double = 0.1
        /// Motor strength scaled by up to ± this fraction.
        var motorStrength: Double = 0.1
        var frictionLow: Double = 0.6
        var frictionHigh: Double = 1.2
        /// Peak push in newtons (0 for none).
        var pushForce: Double = 80
        /// Mean seconds between pushes.
        var pushInterval: Double = 4
        /// Standard deviation of observation noise, in normalised units.
        var observationNoise: Double = 0.01
    }

    /// PPO.
    struct Optimizer: Codable, Sendable, Equatable {
        var learningRate: Double = 3e-4
        /// Adapt the learning rate to keep KL near the target.
        var adaptiveLearningRate = true
        var targetKL: Double = 0.01
        var clipRange: Double = 0.2
        var epochs: Int = 5
        var minibatches: Int = 4
        var discount: Double = 0.99
        var gaeLambda: Double = 0.95
        var entropyCoefficient: Double = 0.0
        var hiddenWidth: Int = 256
        var hiddenLayers: Int = 3
    }

    /// How much the run may spend.
    struct Budget: Codable, Sendable, Equatable {
        var totalSteps: Int = 100_000_000
        var environmentCount: Int = RunConfiguration.defaultEnvironmentCount
        /// Control steps per environment per update.
        var horizon: Int = 32
        /// Wall-clock limit in hours (0 for none).
        var timeLimitHours: Double = 0
        /// Stop as soon as the policy passes evaluation.
        var stopOnPass = true
    }

    var task = TaskSettings()
    var rewards = Rewards()
    var curriculum = Curriculum()
    var randomization = Randomization()
    var optimizer = Optimizer()
    var budget = Budget()
    /// Stores only the sampled cycle. Drafts remain portable if the original replay is moved.
    var referenceStride: ReferenceStride?
    /// Absent on existing runs. Keep exact timing settings on imported native runs.
    var gaitClock: BipedEnvironmentConfiguration.GaitClock?
    var seed: UInt64 = 1

    /// A native draft can contain invalid counts outside the editor's ranges.
    var samplesPerUpdate: Int? {
        guard budget.environmentCount > 0, budget.horizon > 0 else { return nil }
        let (count, overflow) = budget.environmentCount.multipliedReportingOverflow(by: budget.horizon)
        return overflow ? nil : count
    }
}

/// A problem with a settings value, shown inline under the control it concerns.
struct SettingsIssue: Identifiable, Sendable, Equatable {
    enum Severity: Sendable { case warning, error }
    /// The `SettingField.id` it concerns.
    var field: String
    var severity: Severity
    var message: String
    var id: String { field + message }
}

extension StudioRunSettings {
    /// Every problem with these settings: values outside their ranges, and combinations that cannot work. A run does
    /// not start while any issue is an error.
    func validate() -> [SettingsIssue] {
        var issues: [SettingsIssue] = []
        for field in SettingField.all {
            let v = field.get(self)
            if !v.isFinite {
                issues.append(SettingsIssue(field: field.id, severity: .error, message: String(localized: "Enter a number.")))
            } else if !field.range.contains(v) {
                issues.append(SettingsIssue(field: field.id, severity: .error, message: String(
                    localized: "Must be between \(field.format(field.range.lowerBound)) and \(field.format(field.range.upperBound)).")))
            }
        }
        if randomization.frictionLow > randomization.frictionHigh {
            issues.append(SettingsIssue(field: "randomization.frictionHigh", severity: .error,
                                        message: String(localized: "The highest friction must be at least the lowest.")))
        }
        // Invalid factors already have field errors. Don't derive a budget or
        // minibatch diagnosis from an unrepresentable product.
        if let samplesPerUpdate {
            if samplesPerUpdate % max(optimizer.minibatches, 1) != 0 {
                issues.append(SettingsIssue(field: "optimizer.minibatches", severity: .error, message: String(
                    localized: "Minibatches must divide the \(samplesPerUpdate.formatted()) samples per update evenly.")))
            }
            if budget.totalSteps < samplesPerUpdate {
                issues.append(SettingsIssue(field: "budget.totalSteps", severity: .error,
                                            message: String(localized: "The budget is smaller than one update.")))
            }
        }
        if optimizer.adaptiveLearningRate == false && optimizer.learningRate > 1e-3 {
            issues.append(SettingsIssue(field: "optimizer.learningRate", severity: .warning,
                                        message: String(localized: "A fixed learning rate this high often diverges; consider the adaptive rate.")))
        }
        if task.command == .forward && budget.stopOnPass {
            issues.append(SettingsIssue(field: "task.command", severity: .warning, message: String(localized: "A forward-only task is evaluated on the full suite, including sidesteps and turns, so it is unlikely to pass.")))
        }
        if task.command == .forward && rewards.forwardVelocity == 0 {
            issues.append(SettingsIssue(field: "rewards.forwardVelocity", severity: .warning,
                                        message: String(localized: "With no velocity reward the character has no reason to walk.")))
        }
        if curriculum.initialAssist > 0 && !curriculum.advanceOnCompetence && budget.stopOnPass {
            issues.append(SettingsIssue(field: "curriculum.initialAssist", severity: .warning,
                                        message: String(localized: "Evaluation runs with the assist off; a clock-driven curriculum may pass late.")))
        }
        if task.terrain == .rough && task.terrainRoughness <= 0 {
            issues.append(SettingsIssue(field: "task.terrain", severity: .error, message: String(localized: "Choose a positive height for rough terrain.")))
        }
        if !curriculum.advanceOnCompetence {
            issues.append(SettingsIssue(field: "curriculum.initialAssist", severity: .error, message: String(localized: "The native trainer requires competence-based curriculum advancement.")))
        }
        return issues
    }

    var hasErrors: Bool { validate().contains { $0.severity == .error } }
}
