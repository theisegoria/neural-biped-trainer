import Foundation

/// Short, localised text for numbers that recur in the interface.
enum Formatting {
    /// A seed is an exact decimal identifier. Parsing a formatted number via
    /// floating point can round the top of the UInt64 range up to 2^64.
    struct Seed: ParseableFormatStyle, ParseStrategy, Sendable {
        var parseStrategy: Self { self }
        func format(_ value: UInt64) -> String { String(value) }
        func parse(_ value: String) throws -> UInt64 {
            guard let seed = UInt64(value.trimmingCharacters(in: .whitespacesAndNewlines)) else {
                throw CocoaError(.formatting)
            }
            return seed
        }
    }

    static let seed = Seed()

    /// "4 min 10 s", "1 h 5 min".
    static func duration(_ seconds: Double) -> String {
        guard seconds.isFinite else { return "—" }
        return Duration.seconds(max(seconds, 0))
            .formatted(.units(allowed: [.hours, .minutes, .seconds], width: .narrow, maximumUnitCount: 2))
    }

    /// "12.4M", "830K", "512".
    static func count(_ value: Int) -> String {
        value.formatted(.number.notation(.compactName).precision(.significantDigits(1...3)))
    }

    /// A score in 0...1 as a percentage.
    static func score(_ value: Double?) -> String {
        guard let value, value.isFinite else { return "—" }
        return value.formatted(.percent.precision(.fractionLength(0)))
    }

    static func percent(_ value: Double) -> String { value.formatted(.percent.precision(.fractionLength(0))) }

    /// A measured value with up to four significant digits, or scientific notation when very small or large.
    static func number(_ value: Double) -> String {
        guard value.isFinite else { return value.isNaN ? "NaN" : (value > 0 ? "∞" : "−∞") }
        let magnitude = abs(value)
        if magnitude != 0 && (magnitude < 1e-3 || magnitude >= 1e6) {
            return value.formatted(.number.notation(.scientific).precision(.significantDigits(1...3)))
        }
        return value.formatted(.number.precision(.significantDigits(1...4)))
    }

    /// "1,240 samples/s".
    static func rate(_ value: Double) -> String {
        String(localized: "\(value.formatted(.number.precision(.fractionLength(0)))) samples/s")
    }

    /// A kebab-case name from the trainer ("kl-spike", "forward_velocity") in plain words ("KL spike").
    static func plainWords(_ name: String) -> String {
        let known: [String: String] = [
            "kl-spike": String(localized: "KL divergence spiked"),
            "non-finite-loss": String(localized: "Loss became non-finite"),
            "non-finite-gradient": String(localized: "Gradient became non-finite"),
            "non-finite-weights": String(localized: "Weights became non-finite"),
            "value-loss-explosion": String(localized: "Value loss exploded"),
            "gradient-explosion": String(localized: "Gradient norm exploded"),
            "std-collapse": String(localized: "Policy noise collapsed"),
            "std-saturation": String(localized: "Policy noise saturated"),
            "action-saturation": String(localized: "Actions pinned at their limits"),
            "physics-instability": String(localized: "Physics became unstable"),
            "return-collapse": String(localized: "Return fell off a cliff"),
            "throughput-drop": String(localized: "Samples per second dropped"),
            "rollback": String(localized: "Rolled back to the last healthy checkpoint"),
            "lower-learning-rate": String(localized: "Lowered the learning rate"),
            "raise-learning-rate": String(localized: "Raised the learning rate limit"),
            "learning-rate-at-ceiling": String(localized: "Learning rate held at its limit"),
            "assist-not-needed": String(localized: "Balance assist not needed"),
            // The names the trainer writes today.
            "verified-promotion": String(localized: "Passed the stage evaluation"),
            "save-stage": String(localized: "Saved the verified checkpoint"),
            "curriculum-regression": String(localized: "Lost a previously passed stage"),
            "restore-verified-stage": String(localized: "Restored the verified checkpoint"),
            "return-collapsed": String(localized: "Reward fell sharply"),
            "value-loss-exploding": String(localized: "Value loss exploded"),
            "gradient-norm-exploding": String(localized: "Gradient norm exploded"),
            "log-std-collapsed": String(localized: "Policy noise collapsed"),
            "log-std-saturated": String(localized: "Policy noise saturated"),
            "non-finite-parameters": String(localized: "Weights became non-finite"),
            "non-finite-observation": String(localized: "Non-finite observations were dropped"),
            "environment-instability": String(localized: "Physics became unstable"),
            "evaluation-regression": String(localized: "Evaluation score fell"),
            "evaluation-failed": String(localized: "Evaluation could not run"),
            "checkpoint-unreadable": String(localized: "A checkpoint could not be read"),
            "unrecoverable": String(localized: "Training could not recover"),
            "unhealthy": String(localized: "Training was unhealthy"),
            "watch": String(localized: "Watching"),
            "stop": String(localized: "Stopped the run"),
            "kl-beyond-bound": String(localized: "KL divergence above its bound"),
            "samples-per-second-drop": String(localized: "Samples per second dropped"),
            "skip-minibatch": String(localized: "Skipped a minibatch"),
            "stop-epoch": String(localized: "Stopped the epoch early"),
            "reset-environment": String(localized: "Reset an unstable environment"),
            "stop-run": String(localized: "Stopped the run"),
        ]
        if let words = known[name] { return words }
        let spaced = name.replacingOccurrences(of: "-", with: " ").replacingOccurrences(of: "_", with: " ")
        guard let first = spaced.first else { return name }
        return first.uppercased() + spaced.dropFirst()
    }

    /// An evaluation metric ("survivalFraction": 0.98) as a label and a value with its unit ("Stayed upright", "98%").
    /// Unknown keys are split into words and shown as plain numbers.
    static func metric(_ key: String, _ value: Double) -> (label: String, value: String) {
        func fixed(_ digits: Int) -> String {
            value.isFinite ? value.formatted(.number.precision(.fractionLength(digits))) : number(value)
        }
        switch key {
        case "score": return (String(localized: "Score"), score(value))
        case "survivalFraction", "survivedFraction": return (String(localized: "Stayed upright"), score(value))
        case "planarVelocityError", "velocityError": return (String(localized: "Speed error"), String(localized: "\(fixed(2)) m/s"))
        case "yawRateError": return (String(localized: "Turn rate error"), String(localized: "\(fixed(2)) rad/s"))
        case "standDrift": return (String(localized: "Standing drift"), String(localized: "\(fixed(3)) m"))
        case "meanForwardDisplacementMetres": return (String(localized: "Forward displacement"), String(localized: "\(fixed(3)) m"))
        case "meanHeadingChangeRadians":
            let degrees = value * 180 / .pi
            return (String(localized: "Heading change"), String(localized: "\(degrees.formatted(.number.precision(.fractionLength(1))))°"))
        case "meanSurvivalSeconds": return (String(localized: "Mean survival"), String(localized: "\(fixed(2)) s"))
        case "footSlip": return (String(localized: "Planted foot speed"), String(localized: "\(fixed(3)) m/s"))
        case "meanPower": return (String(localized: "Mean power"), String(localized: "\(fixed(2)) W"))
        case "meanTorque": return (String(localized: "Mean torque"), String(localized: "\(fixed(2)) N·m"))
        case "energyPerMetre": return (String(localized: "Effort per metre"), fixed(2))
        case "largestPushNewtons": return (String(localized: "Largest push survived"), String(localized: "\(fixed(0)) N"))
        default:
            var words = ""
            for character in key {
                if character.isUppercase, !words.isEmpty { words.append(" ") }
                words.append(contentsOf: words.isEmpty ? character.uppercased() : character.lowercased())
            }
            return (plainWords(words), key.hasSuffix("Fraction") ? score(value) : number(value))
        }
    }

    /// Metric keys in reading order: the score first, then the rest by name.
    static func metricOrder(_ keys: some Sequence<String>) -> [String] {
        keys.sorted { a, b in a == "score" ? b != "score" : (b == "score" ? false : a < b) }
    }
}
