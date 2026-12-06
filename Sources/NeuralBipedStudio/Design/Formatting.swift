import Foundation

/// Short, localised text for numbers that recur in the interface.
enum Formatting {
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
}
