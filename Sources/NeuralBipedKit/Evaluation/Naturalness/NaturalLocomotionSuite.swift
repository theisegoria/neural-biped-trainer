import Foundation

extension EvaluationSuite {
    /// The name of the built-in suite with the naturalness layer.
    public static let naturalLocomotionName = "natural-locomotion"

    /// The scenarios `naturalLocomotion(for:)` judges on naturalness: steady forward walking, where the human
    /// reference bands apply.
    public static let naturallyJudgedScenarios = ["walk-forward-slow", "walk-forward-fast"]

    /// The locomotion suite plus the naturalness gates on its forward-walking scenarios.
    ///
    /// - Parameters:
    ///   - episodes: episodes per scenario (default 8).
    ///   - humanReference: false for non-human characters: bands marked human-specific are then reported as not
    ///     applicable, and only the generic ones (symmetry, slip, jitter, regularity, walking speed) are scored.
    public static func naturalLocomotion(for character: EvaluationCharacter, episodes: Int = 8,
                                         humanReference: Bool = true) -> EvaluationSuite {
        var suite = locomotion(for: character, episodes: episodes)
        suite.name = naturalLocomotionName
        suite.naturalness = NaturalnessCriteria(scenarios: naturallyJudgedScenarios, humanReference: humanReference)
        return suite
    }
}
