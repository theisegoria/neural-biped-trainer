import Foundation

/// Plain-language descriptions of a gait, built from which metrics fall outside their bands and in which direction.
enum NaturalnessSummary {
    static func paragraph(for assessment: NaturalnessAssessment, brokenLimits: [NaturalnessLimit], minimumStrides: Int,
                          humanReference: Bool) -> String {
        let f = EvaluationFormat.number
        var sentences: [String] = []
        if assessment.strides < minimumStrides {
            sentences.append(assessment.strides == 0
                ? "Takes no complete strides, so its gait cannot be judged."
                : "Takes only \(assessment.strides) complete stride\(assessment.strides == 1 ? "" : "s") "
                    + "(needs \(minimumStrides)), too few to judge its gait.")
        }
        let phrases = traits(assessment, brokenLimits: brokenLimits)
        if !phrases.isEmpty {
            sentences.append("Walks with \(list(phrases)).")
        } else if assessment.strides >= minimumStrides {
            sentences.append("Walks within the reference on every measured metric.")
        }
        var closing = "Naturalness \(f(assessment.score)) (needs \(f(assessment.minimumScore))): "
            + (assessment.passed ? "passes." : "fails.")
        if !humanReference { closing += " Human-specific bands were not applied." }
        sentences.append(closing)
        return sentences.joined(separator: " ")
    }

    /// Noun phrases for the out-of-band metrics, in reading order.
    static func traits(_ assessment: NaturalnessAssessment, brokenLimits: [NaturalnessLimit]) -> [String] {
        func status(_ metric: GaitMetric) -> NaturalnessAssessment.Status? { assessment.row(metric)?.status }
        func high(_ metric: GaitMetric) -> Bool { status(metric) == .above }
        func low(_ metric: GaitMetric) -> Bool { status(metric) == .below }
        var phrases: [String] = []

        switch (status(.strideLength), status(.strideFrequency)) {
        case (.below, .above): phrases.append("short, quick steps")
        case (.above, .below): phrases.append("long, slow strides")
        case (.below, _): phrases.append("short steps")
        case (.above, _): phrases.append("overlong strides")
        case (_, .above): phrases.append("a hurried cadence")
        case (_, .below): phrases.append("a slow cadence")
        default: break
        }
        if high(.dutyFactor) || high(.doubleSupportFraction) {
            phrases.append("a long double-support phase, like a cautious shuffle")
        } else if low(.dutyFactor) || low(.doubleSupportFraction) {
            phrases.append("little double support")
        }
        if brokenLimits.contains(where: { $0.metric == GaitMetric.flightFraction.rawValue }) {
            phrases.append("flight phases, as in running or hopping")
        }
        let lengthLimp = high(.stepLengthAsymmetry), timeLimp = high(.stepTimeAsymmetry)
        if lengthLimp || timeLimp {
            let what = lengthLimp && timeLimp ? "lengths and timing" : (lengthLimp ? "lengths" : "timing")
            phrases.append("a limp (uneven step \(what))")
        }
        if high(.stepWidth) { phrases.append("a wide stance") } else if low(.stepWidth) {
            phrases.append("a narrow, nearly in-line stance")
        }
        if low(.swingClearance) { phrases.append("feet that barely clear the ground") } else if high(.swingClearance) {
            phrases.append("high-stepping feet")
        }
        if high(.stanceSlip) { phrases.append("feet that slide while planted") }
        if high(.touchdownSpeed) { phrases.append("hard foot strikes") }
        if high(.comExcursion) { phrases.append("a bouncing body") } else if low(.comExcursion) {
            phrases.append("a flat, gliding body")
        }
        if high(.headAcceleration) { phrases.append("a jolting head") }
        if high(.trunkPitchRange) { phrases.append("a trunk that rocks forward and back") }
        if high(.trunkRollRange) { phrases.append("a trunk that sways side to side") }
        if low(.armSwing) { phrases.append("no arm swing") } else if high(.armSwing) { phrases.append("flailing arms") }
        if low(.armLegCoordination), !low(.armSwing) { phrases.append("arms out of step with the legs") }
        if high(.actionJitter) || high(.torqueJitter) { phrases.append("jittery control") }
        if high(.strideTimeVariability) { phrases.append("an irregular rhythm") }
        if high(.costOfTransport) { phrases.append("a high energy cost") }
        if high(.froude) { phrases.append("a speed beyond a walk") }
        return phrases
    }

    /// "a", "a and b", "a, b and c".
    static func list(_ items: [String]) -> String {
        guard items.count > 1, let last = items.last else { return items.first ?? "" }
        return items.dropLast().joined(separator: ", ") + " and " + last
    }
}
