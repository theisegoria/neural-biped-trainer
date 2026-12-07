import Foundation

/// The `naturalness` layer of an evaluation suite: which scenarios are judged on how they walk, the reference bands,
/// and the gate. A scenario it applies to passes only if its thresholds pass and its naturalness gate passes.
///
/// The gate: the weighted mean of the band scores is at least `minimumScore`, the episodes made at least
/// `minimumStrides` complete strides, and every hard limit holds.
public struct NaturalnessCriteria: Codable, Sendable, Equatable {
    /// Names of the scenarios judged on naturalness. Gait is measured only in these.
    public var scenarios: [String]
    /// When false, bands marked human-specific are reported as not applicable (for non-human characters).
    public var humanReference: Bool
    public var minimumScore: Double
    public var minimumStrides: Int
    public var limits: [NaturalnessLimit]
    public var bands: [NaturalnessBand]
    public var analysis: GaitAnalysisOptions

    public init(scenarios: [String], humanReference: Bool = true, minimumScore: Double = 0.7, minimumStrides: Int = 4,
                limits: [NaturalnessLimit] = NaturalnessLimit.walking, bands: [NaturalnessBand] = NaturalnessBand.humanWalking,
                analysis: GaitAnalysisOptions = GaitAnalysisOptions()) {
        self.scenarios = scenarios
        self.humanReference = humanReference
        self.minimumScore = minimumScore
        self.minimumStrides = minimumStrides
        self.limits = limits
        self.bands = bands
        self.analysis = analysis
    }

    public func applies(to scenario: String) -> Bool { scenarios.contains(scenario) }

    /// Judges a scenario's measured metrics (which include the `gait.*` values).
    ///
    /// A band's metric that was not measured scores 0 when the scenario made fewer than `minimumStrides` strides;
    /// with enough strides, a metric that still cannot be measured is one the character cannot show (no arm group,
    /// for instance) and is reported as not applicable.
    public func assess(scenario: String, metrics: [String: Double]) -> NaturalnessAssessment {
        let froude = metrics[GaitMetric.froude.key]
        let strides = Int(metrics[GaitMetric.strides.key] ?? 0)
        let walked = strides >= minimumStrides
        var rows: [NaturalnessAssessment.Row] = []
        var weighted = 0.0, weights = 0.0
        for band in bands {
            let value = metrics["gait." + band.metric]
            let (lower, upper) = band.range(atFroude: froude)
            var row = NaturalnessAssessment.Row(metric: band.metric, value: value, lower: lower, upper: upper,
                                                status: .notApplicable, score: nil, weight: band.weight,
                                                verified: band.verified)
            if band.humanSpecific, !humanReference {
                row.status = .notApplicable
            } else if let value, value.isFinite {
                let score = band.score(value, froude: froude)
                row.score = score
                row.status = value < lower ? .below : (value > upper ? .above : .inBand)
                weighted += band.weight * score
                weights += band.weight
            } else if walked {
                row.status = .notApplicable
            } else {
                row.status = .notMeasured
                row.score = 0
                weights += band.weight
            }
            rows.append(row)
        }
        let score = weights > 0 ? weighted / weights : 0
        var failures: [String] = []
        let f = EvaluationFormat.number
        if !walked { failures.append("\(strides) complete strides, needs at least \(minimumStrides)") }
        if score < minimumScore { failures.append("naturalness \(f(score)), needs \(f(minimumScore))") }
        var brokenLimits: [NaturalnessLimit] = []
        for limit in limits {
            guard let value = metrics["gait." + limit.metric], !limit.isMet(by: value) else { continue }
            brokenLimits.append(limit)
            failures.append("\(limit.metric) = \(f(value)), limit \(limit.description) (\(limit.reason))")
        }
        var assessment = NaturalnessAssessment(scenario: scenario, score: score, minimumScore: minimumScore,
                                               strides: strides, passed: failures.isEmpty, failures: failures,
                                               rows: rows, summary: "")
        assessment.summary = NaturalnessSummary.paragraph(for: assessment, brokenLimits: brokenLimits,
                                                          minimumStrides: minimumStrides, humanReference: humanReference)
        return assessment
    }
}

/// A hard limit on one gait metric, checked whatever the naturalness score.
public struct NaturalnessLimit: Codable, Sendable, Equatable {
    /// The `GaitMetric` raw value.
    public var metric: String
    public var comparison: MetricThreshold.Comparison
    public var value: Double
    /// Why the limit exists, written into failures.
    public var reason: String

    public init(_ metric: GaitMetric, _ comparison: MetricThreshold.Comparison, _ value: Double, reason: String) {
        self.metric = metric.rawValue
        self.comparison = comparison
        self.value = value
        self.reason = reason
    }

    public func isMet(by measured: Double) -> Bool {
        guard measured.isFinite else { return false }
        return comparison == .atLeast ? measured >= value : measured <= value
    }

    public var description: String { "\(comparison == .atLeast ? "≥" : "≤") \(EvaluationFormat.number(value))" }

    /// The default limits: no flight phases while walking, and no extreme asymmetry.
    public static var walking: [NaturalnessLimit] {
        [NaturalnessLimit(.flightFraction, .atMost, 0.05, reason: "walking keeps a foot on the ground"),
         NaturalnessLimit(.stepLengthAsymmetry, .atMost, 0.3, reason: "extreme step-length asymmetry"),
         NaturalnessLimit(.stepTimeAsymmetry, .atMost, 0.3, reason: "extreme step-time asymmetry")]
    }
}

/// How one scenario's gait compares with the reference: each banded metric's value, band, status and score, the
/// weighted score, the gate's verdict and a plain-language summary.
public struct NaturalnessAssessment: Codable, Sendable, Equatable {
    public enum Status: String, Codable, Sendable {
        case inBand, below, above, notMeasured, notApplicable

        /// A short marker for tables.
        public var marker: String {
            switch self {
            case .inBand: "in"
            case .below: "LOW"
            case .above: "HIGH"
            case .notMeasured: "not measured"
            case .notApplicable: "n/a"
            }
        }
    }

    public struct Row: Codable, Sendable, Equatable {
        /// The `GaitMetric` raw value.
        public var metric: String
        public var value: Double?
        public var lower: Double
        public var upper: Double
        public var status: Status
        /// The band score in [0, 1]; `nil` when not applicable.
        public var score: Double?
        public var weight: Double
        /// Whether the band has been checked against its source.
        public var verified: Bool
    }

    public var scenario: String
    /// Weighted mean of the applicable band scores, in [0, 1].
    public var score: Double
    public var minimumScore: Double
    public var strides: Int
    public var passed: Bool
    /// Why the gate failed; empty when it passed.
    public var failures: [String]
    public var rows: [Row]
    /// A plain-language paragraph describing the gait.
    public var summary: String

    /// The row of `metric`, if it has a band.
    public func row(_ metric: GaitMetric) -> Row? { rows.first { $0.metric == metric.rawValue } }
}
