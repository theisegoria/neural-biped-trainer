import Foundation

// Records a training run writes and the app reads. Each carries a `schema` string naming its version; a reader
// rejects a schema it does not know rather than guess. All are encoded with sorted keys (`FormatsJSON`), so the same
// record always gives the same bytes.

/// A schema check shared by the records' decoders.
private func decodeSchema<K: CodingKey>(_ container: KeyedDecodingContainer<K>, key: K, expected: String) throws -> String {
    let schema = try container.decode(String.self, forKey: key)
    guard schema == expected else {
        throw DecodingError.dataCorruptedError(forKey: key, in: container,
                                               debugDescription: "schema \"\(schema)\" is not \"\(expected)\"")
    }
    return schema
}

/// The run's state as a whole, rewritten (atomically) as it changes: `status.json`.
public struct RunStatus: Codable, Sendable, Equatable {
    public static let currentSchema = "neural-biped-run-status/1"

    public enum State: String, Codable, Sendable, CaseIterable {
        case preparing, training, evaluating, paused, finished, failed, stopped
    }

    /// The supervisor's view of training health.
    public enum Health: String, Codable, Sendable, CaseIterable {
        /// Nothing unusual.
        case healthy
        /// A signal is outside its band; the supervisor is watching or has made a small adjustment.
        case watching
        /// The supervisor has intervened (rolled back, lowered the learning rate) and the run continues.
        case recovering
        /// The run cannot be recovered and is stopping.
        case failing
    }

    public var schema: String = RunStatus.currentSchema
    public var state: State
    /// Fraction of the run's budget completed, 0...1.
    public var progress: Double
    public var totalSteps: Int
    public var updateIndex: Int
    public var elapsedSeconds: Double
    public var samplesPerSecond: Double
    public var curriculumStage: String?
    public var latestEvaluationScore: Double?
    public var bestEvaluationScore: Double?
    public var health: Health
    public var message: String?

    public init(state: State, progress: Double, totalSteps: Int, updateIndex: Int, elapsedSeconds: Double,
                samplesPerSecond: Double, curriculumStage: String? = nil, latestEvaluationScore: Double? = nil,
                bestEvaluationScore: Double? = nil, health: Health = .healthy, message: String? = nil) {
        self.state = state
        self.progress = progress
        self.totalSteps = totalSteps
        self.updateIndex = updateIndex
        self.elapsedSeconds = elapsedSeconds
        self.samplesPerSecond = samplesPerSecond
        self.curriculumStage = curriculumStage
        self.latestEvaluationScore = latestEvaluationScore
        self.bestEvaluationScore = bestEvaluationScore
        self.health = health
        self.message = message
    }

    private enum CodingKeys: String, CodingKey {
        case schema, state, progress, totalSteps, updateIndex, elapsedSeconds, samplesPerSecond, curriculumStage,
             latestEvaluationScore, bestEvaluationScore, health, message
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        schema = try decodeSchema(c, key: .schema, expected: Self.currentSchema)
        state = try c.decode(State.self, forKey: .state)
        progress = try c.decode(Double.self, forKey: .progress)
        totalSteps = try c.decode(Int.self, forKey: .totalSteps)
        updateIndex = try c.decode(Int.self, forKey: .updateIndex)
        elapsedSeconds = try c.decode(Double.self, forKey: .elapsedSeconds)
        samplesPerSecond = try c.decode(Double.self, forKey: .samplesPerSecond)
        curriculumStage = try c.decodeIfPresent(String.self, forKey: .curriculumStage)
        latestEvaluationScore = try c.decodeIfPresent(Double.self, forKey: .latestEvaluationScore)
        bestEvaluationScore = try c.decodeIfPresent(Double.self, forKey: .bestEvaluationScore)
        health = try c.decode(Health.self, forKey: .health)
        message = try c.decodeIfPresent(String.self, forKey: .message)
    }
}

/// One line of `metrics.jsonl`, written after every update.
public struct MetricsRecord: Codable, Sendable, Equatable {
    public static let currentSchema = "neural-biped-metrics/1"

    public var schema: String = MetricsRecord.currentSchema
    public var updateIndex: Int
    public var totalSteps: Int
    public var wallTimeSeconds: Double
    public var meanReturn: Double
    public var meanEpisodeLength: Double
    public var policyLoss: Double
    public var valueLoss: Double
    public var approximateKL: Double
    public var clipFraction: Double
    public var entropy: Double
    public var learningRate: Double
    public var gradientNorm: Double
    /// Mean value of each reward term over the update's samples, by term name.
    public var rewardTerms: [String: Double]
    public var collectSamplesPerSecond: Double
    public var updateSamplesPerSecond: Double
    /// Raw wall times avoid conflating rollout rows and mirrored, multi-epoch gradient samples.
    public struct Work: Codable, Sendable, Equatable {
        public var collectionSeconds, updateSeconds, assistStrength, saturationFraction: Double
        public var minibatches, nonFiniteMinibatches, epochsCompleted, completedEpisodes: Int
        public var earlyStopped: Bool
        public var stage: String
        public var maximumKL, maximumGradientNorm, minimumLogStd, meanLogStd, maximumLogStd, explainedVariance: Double
    }
    public var work: Work?

    public init(updateIndex: Int, totalSteps: Int, wallTimeSeconds: Double, meanReturn: Double, meanEpisodeLength: Double,
                policyLoss: Double, valueLoss: Double, approximateKL: Double, clipFraction: Double, entropy: Double,
                learningRate: Double, gradientNorm: Double, rewardTerms: [String: Double],
                collectSamplesPerSecond: Double, updateSamplesPerSecond: Double) {
        self.updateIndex = updateIndex
        self.totalSteps = totalSteps
        self.wallTimeSeconds = wallTimeSeconds
        self.meanReturn = meanReturn
        self.meanEpisodeLength = meanEpisodeLength
        self.policyLoss = policyLoss
        self.valueLoss = valueLoss
        self.approximateKL = approximateKL
        self.clipFraction = clipFraction
        self.entropy = entropy
        self.learningRate = learningRate
        self.gradientNorm = gradientNorm
        self.rewardTerms = rewardTerms
        self.collectSamplesPerSecond = collectSamplesPerSecond
        self.updateSamplesPerSecond = updateSamplesPerSecond
    }

    private enum CodingKeys: String, CodingKey {
        case schema, updateIndex, totalSteps, wallTimeSeconds, meanReturn, meanEpisodeLength, policyLoss, valueLoss,
             approximateKL, clipFraction, entropy, learningRate, gradientNorm, rewardTerms, collectSamplesPerSecond,
             updateSamplesPerSecond, work
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        schema = try decodeSchema(c, key: .schema, expected: Self.currentSchema)
        updateIndex = try c.decode(Int.self, forKey: .updateIndex)
        totalSteps = try c.decode(Int.self, forKey: .totalSteps)
        wallTimeSeconds = try c.decode(Double.self, forKey: .wallTimeSeconds)
        meanReturn = try c.decode(Double.self, forKey: .meanReturn)
        meanEpisodeLength = try c.decode(Double.self, forKey: .meanEpisodeLength)
        policyLoss = try c.decode(Double.self, forKey: .policyLoss)
        valueLoss = try c.decode(Double.self, forKey: .valueLoss)
        approximateKL = try c.decode(Double.self, forKey: .approximateKL)
        clipFraction = try c.decode(Double.self, forKey: .clipFraction)
        entropy = try c.decode(Double.self, forKey: .entropy)
        learningRate = try c.decode(Double.self, forKey: .learningRate)
        gradientNorm = try c.decode(Double.self, forKey: .gradientNorm)
        rewardTerms = try c.decode([String: Double].self, forKey: .rewardTerms)
        collectSamplesPerSecond = try c.decode(Double.self, forKey: .collectSamplesPerSecond)
        updateSamplesPerSecond = try c.decode(Double.self, forKey: .updateSamplesPerSecond)
        work = try c.decodeIfPresent(Work.self, forKey: .work)
    }
}

/// Something the supervisor did, and why: one line of `interventions.jsonl`.
public struct InterventionRecord: Codable, Sendable, Equatable {
    public static let currentSchema = "neural-biped-intervention/1"

    public var schema: String = InterventionRecord.currentSchema
    /// Seconds since the run started.
    public var timeSeconds: Double
    public var updateIndex: Int
    /// The signal that triggered it, e.g. "kl-spike", "non-finite-loss".
    public var signal: String
    /// What was done, e.g. "rollback", "lower-learning-rate".
    public var action: String
    public var detail: String

    public init(timeSeconds: Double, updateIndex: Int, signal: String, action: String, detail: String) {
        self.timeSeconds = timeSeconds
        self.updateIndex = updateIndex
        self.signal = signal
        self.action = action
        self.detail = detail
    }

    private enum CodingKeys: String, CodingKey { case schema, timeSeconds, updateIndex, signal, action, detail }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        schema = try decodeSchema(c, key: .schema, expected: Self.currentSchema)
        timeSeconds = try c.decode(Double.self, forKey: .timeSeconds)
        updateIndex = try c.decode(Int.self, forKey: .updateIndex)
        signal = try c.decode(String.self, forKey: .signal)
        action = try c.decode(String.self, forKey: .action)
        detail = try c.decode(String.self, forKey: .detail)
    }
}

/// The result of an evaluation suite (nominal or robustness) on one policy.
public struct EvaluationReport: Codable, Sendable, Equatable {
    public static let currentSchema = "neural-biped-evaluation/1"

    public struct ScenarioResult: Codable, Sendable, Equatable {
        public var name: String
        public var passed: Bool
        /// Measured values, by metric name (survival fraction, velocity error, energy...).
        public var metrics: [String: Double]
        public var note: String?

        public init(name: String, passed: Bool, metrics: [String: Double], note: String? = nil) {
            self.name = name
            self.passed = passed
            self.metrics = metrics
            self.note = note
        }
    }

    public var schema: String = EvaluationReport.currentSchema
    public var suite: String
    public var scenarios: [ScenarioResult]
    public var passed: Bool

    /// A report whose overall result is that every scenario passed.
    public init(suite: String, scenarios: [ScenarioResult]) {
        self.suite = suite
        self.scenarios = scenarios
        passed = !scenarios.isEmpty && scenarios.allSatisfy(\.passed)
    }

    private enum CodingKeys: String, CodingKey { case schema, suite, scenarios, passed }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        schema = try decodeSchema(c, key: .schema, expected: Self.currentSchema)
        suite = try c.decode(String.self, forKey: .suite)
        scenarios = try c.decode([ScenarioResult].self, forKey: .scenarios)
        passed = try c.decode(Bool.self, forKey: .passed)
    }
}
