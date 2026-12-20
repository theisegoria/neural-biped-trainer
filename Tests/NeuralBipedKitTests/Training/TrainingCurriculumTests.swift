import Foundation
import Testing
@testable import NeuralBipedKit

@Suite struct TrainingCurriculumTests {
    static let stages = [
        CurriculumStage(name: "stand", overrides: StageOverrides(pushForceNewtons: 0...0), assist: AssistSchedule(start: 1, end: 0.4),
                        promotion: PromotionRule(consecutivePasses: 2,
                                                 fallback: TrainingThresholds(minimumMeanEpisodeLength: 100, consecutiveUpdates: 3)),
                        demotion: nil),
        CurriculumStage(name: "walk", assist: AssistSchedule(start: 0.4, end: 0),
                        promotion: PromotionRule(consecutivePasses: 2, fallback: TrainingThresholds(minimumMeanEpisodeLength: 150)),
                        demotion: DemotionRule(scoreBelow: 0.3, consecutiveEvaluations: 2)),
        CurriculumStage(name: "final", assist: .off, demotion: DemotionRule(scoreBelow: 0.3, consecutiveEvaluations: 2)),
    ]

    // `#expect` cannot take mutating calls, so these return the event first.
    func evaluate(_ c: inout Curriculum, _ passed: Int, of total: Int) -> CurriculumEvent? {
        c.observe(evaluation: report(passed: passed, of: total))
    }

    func train(_ c: inout Curriculum, length: Double?, return meanReturn: Double? = 1) -> CurriculumEvent? {
        c.observe(meanEpisodeLength: length, meanReturn: meanReturn)
    }

    @Test func configuredPromotionScoreStillRequiresConsecutiveEvaluations() {
        var stages = Self.stages
        stages[0].promotion.minimumScore = 0.75
        var c = Curriculum(stages: stages)
        #expect(evaluate(&c, 3, of: 4) == nil)
        #expect(evaluate(&c, 2, of: 4) == nil)
        #expect(evaluate(&c, 3, of: 4) == nil)
        #expect(evaluate(&c, 3, of: 4) == .promoted(from: "stand", to: "walk", byFallback: false))
    }

    /// The `holdpromotion` trial arm asks the first locomotion stage for four passes in a row instead of two. A failed
    /// evaluation starts the count again, and the other stages keep their own rule.
    @Test func heldPromotionWaitsForFourPassesInARow() throws {
        var stages = CurriculumStage.locomotionDefaults(environment: BipedEnvironmentConfiguration(), episodeSteps: 1200)
        #expect(stages.map(\.promotion.consecutivePasses) == [2, 2, 2])
        stages[0].promotion.consecutivePasses = 4
        let decoded = try JSONDecoder().decode([CurriculumStage].self, from: JSONEncoder().encode(stages))
        #expect(decoded.map(\.promotion.consecutivePasses) == [4, 2, 2])
        var c = Curriculum(stages: decoded)
        for _ in 0..<3 { #expect(evaluate(&c, 1, of: 1) == nil) }
        #expect(evaluate(&c, 0, of: 1) == nil)
        #expect(c.state.consecutivePasses == 0)
        for _ in 0..<3 { #expect(evaluate(&c, 1, of: 1) == nil) }
        #expect(c.stage.name == "assisted-standing")
        #expect(evaluate(&c, 1, of: 1) == .promoted(from: "assisted-standing", to: "assisted-walking", byFallback: false))
        #expect(evaluate(&c, 2, of: 2) == nil)
        #expect(evaluate(&c, 2, of: 2) == .promoted(from: "assisted-walking", to: "walking", byFallback: false))
    }

    @Test func promotionNeedsConsecutivePassesAndAssistAnnealsDownOnly() {
        var c = Curriculum(stages: Self.stages)
        #expect(c.assistStrength == 1)
        let first = evaluate(&c, 1, of: 2)
        #expect(first == nil)
        #expect(abs(c.assistStrength - 0.7) < 1e-9) // half competence: 1 + (0.4 - 1) × 0.5
        let second = evaluate(&c, 0, of: 2)
        #expect(second == nil)
        #expect(abs(c.assistStrength - 0.7) < 1e-9) // never rises within a stage
        let third = evaluate(&c, 2, of: 2)
        #expect(third == nil)
        let fourth = evaluate(&c, 2, of: 2)
        #expect(fourth == .promoted(from: "stand", to: "walk", byFallback: false))
        #expect(c.stage.name == "walk")
        #expect(c.assistStrength == 0.4)
        #expect(c.environment(base: BipedEnvironmentConfiguration()).assistStrength == 0.4)
    }

    /// After a promotion, failing the new stage's scenarios is not a regression; losing the old ones is.
    @Test func steppingBackIsJudgedOnWhatThePolicyWasPromotedOn() {
        func staged(stand: Bool, walk: Int) -> EvaluationReport {
            EvaluationReport(suite: "fake", scenarios: [.init(name: "stand", passed: stand, metrics: [:])]
                + (0..<4).map { .init(name: "walk\($0)", passed: $0 < walk, metrics: [:]) })
        }
        let standOnly = EvaluationReport(suite: "fake", scenarios: [.init(name: "stand", passed: true, metrics: [:])])
        var c = Curriculum(stages: Self.stages)
        _ = c.observe(evaluation: standOnly)
        #expect(c.observe(evaluation: standOnly) == .promoted(from: "stand", to: "walk", byFallback: false))
        #expect(c.state.promotedOn == ["stand"])
        // Standing still passes, walking not yet: 20% overall, below the 30% line, but nothing was lost.
        for _ in 0..<6 { #expect(c.observe(evaluation: staged(stand: true, walk: 0)) == nil) }
        #expect(c.stage.name == "walk")
        // Standing is lost: that is a regression, even with some walking scenarios passing.
        #expect(c.observe(evaluation: staged(stand: false, walk: 2)) == nil)
        #expect(c.observe(evaluation: staged(stand: false, walk: 2)) == .demoted(from: "walk", to: "stand"))
        #expect(c.state.promotedOn == nil)
    }

    @Test func regressionStepsBackAndFinalStageHasNoAssist() {
        var c = Curriculum(stages: Self.stages, state: { var s = CurriculumState(assist: 0.4); s.stageIndex = 1; return s }())
        let first = evaluate(&c, 0, of: 4)
        #expect(first == nil)
        let second = evaluate(&c, 0, of: 4)
        #expect(second == .demoted(from: "walk", to: "stand"))
        #expect(c.assistStrength == 1)
        #expect(c.environment(base: BipedEnvironmentConfiguration()).pushes.forceNewtons == 0...0)

        var final = Curriculum(stages: Self.stages, state: { var s = CurriculumState(assist: 0.9); s.stageIndex = 2; return s }())
        #expect(final.isFinalStage)
        #expect(final.assistStrength == 0)
        // Passing in the final stage never promotes past it.
        let passes = [evaluate(&final, 2, of: 2), evaluate(&final, 2, of: 2)]
        #expect(passes == [nil, nil])
    }

    /// Training with the assist on lowers it one step at a time, never in one jump, and never below the stage's end.
    @Test func assistComesDownStepByStepOnTrainingStatistics() {
        var c = Curriculum(stages: Self.stages)
        let step = (1 - 0.4) / Double(AssistSchedule.trainingSteps)
        c.annealOnTraining(meanEpisodeLength: nil, meanReturn: nil)
        c.annealOnTraining(meanEpisodeLength: 50, meanReturn: 1)
        #expect(c.assistStrength == 1)
        // One update whose episodes ran the whole time limit is one step, not the whole way.
        c.annealOnTraining(meanEpisodeLength: 1_000_000, meanReturn: 1)
        #expect(abs(c.assistStrength - (1 - step)) < 1e-9)
        for _ in 0..<100 { c.annealOnTraining(meanEpisodeLength: 120, meanReturn: 1) }
        #expect(abs(c.assistStrength - 0.4) < 1e-9)
        #expect(c.stage.name == "stand", "annealing never promotes")
        // The final stage has no assist to lower.
        var final = Curriculum(stages: Self.stages, state: { var s = CurriculumState(assist: 0.9); s.stageIndex = 2; return s }())
        final.annealOnTraining(meanEpisodeLength: 1_000, meanReturn: 1)
        #expect(final.assistStrength == 0)
    }

    @Test func verifiedRecoveryKeepsTheLowerEffectiveAssist() {
        var previous = CurriculumState(assist: 0.15)
        previous.stageIndex = 1
        var curriculum = Curriculum(stages: Self.stages, state: previous)
        let strength = curriculum.assistStrength
        for _ in 0..<10 { _ = train(&curriculum, length: 10, return: 0) }
        #expect(curriculum.state.stageIndex == 0)
        curriculum.limitAssist(to: strength)
        #expect(curriculum.environment(base: .init()).assistStrength == 0.15)
        curriculum.limitAssist(to: 0.5)
        #expect(curriculum.assistStrength == 0.15)
    }

    @Test func fallbackPromotionIsMarkedWeaker() {
        var c = Curriculum(stages: Self.stages)
        let early = [train(&c, length: nil, return: nil), train(&c, length: 50)]
        #expect(early == [nil, nil])
        #expect(c.assistStrength == 1, "episodes below the threshold do not lower the assist")
        // 120, then 90 breaks the streak, then three in a row promote.
        let streak = [120.0, 90, 120, 120].map { train(&c, length: $0) }
        #expect(streak == [nil, nil, nil, nil])
        let promoted = train(&c, length: 120)
        #expect(promoted == .promoted(from: "stand", to: "walk", byFallback: true))
        // In "walk", episodes far shorter than the previous stage's threshold for 10 updates step back.
        let short = (0..<9).map { _ in train(&c, length: 10, return: 0) }
        #expect(short.allSatisfy { $0 == nil })
        let demoted = train(&c, length: 10, return: 0)
        #expect(demoted == .demoted(from: "walk", to: "stand"))
    }

    @Test func emptyCurriculumIsOneFinalStage() {
        let c = Curriculum(stages: [])
        #expect(c.isFinalStage)
        #expect(c.stage.name == "default")
        #expect(c.assistStrength == 0)
    }
}

@Suite struct TrainingSupervisorTests {
    typealias F = TrainingFixtures

    func observe(_ s: inout Supervisor, _ report: UpdateReport, saturation: Double = 0, finite: Bool = true,
                 instability: Int = 0) -> SupervisorDecision {
        s.observe(UpdateObservation(report: report, samples: 1000, instabilityResets: instability, saturationFraction: saturation,
                                    parametersFinite: finite))
    }

    @Test func healthyRunsAreLeftAlone() {
        var s = Supervisor(configuration: SupervisorConfiguration())
        for i in 1...10 {
            let d = observe(&s, F.update(i))
            #expect(d.response == .none)
            #expect(d.health == .healthy)
        }
        let healthy = s.checkpointWritten()
        #expect(healthy)
    }

    @Test func eachResponseLevel() {
        // Watch: a throughput drop.
        var watch = Supervisor(configuration: SupervisorConfiguration())
        for i in 1...5 { _ = observe(&watch, F.update(i)) }
        let slow = observe(&watch, F.update(6, samplesPerSecond: 100))
        #expect(slow.response == .watch)
        #expect(slow.findings.map(\.signal) == ["samples-per-second-drop"])
        #expect(slow.health == .watching)
        let systemOnly = watch.checkpointWritten()
        #expect(systemOnly) // a system signal does not make a checkpoint unhealthy

        // Lower the learning rate: KL beyond its bound for 3 updates, then cooldown keeps it to a watch.
        var kl = Supervisor(configuration: SupervisorConfiguration())
        let firstTwo = [observe(&kl, F.update(1, kl: 0.05)).response, observe(&kl, F.update(2, kl: 0.05)).response]
        #expect(firstTwo == [.none, .none])
        let lower = observe(&kl, F.update(3, kl: 0.05))
        #expect(lower.response == .lowerLearningRate)
        #expect(lower.health == .recovering)
        kl.loweredLearningRate()
        let cooling = observe(&kl, F.update(4, kl: 0.05))
        #expect(cooling.response == .watch)
        let klHealthy = kl.checkpointWritten()
        #expect(!klHealthy)

        // Roll back: every minibatch non-finite.
        var nan = Supervisor(configuration: SupervisorConfiguration())
        _ = observe(&nan, F.update(1))
        let rollback = observe(&nan, F.update(2, skipped: 4))
        #expect(rollback.response == .rollBack)
        #expect(rollback.findings.contains { $0.signal == "non-finite-loss" })
        // Non-finite parameters alone also roll back.
        var parameters = Supervisor(configuration: SupervisorConfiguration())
        let nonFinite = observe(&parameters, F.update(1), finite: false)
        #expect(nonFinite.response == .rollBack)

        // Saturated actions: watched, then the ceiling is lowered once it lasts.
        var saturated = Supervisor(configuration: SupervisorConfiguration())
        let firstSaturated = observe(&saturated, F.update(1), saturation: 0.6)
        #expect(firstSaturated.response == .watch)
        for i in 2...5 { _ = observe(&saturated, F.update(i), saturation: 0.9) }
        let lasting = observe(&saturated, F.update(6), saturation: 0.9)
        #expect(lasting.response == .lowerLearningRate)

        // Unstable physics is noted.
        var physics = Supervisor(configuration: SupervisorConfiguration())
        let unstable = observe(&physics, F.update(1), instability: 50)
        #expect(unstable.findings.map(\.signal) == ["environment-instability"])
    }

    @Test func repeatedRollbacksWithoutProgressStopWithADiagnosis() {
        var s = Supervisor(configuration: SupervisorConfiguration())
        _ = observe(&s, F.update(1))
        for attempt in 1...3 {
            let d = observe(&s, F.update(2, skipped: 4))
            #expect(d.response == .rollBack, "attempt \(attempt)")
            s.rolledBack(toUpdate: 1, causes: d.findings.map(\.signal))
        }
        let last = observe(&s, F.update(2, skipped: 4))
        #expect(last.response == .stop)
        #expect(last.health == .failing)
        let diagnosis = last.diagnosis ?? ""
        #expect(diagnosis.contains("3 rollbacks"))
        #expect(diagnosis.contains("non-finite-loss"))
        #expect(diagnosis.contains("reward weights"))

        // Progress (a new best) resets the count.
        var p = Supervisor(configuration: SupervisorConfiguration())
        for _ in 1...3 {
            _ = observe(&p, F.update(2, skipped: 4))
            p.rolledBack(toUpdate: 1, causes: ["non-finite-loss"])
        }
        p.noteProgress()
        let afterProgress = observe(&p, F.update(2, skipped: 4))
        #expect(afterProgress.response == .rollBack)
    }

    @Test func rollbackForgetsTheReportsAfterTheCheckpoint() {
        var s = Supervisor(configuration: SupervisorConfiguration())
        for i in 1...6 { _ = observe(&s, F.update(i, kl: i > 3 ? 0.05 : 0.005)) }
        #expect(s.state.recentReports.count == 6)
        s.rolledBack(toUpdate: 3, causes: ["kl-beyond-bound"])
        #expect(s.state.recentReports.map(\.update) == [1, 2, 3])
        #expect(s.state.rollbacks == 1)
        let next = observe(&s, F.update(4))
        #expect(next.response == .none)
    }

    @Test func healthyCheckpointBookkeeping() {
        var s = Supervisor(configuration: SupervisorConfiguration())
        _ = observe(&s, F.update(1))
        let first = s.checkpointWritten()
        _ = observe(&s, F.update(2, skipped: 1)) // some minibatches skipped: watched, but not healthy
        _ = observe(&s, F.update(3))
        let second = s.checkpointWritten()
        _ = observe(&s, F.update(4))
        let third = s.checkpointWritten()
        #expect([first, second, third] == [true, false, true])
    }

    @Test func evaluationRegressionRollsBackToTheBest() {
        var s = Supervisor(configuration: SupervisorConfiguration())
        let responses = [s.observeEvaluation(score: 0.9, best: nil).response, s.observeEvaluation(score: 0.5, best: 0.9).response]
        #expect(responses == [.none, .watch])
        let d = s.observeEvaluation(score: 0.5, best: 0.9)
        #expect(d.response == .rollBack)
        #expect(d.findings.first?.signal == "evaluation-regression")
        let recovered = s.observeEvaluation(score: 0.85, best: 0.9)
        #expect(recovered.response == .none)
    }
}
