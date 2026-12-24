import Foundation

extension EvaluationSuite {
    /// The name of the built-in suite.
    public static let locomotionName = "locomotion"

    public static let signedTurnsName = "signed-turns"

    /// Matched initial conditions, physics and thresholds isolate the sign of the commanded rotation.
    public static func signedTurns(for character: EvaluationCharacter, episodes: Int = 8) -> EvaluationSuite {
        let original = locomotion(for: character, episodes: episodes)
        let turns = original.scenarios.filter { $0.name == "turn" }.flatMap { template in
            [1.0, -1.0].map { sign in
                var scenario = template
                let rate = sign * abs(template.commands[0].yawRate)
                scenario.name = sign > 0 ? "turn-left" : "turn-right"
                scenario.summary = "Turn on the spot at \(rate) rad/s."
                scenario.commands = [CommandSegment(yawRate: rate)]
                return scenario
            }
        }
        return EvaluationSuite(name: signedTurnsName, stages: ["turn"], scenarios: turns)
    }

    /// Stages of the built-in suite, in curriculum order.
    public static let locomotionStages = ["stand", "walk", "turn", "robust"]

    /// A built-in suite by name, adapted to `character`.
    public static func named(_ name: String, for character: EvaluationCharacter) throws -> EvaluationSuite {
        switch name {
        case locomotionName: return locomotion(for: character)
        case naturalLocomotionName: return naturalLocomotion(for: character)
        default:
            throw BipedError("There is no built-in evaluation suite named '\(name)'.",
                             recovery: "Use '\(locomotionName)' or '\(naturalLocomotionName)'.")
        }
    }

    /// The one scenario run on the training environment's seeded height field; every other scenario is on flat ground.
    public static let roughGroundScenario = "rough"
    public static let routeNames = ["rough", "ramp-up", "ramp-down", "stairs-up", "stairs-down"]

    /// Replay the same disturbances on a different layout, or hold the layout fixed and vary only the resets.
    public mutating func selectSeeds(evaluation: UInt64?, layout: UInt64?) {
        for i in scenarios.indices {
            if let evaluation {
                // A turn pair must retain identical initial conditions.
                scenarios[i].seed = evaluation &+ (name == Self.signedTurnsName ? 0 : UInt64(i))
            }
            if let layout, let kind = scenarios[i].course?.kind {
                scenarios[i].course = .course(kind, seed: layout)
            }
        }
    }

    /// The default suite, scaled to `character`.
    ///
    /// Scales: `S = sqrt(g h)` is the character's natural speed (h its standing root height); commands are fractions
    /// of the training command ranges; omitted directions use nonzero default challenges. Velocity tolerance `0.08 S`, yaw-rate tolerance `0.08 S / h`, standing drift
    /// `0.25 h`; push sizes are whole-body speed changes of 5, 10, 15 and 20% of `S`; added mass is 10% of the
    /// character's mass on its heaviest body outside the legs. Constant nonzero motion also caps tracking error
    /// at half the commanded planar speed or yaw magnitude, whichever is stricter than the absolute tolerance.
    /// Mixed schedules retain whole-scenario gates and also check each active axis and completion of each interval.
    ///
    /// - Parameter episodes: episodes per scenario (default 8). Fewer is faster and noisier.
    public static func locomotion(for character: EvaluationCharacter, episodes: Int = 8) -> EvaluationSuite {
        let h = character.nominalHeight, mass = character.totalMass, speed = character.speedScale
        let training = character.environment
        let commands = training.commands
        let planarTolerance = 0.08 * speed
        let yawTolerance = 0.08 * speed / h
        let defaults = BipedEnvironmentConfiguration.Commands()
        // A training preset may omit a direction. The full suite still challenges that motion:
        // never turn "walk backward", "sidestep" or "turn" into another standing test.
        // Preserve all existing nonzero targets. Fallback targets use the native default range,
        // with a tolerance floor so a motionless policy cannot pass the omitted challenge.
        let forwardMax = commands.forwardVelocity.upperBound > 0 ? commands.forwardVelocity.upperBound
            : max(defaults.forwardVelocity.upperBound, 4 * planarTolerance)
        let backward = commands.forwardVelocity.lowerBound < 0 ? 0.8 * commands.forwardVelocity.lowerBound
            : -max(-0.8 * defaults.forwardVelocity.lowerBound, 2 * planarTolerance)
        let lateral = commands.lateralVelocity.upperBound > 0 ? 0.8 * commands.lateralVelocity.upperBound
            : max(0.8 * defaults.lateralVelocity.upperBound, 2 * planarTolerance)
        let yaw = commands.yawRate.upperBound > 0 ? 0.8 * commands.yawRate.upperBound
            : max(0.8 * defaults.yawRate.upperBound, 2 * yawTolerance)
        let scales = ScoreScales(planarVelocity: planarTolerance, yawRate: yawTolerance)
        let nominalSurvival = 0.85, robustSurvival = 0.75
        let f = EvaluationFormat.number

        var scenarios: [EvaluationScenario] = []
        func add(_ name: String, _ stage: String, _ kind: EvaluationScenario.Kind, _ summary: String, seconds: Double,
                 commands: [CommandSegment], overrides: EnvironmentOverrides = EnvironmentOverrides(),
                 pushLevels: [PushLevel]? = nil, thresholds: [MetricThreshold]) {
            var gates = thresholds
            if commands.count == 1, let command = commands.first {
                // Absolute tolerances alone can credit standing still for small motion targets.
                // Keep those character-scaled gates and additionally require at least half-target tracking.
                // Zero axes retain their original gates; mixed schedules are checked per interval below.
                let planarSpeed = hypot(command.forward, command.lateral)
                let yawMagnitude = abs(command.yawRate)
                for i in gates.indices where gates[i].comparison == .atMost {
                    if gates[i].metric == EvaluationMetric.planarVelocityError.rawValue, planarSpeed > 0 {
                        gates[i].value = min(gates[i].value, 0.5 * planarSpeed)
                    } else if gates[i].metric == EvaluationMetric.yawRateError.rawValue, yawMagnitude > 0 {
                        gates[i].value = min(gates[i].value, 0.5 * yawMagnitude)
                    }
                }
            }
            if commands.count > 1 {
                let completion = thresholds.first { $0.metric == EvaluationMetric.survivalFraction.rawValue }?.value ?? nominalSurvival
                let planarLimit = thresholds.first { $0.metric == EvaluationMetric.planarVelocityError.rawValue }?.value ?? planarTolerance
                let yawLimit = thresholds.first { $0.metric == EvaluationMetric.yawRateError.rawValue }?.value ?? yawTolerance
                for (index, command) in commands.enumerated() where !command.isZero {
                    gates.append(MetricThreshold(metric: CommandSegmentAccumulator.key(index, "completionFraction"),
                                                 comparison: .atLeast, value: completion))
                    for axis in 0..<3 where command.vector[axis] != 0 {
                        gates.append(MetricThreshold(metric: CommandSegmentAccumulator.key(index, CommandSegmentAccumulator.axes[axis]),
                            comparison: .atMost, value: min(axis == 2 ? yawLimit : planarLimit, 0.5 * abs(command.vector[axis]))))
                    }
                }
            }
            scenarios.append(EvaluationScenario(
                name: name, stage: stage, kind: kind, summary: summary, durationSeconds: seconds, episodes: episodes,
                seed: 0xE7A1_0000 &+ UInt64(scenarios.count), commands: commands, overrides: overrides,
                pushLevels: pushLevels, thresholds: gates, scoreScales: scales))
        }
        func walking(_ planarFactor: Double = 1, _ yawFactor: Double = 1, survival: Double) -> [MetricThreshold] {
            [MetricThreshold(.survivalFraction, .atLeast, survival),
             MetricThreshold(.planarVelocityError, .atMost, planarFactor * planarTolerance),
             MetricThreshold(.yawRateError, .atMost, yawFactor * yawTolerance)]
        }

        // Nominal.
        add("stand", "stand", .nominal, "Stand still for 10 s.", seconds: 10, commands: [CommandSegment()],
            thresholds: [MetricThreshold(.survivalFraction, .atLeast, nominalSurvival),
                         MetricThreshold(.standDrift, .atMost, 0.25 * h)])
        let slow = 0.5 * forwardMax
        add("walk-forward-slow", "walk", .nominal, "Walk forward at \(f(slow)) m/s for 8 s.", seconds: 8,
            commands: [CommandSegment(forward: slow)], thresholds: walking(survival: nominalSurvival))
        add("walk-forward-fast", "walk", .nominal, "Walk forward at \(f(forwardMax)) m/s for 8 s.", seconds: 8,
            commands: [CommandSegment(forward: forwardMax)], thresholds: walking(survival: nominalSurvival))
        add("walk-backward", "walk", .nominal, "Walk backward at \(f(-backward)) m/s for 8 s.", seconds: 8,
            commands: [CommandSegment(forward: backward)], thresholds: walking(survival: nominalSurvival))
        add("sidestep", "walk", .nominal, "Step sideways to the left at \(f(lateral)) m/s for 8 s.", seconds: 8,
            commands: [CommandSegment(lateral: lateral)], thresholds: walking(survival: nominalSurvival))
        add("turn", "turn", .nominal, "Turn on the spot at \(f(yaw)) rad/s for 8 s.", seconds: 8,
            commands: [CommandSegment(yawRate: yaw)], thresholds: walking(survival: nominalSurvival))
        add("command-changes", "turn", .nominal,
            "Stand, walk, walk while turning, then sidestep, switching every 3 s for 12 s.", seconds: 12,
            commands: [CommandSegment(startSeconds: 0), CommandSegment(startSeconds: 3, forward: slow),
                       CommandSegment(startSeconds: 6, forward: slow, yawRate: 0.5 * yaw),
                       CommandSegment(startSeconds: 9, lateral: lateral)],
            thresholds: walking(1.5, 1.5, survival: nominalSurvival))

        // Robustness, while walking slowly unless stated.
        let walk = [CommandSegment(forward: slow)]
        let pushSeconds = max(training.pushes.durationSeconds, 1e-3)
        let levels = [0.05, 0.10, 0.15, 0.20].map { fraction in
            PushLevel(newtons: mass * fraction * speed / pushSeconds, speedChange: fraction * speed)
        }
        add("push", "robust", .robustness,
            "Stand still and take pushes every 2 s in seeded random directions, graded from \(f(levels[0].speedChange)) to "
                + "\(f(levels[levels.count - 1].speedChange)) m/s of whole-body speed change; reports the largest survived.",
            seconds: 6, commands: [CommandSegment()], overrides: EnvironmentOverrides(pushIntervalSeconds: 2),
            pushLevels: levels,
            thresholds: [MetricThreshold(.largestPushSurvived, .atLeast, levels[1].speedChange)])
        let lowFriction = 0.6 * training.randomization.frictionScale.lowerBound
        let highFriction = 1.25 * training.randomization.frictionScale.upperBound
        add("low-friction", "robust", .robustness, "Walk with friction scaled by \(f(lowFriction)) (below training).",
            seconds: 6, commands: walk, overrides: EnvironmentOverrides(frictionScale: lowFriction),
            thresholds: walking(1.5, 1.5, survival: robustSurvival))
        add("high-friction", "robust", .robustness, "Walk with friction scaled by \(f(highFriction)) (above training).",
            seconds: 6, commands: walk, overrides: EnvironmentOverrides(frictionScale: highFriction),
            thresholds: walking(1.5, 1.5, survival: robustSurvival))
        let load = loadBearingBody(character.description)
        add("added-mass", "robust", .robustness,
            "Walk carrying \(f(0.1 * mass)) kg (10% of body mass) on \(load).", seconds: 6, commands: walk,
            overrides: EnvironmentOverrides(addedMass: .init(body: load, kilograms: 0.1 * mass)),
            thresholds: walking(1.5, 1.5, survival: robustSurvival))
        add("observation-noise", "robust", .robustness, "Walk with twice the training observation noise.",
            seconds: 6, commands: walk, overrides: EnvironmentOverrides(observationNoiseScale: 2),
            thresholds: walking(1.5, 1.5, survival: robustSurvival))
        for delay in [1, 2] {
            add("action-delay-\(delay)", "robust", .robustness,
                "Walk with actions reaching the actuators \(delay) control step\(delay == 1 ? "" : "s") late.",
                seconds: 6, commands: walk, overrides: EnvironmentOverrides(actionDelaySteps: delay),
                thresholds: walking(1.5, 1.5, survival: robustSurvival))
        }
        for (name, scale) in [("weak-actuators", 0.8), ("strong-actuators", 1.2)] {
            add(name, "robust", .robustness, "Walk with actuator stiffness, damping and force limits scaled by \(f(scale)).",
                seconds: 6, commands: walk, overrides: EnvironmentOverrides(actuatorStrengthScale: scale),
                thresholds: walking(1.5, 1.5, survival: robustSurvival))
        }

        if training.terrainSensing != nil {
            // Fixed assessment routes are independent of training. The first and last commands run on level ground.
            let cruise = max(0.65, min(1, forwardMax))
            for (index, kind) in BipedEnvironmentConfiguration.Terrain.Kind.allCases.enumerated() {
                let course = BipedEnvironmentConfiguration.Terrain.course(kind, seed: 0x71A1_0039)
                let plan = [CommandSegment(forward: 0.65 * cruise),
                            CommandSegment(startSeconds: 1.4, forward: cruise),
                            CommandSegment(startSeconds: 9.5, forward: 0.65 * cruise)]
                let routeGate = MetricThreshold(metric: "course.successFraction", comparison: .atLeast, value: 7.0 / 8.0)
                add(routeNames[index], "robust", .robustness, "Cross the course and continue on the exit landing.",
                    seconds: 12, commands: plan, overrides: .init(frictionScale: index % 2 == 0 ? 0.9 : 1.1),
                    thresholds: walking(1.5, 1.5, survival: 7.0 / 8.0) + [routeGate])
                scenarios[scenarios.count - 1].course = course
            }
        } else if training.terrain != nil {
            add(roughGroundScenario, "robust", .robustness, "Walk forward on the seeded uneven ground.", seconds: 8, commands: walk,
                thresholds: walking(1.5, 1.5, survival: robustSurvival))
        }
        return EvaluationSuite(
            name: locomotionName, stages: locomotionStages, scenarios: scenarios,
            notEvaluated: training.terrain != nil || training.terrainSensing != nil ? [] : ["Uneven ground: not evaluated, because the environment has no terrain yet (flat ground only)."])
    }

    /// The heaviest body outside the legs, where added mass stands in for a carried load. Leg bodies are those on a
    /// foot's chain of parents below the lowest body shared by every foot.
    static func loadBearingBody(_ character: CharacterDescription) -> String {
        let parent = Dictionary(character.bodies.map { ($0.name, $0.parent) }, uniquingKeysWith: { first, _ in first })
        func chain(_ body: String) -> [String] {
            var result: [String] = [], current: String? = body
            while let name = current, result.count <= character.bodies.count {
                result.append(name)
                current = parent[name] ?? nil
            }
            return result
        }
        let chains = character.roles.feet.map { chain($0.body) }
        let shared = chains.dropFirst().reduce(Set(chains.first ?? [])) { $0.intersection($1) }
        var legs = Set<String>()
        for c in chains { legs.formUnion(c.filter { !shared.contains($0) }) }
        for foot in character.roles.feet { legs.formUnion(character.subtree(of: foot.body)) }
        let candidates = character.bodies.filter { !legs.contains($0.name) }
        let heaviest = candidates.max { character.bodyMass($0) < character.bodyMass($1) }
        return heaviest?.name ?? character.roles.up.body
    }
}
