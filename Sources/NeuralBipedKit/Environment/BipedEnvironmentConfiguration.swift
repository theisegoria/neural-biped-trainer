import Foundation

/// Everything that shapes the locomotion task. `BipedEnvironmentConfiguration()` is the documented default: a 60 Hz
/// policy on a 120 Hz model, 20 s episodes, walking commands up to 1 m/s, mild domain randomisation, pushes, noise and
/// up to one step of action delay, and no balance assist.
public struct BipedEnvironmentConfiguration: Codable, Sendable, Equatable {
    /// Nil uses the original world. A height field is fixed for the run and shared by every physics worker.
    public struct Terrain: Codable, Sendable, Equatable {
        /// Nil retains the original seeded rough field for old runs.
        public var kind: Kind?
        public var approach: Double?
        public var amplitude: Double
        public var cellSize: Double
        public var seed: UInt64

        public init(amplitude: Double, cellSize: Double = 0.25, seed: UInt64) {
            self.amplitude = amplitude
            self.cellSize = cellSize
            self.seed = seed
        }

        /// The seeded height field the physics uses. The stage draws the same field, so it is built only here.
        public func field() throws -> SimulationOptions.HeightField {
            try checkGeometry()
            if let kind { return try routeField(kind) }
            let radius = 32
            let side = radius * 2 + 1
            var generator = SeededGenerator(seed: seed)
            var samples: [Double] = []
            samples.reserveCapacity(side * side)
            for y in -radius...radius {
                for x in -radius...radius {
                    let noise = Double(generator.next() >> 40) / Double(1 << 24)
                    // Blend from the level spawn patch into the terrain over one metre.
                    let blend = min(1, max(0, hypot(Double(x), Double(y)) * cellSize - 0.5))
                    samples.append(noise * blend)
                }
            }
            var result = SimulationOptions.HeightField(rows: side, columns: side, halfSize: .init(repeating: Double(radius) * cellSize),
                                                       maxElevation: amplitude, baseDepth: 0.1)
            result.elevation = samples
            return result
        }
    }
    public var terrain: Terrain?
    public var terrainSensing: TerrainSensing?
    /// When present, distribute training workers across all six surfaces using this independent layout seed.
    public var trainingCourseSeed: UInt64?

    func world(_ base: SimulationOptions) throws -> SimulationOptions {
        guard let terrain else { return base }
        var result = base
        let surface = try TerrainSurface(terrain)
        result.heightField = surface.field
        result.terrainBoxes.append(contentsOf: surface.boxes)
        return result
    }

    /// Actuated joint names held at their default positions in this environment.
    public var lockedJoints: [String]?
    /// Physics steps per action (the policy runs at `1 / (timestep * controlDecimation)` Hz). Default 2.
    public var controlDecimation = 2
    /// Episode length in seconds; reaching it truncates the episode. Default 20.
    public var episodeSeconds = 20.0
    /// How far an action of ±1 moves a joint's PD target from the default pose, as a fraction of the distance to that
    /// joint's limit on the same side. 1 reaches the limits. Default 0.5.
    public var actionScale = 0.5
    /// Optional training-only hip and knee matching for forward commands.
    public var referenceStride: ReferenceStride?
    /// Optional training-only starts from reference poses (reference-state initialisation). Needs `referenceStride`.
    public var referenceInitialisation: ReferenceInitialisation?
    /// Weight of each reward term by `RewardTerm` name. Missing terms weigh zero. An unknown name is an error.
    public var rewardWeights: [String: Double] = RewardTerm.defaultWeights
    public var rewardShaping = RewardShaping()
    public var termination = Termination()
    public var commands = Commands()
    public var observation = Observation()
    /// Control steps between the policy choosing an action and the actuators receiving it, drawn per episode.
    /// Bounds are 0...2. Default 0...1.
    public var actionDelaySteps = 0...1
    public var pushes = Pushes()
    public var randomization = DomainRandomization()
    public var resetNoise = ResetNoise()
    /// Strength of the explicit balance aid, normally annealed from 1 to 0 by a curriculum: an upright-restoring
    /// torque and a height-holding vertical force on the root body, proportional to this value and exactly zero at 0.
    /// Evaluation runs at 0. Default 0.
    public var assistStrength = 0.0
    /// Constants of the natural-motion reward terms (`RewardTerm.costOfTransport` onwards); nil uses
    /// `MotionShaping()`. The terms themselves are switched on by their weights.
    public var motionShaping: MotionShaping?
    /// A per-environment gait clock: phase observations for each foot and the `gaitPhaseContact` reward. Nil (the
    /// default) leaves the observation as it was.
    public var gaitClock: GaitClock?
    /// Muscle-like actuation: a torque–speed limit, an action low-pass filter and an optional range-of-motion action
    /// mapping. Nil (the default) drives the PD targets exactly as before.
    public var muscleActuation: MuscleActuation?

    public init() {}

    /// Constants inside the reward terms.
    public struct RewardShaping: Codable, Sendable, Equatable {
        /// Width of the velocity-tracking kernels `exp(-error² / sigma²)`, in m/s and rad/s. Default 0.5.
        public var trackingSigma = 0.5
        /// Width of the height kernel, as a fraction of the nominal height. Default 0.1.
        public var heightSigmaFraction = 0.1
        /// Normalised joint position beyond which the joint-limit penalty starts (1 is the limit). Default 0.9.
        public var softJointLimit = 0.9
        /// Air time a foot is rewarded beyond (or penalised short of) at touchdown, in seconds. Default 0.3.
        public var airTimeTarget = 0.3
        /// Planar command speed below which the air-time term is off, in m/s. Default 0.1.
        public var airTimeMinimumCommand = 0.1
        public init() {}
    }

    /// When an episode ends in a fall.
    public struct Termination: Codable, Sendable, Equatable {
        /// The episode terminates when the root is lower than this fraction of the nominal height. Default 0.55.
        public var minimumHeightFraction = 0.55
        /// The episode terminates when the root's up axis has a world-vertical component below this (cos of the
        /// tilt). Default 0.4 (about 66°).
        public var minimumUprightness = 0.4
        public init() {}
    }

    /// The velocity commands the policy is asked to follow, in the heading frame (forward, left, yaw).
    public struct Commands: Codable, Sendable, Equatable {
        public var forwardVelocity = -0.3...1.0
        public var lateralVelocity = -0.3...0.3
        public var yawRate = -0.6...0.6
        /// Seconds between new commands within an episode; a new episode always draws one. Default 5.
        public var resampleSeconds = 5.0
        /// Probability that a drawn command is "stand still". Default 0.1.
        public var standingProbability = 0.1
        public init() {}
    }

    /// Observation scaling and noise. Noise is Gaussian with these standard deviations, in observation units.
    public struct Observation: Codable, Sendable, Equatable {
        /// Joint velocities are multiplied by this. Default 0.1.
        public var jointVelocityScale = 0.1
        public var gravityNoise = 0.02
        public var linearVelocityNoise = 0.05
        public var angularVelocityNoise = 0.1
        public var heightNoise = 0.01
        public var jointPositionNoise = 0.01
        public var jointVelocityNoise = 0.05
        public init() {}
    }

    /// Random shoves: a horizontal force on the root in a random direction.
    public struct Pushes: Codable, Sendable, Equatable {
        /// Seconds between pushes, drawn after each push. Default 4...8.
        public var intervalSeconds = 4.0...8.0
        /// Push force in newtons; an upper bound of 0 disables pushes. Default 0...150.
        public var forceNewtons = 0.0...150.0
        /// How long each push lasts, in seconds. Default 0.15.
        public var durationSeconds = 0.15
        public init() {}
    }

    /// Per-environment model changes drawn at every reset, as multiplicative scales. `1...1` leaves a property alone.
    public struct DomainRandomization: Codable, Sendable, Equatable {
        /// Scales every body's mass and inertia. Default 0.9...1.1.
        public var massScale = 0.9...1.1
        /// Scales the sliding friction of every geom. Default 0.7...1.3.
        public var frictionScale = 0.7...1.3
        /// Scales every position actuator's stiffness kp. Default 0.9...1.1.
        public var stiffnessScale = 0.9...1.1
        /// Scales every degree of freedom's damping. Default 0.8...1.2.
        public var dampingScale = 0.8...1.2
        public init() {}

        /// True if every range is exactly 1.
        public var isIdentity: Bool {
            [massScale, frictionScale, stiffnessScale, dampingScale].allSatisfy { $0 == 1...1 }
        }
    }

    /// Randomness in the starting state of an episode.
    public struct ResetNoise: Codable, Sendable, Equatable {
        /// Uniform offset of each joint from the default pose, in radians (metres for slides), kept within limits.
        public var jointPosition = 0.05
        /// Uniform joint velocity, in rad/s.
        public var jointVelocity = 0.1
        /// Uniform heading, ± this many radians about the vertical. Default π (any heading).
        public var yaw = Double.pi
        public init() {}
    }

    /// The same task without randomness or help: no domain randomisation, pushes, noise, action delay or assist.
    /// Reset noise is kept so episodes still differ by seed. Use it for evaluation.
    public func withoutPerturbations() -> BipedEnvironmentConfiguration {
        var copy = self
        copy.randomization.massScale = 1...1
        copy.randomization.frictionScale = 1...1
        copy.randomization.stiffnessScale = 1...1
        copy.randomization.dampingScale = 1...1
        copy.pushes.forceNewtons = 0...0
        copy.observation.gravityNoise = 0
        copy.observation.linearVelocityNoise = 0
        copy.observation.angularVelocityNoise = 0
        copy.observation.heightNoise = 0
        copy.observation.jointPositionNoise = 0
        copy.observation.jointVelocityNoise = 0
        copy.actionDelaySteps = 0...0
        copy.assistStrength = 0
        copy.referenceStride = nil
        copy.referenceInitialisation = nil
        copy.trainingCourseSeed = nil
        return copy
    }

    /// Rejects settings that cannot work, with the reason.
    public func validate() throws {
        func fail(_ message: String) -> BipedError { BipedError("Invalid environment configuration: \(message)") }
        try terrain?.checkGeometry()
        try terrainSensing?.validate()
        if trainingCourseSeed != nil && (terrainSensing == nil || terrain != nil) {
            throw fail("Mixed terrain requires sensing and a flat primary worker.")
        }
        try referenceStride?.validate()
        try referenceInitialisation?.validate(hasStride: referenceStride != nil)
        let unknown = rewardWeights.keys.filter { RewardTerm(rawValue: $0) == nil }.sorted()
        if !unknown.isEmpty {
            throw BipedError("Unknown reward term\(unknown.count == 1 ? "" : "s"): \(unknown.joined(separator: ", ")).",
                             recovery: "Valid names: \(RewardTerm.allCases.map(\.rawValue).joined(separator: ", ")).")
        }
        if let bad = rewardWeights.first(where: { !$0.value.isFinite }) { throw fail("reward weight \(bad.key) is not finite.") }
        guard controlDecimation >= 1 else { throw fail("controlDecimation must be at least 1.") }
        guard episodeSeconds > 0 else { throw fail("episodeSeconds must be positive.") }
        guard actionScale > 0, actionScale <= 1 else { throw fail("actionScale must be in (0, 1].") }
        guard actionDelaySteps.lowerBound >= 0, actionDelaySteps.upperBound <= 2 else {
            throw fail("actionDelaySteps must lie within 0...2.")
        }
        guard commands.resampleSeconds > 0 else { throw fail("commands.resampleSeconds must be positive.") }
        guard (0...1).contains(commands.standingProbability) else { throw fail("commands.standingProbability must be in 0...1.") }
        guard pushes.intervalSeconds.lowerBound > 0, pushes.durationSeconds > 0, pushes.forceNewtons.lowerBound >= 0 else {
            throw fail("push interval and duration must be positive and force non-negative.")
        }
        let scales = [randomization.massScale, randomization.frictionScale, randomization.stiffnessScale,
                      randomization.dampingScale]
        guard scales.allSatisfy({ $0.lowerBound > 0 }) else { throw fail("randomisation scales must be positive.") }
        guard assistStrength >= 0, assistStrength.isFinite else { throw fail("assistStrength must be zero or positive.") }
        guard termination.minimumHeightFraction > 0, termination.minimumHeightFraction < 1 else {
            throw fail("termination.minimumHeightFraction must be in (0, 1).")
        }
        guard rewardShaping.trackingSigma > 0, rewardShaping.heightSigmaFraction > 0,
              rewardShaping.softJointLimit >= 0, rewardShaping.softJointLimit < 1 else {
            throw fail("reward shaping widths must be positive and softJointLimit in [0, 1).")
        }
        try validateNaturalMotion()
    }
}
