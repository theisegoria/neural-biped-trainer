import Foundation

/// The body scales gait metrics are normalised by, so that one set of human reference bands applies to any biped.
public struct GaitScales: Codable, Sendable, Equatable {
    /// Leg length `L`: the hip's height above flat ground when standing, metres.
    public var legLength: Double
    /// Body mass `m`, kilograms.
    public var mass: Double
    /// Gravitational acceleration `g`, m/s².
    public var gravity: Double

    public init(legLength: Double, mass: Double, gravity: Double) {
        self.legLength = legLength
        self.mass = mass
        self.gravity = gravity
    }

    /// Body weight `m g`, newtons.
    public var weight: Double { mass * gravity }
    /// The natural speed `sqrt(g L)`, m/s.
    public var speed: Double { (gravity * legLength).squareRoot() }
    /// The natural frequency `sqrt(g / L)`, 1/s.
    public var frequency: Double { (gravity / legLength).squareRoot() }
    /// The natural time `sqrt(L / g)`, seconds.
    public var time: Double { (legLength / gravity).squareRoot() }
}

/// One foot at one control step.
public struct GaitFootSample: Sendable, Equatable {
    /// Sum of the normal forces of the foot's ground contacts, newtons.
    public var normalForce: Double
    /// World position of the foot body's origin, metres.
    public var position: SIMD3<Double>
    /// World linear velocity of the foot body's origin, m/s.
    public var velocity: SIMD3<Double>
    /// Height of the lowest of the foot's contact geoms (their centres), metres.
    public var soleHeight: Double
    /// Mean horizontal speed of the foot's geoms touching the ground, m/s; 0 when none does.
    public var contactSlipSpeed: Double

    public init(normalForce: Double, position: SIMD3<Double>, velocity: SIMD3<Double> = .zero, soleHeight: Double,
                contactSlipSpeed: Double = 0) {
        self.normalForce = normalForce
        self.position = position
        self.velocity = velocity
        self.soleHeight = soleHeight
        self.contactSlipSpeed = contactSlipSpeed
    }
}

/// Contralateral flexion angles, radians, signed so that positive swings the limb forward.
public struct GaitLimbAngles: Sendable, Equatable {
    public var leftShoulder: Double
    public var rightShoulder: Double
    public var leftHip: Double
    public var rightHip: Double

    public init(leftShoulder: Double, rightShoulder: Double, leftHip: Double, rightHip: Double) {
        self.leftShoulder = leftShoulder
        self.rightShoulder = rightShoulder
        self.leftHip = leftHip
        self.rightHip = rightHip
    }
}

/// Everything gait analysis reads at one control step of one episode.
public struct GaitFrame: Sendable, Equatable {
    /// Seconds since the episode started.
    public var time: Double
    /// Exactly two feet, in the character's foot order (left first by convention).
    public var feet: [GaitFootSample]
    /// The character's centre of mass, metres.
    public var centerOfMass: SIMD3<Double>
    /// The root's horizontal heading, a unit vector in the ground plane.
    public var heading: SIMD2<Double>
    /// World linear velocity of the head (or of the up reference body when there is no head), m/s.
    public var headVelocity: SIMD3<Double>
    /// Forward tilt of the up reference body's up axis in the heading frame, radians.
    public var trunkPitch: Double
    /// Sideways tilt of the up reference body's up axis in the heading frame, radians.
    public var trunkRoll: Double
    /// `Σ max(τ q̇, 0)` over actuators, watts.
    public var positivePower: Double
    /// The policy's actions this step.
    public var actions: [Float]
    /// Actuator forces this step.
    public var torques: [Double]
    /// Shoulder and hip flexion, when the character has arm and leg groups.
    public var limbs: GaitLimbAngles?
    public var pelvis: SIMD3<Double>?

    public init(time: Double, feet: [GaitFootSample], centerOfMass: SIMD3<Double>, heading: SIMD2<Double> = SIMD2(1, 0),
                headVelocity: SIMD3<Double> = .zero, trunkPitch: Double = 0, trunkRoll: Double = 0,
                positivePower: Double = 0, actions: [Float] = [], torques: [Double] = [], limbs: GaitLimbAngles? = nil) {
        self.time = time
        self.feet = feet
        self.centerOfMass = centerOfMass
        self.heading = heading
        self.headVelocity = headVelocity
        self.trunkPitch = trunkPitch
        self.trunkRoll = trunkRoll
        self.positivePower = positivePower
        self.actions = actions
        self.torques = torques
        self.limbs = limbs
    }
}

/// The frames of one episode at a fixed control timestep, up to its end or the step before it fell.
public struct GaitTrace: Sendable, Equatable {
    public var timestep: Double
    public var frames: [GaitFrame]

    public init(timestep: Double, frames: [GaitFrame] = []) {
        self.timestep = timestep
        self.frames = frames
    }
}
