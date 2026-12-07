import Foundation

/// Sizes the humanoid's position servos from the mass each joint moves and the load it holds.
///
/// For each hinge, at the default pose:
/// - `I` is the moment of inertia of the bodies below the joint about its axis (what the joint swings), and `G`
///   gravity's toppling stiffness about the axis for the load the joint holds up, `m g h` with `h` the load
///   centre's height above the joint for a horizontal axis (zero for a vertical one): for arms, spine and neck the
///   load is the bodies below the joint; for leg joints, which in double stance carry half of everything above
///   them, half the rest of the body; for toes, half the body's weight on the toe tip.
/// - Stiffness `kp = max(I ω², 6 G, Is ωs²)` with `ω = 2π · 2 Hz` and `ωs = 2π · 1 Hz`: a swinging segment follows
///   its target at 2 Hz; a loaded joint is six times stiffer than gravity's toppling stiffness (a leg joint three
///   times, in single stance); and a leg joint holds its stance load, of inertia `Is` about the joint (half the
///   rest of the body; zero for other joints), at 1 Hz, which matters for the hip's rotation, where gravity does
///   not load it. With a gravity margin of 3 the stand holds but a 50 N chest push sways the centre of mass
///   7.6 cm forward and 5 cm back, within a centimetre of the heel; with 6 the sway is 4 cm and decays.
/// - Damping `kd = 2 ζ sqrt(kp (I + armature))` with `ζ = 0.5` for the swinging segment, and for leg joints at
///   least `2 ζs sqrt(kp Is)` with `ζs = 0.1`, which damps whole-body sway when standing.
/// - Armature (reflected rotor inertia) tops up `I` so that, with `dt = 1/120 s`, the swinging segment's natural
///   frequency `sqrt(kp / (I + armature))` and its damping rate `kd / (I + armature)` both stay at or below `2/dt`,
///   inside the stability limits of a semi-implicit step at 120 Hz. Without the second bound the light foot under a
///   stance-damped ankle chatters against the ground at 120 and 240 Hz and walks backward until the character
///   falls.
/// - Damping is written as the hinge's passive damping rather than the actuator's `kv`: MuJoCo's Euler integrator
///   treats joint damping implicitly and actuator `kv` explicitly. The torque is the same, `kp (target - q) - kd q'`,
///   except that the force limit applies to the servo term only. That has a cost: a saturated joint cannot swing
///   faster than force limit / damping (about 5.6 rad/s at the hip). `ServoDamping.actuator` instead keeps a tenth
///   as passive damping and moves the rest into `kv`, inside the force limit, for integrators that treat `kv`
///   implicitly (`implicitfast`). The armature rule is unchanged, but it bounds each joint's own inertia, not the
///   smaller effective inertia a joint sees through the rest of the chain and the contacts, so under Euler the
///   explicit `kv` is unstable: the realistic humanoid falls at 120, 240 and 500 Hz.
/// - A passive joint spring (`stiffness`, the toes' under `JointModel.physiological`) is explicit in every MuJoCo
///   integrator, so it counts toward the stiffness bound with `kp`.
/// - The force limit is a peak torque per kilogram of body mass from `HumanoidSkeleton`'s table (approximate adult
///   isometric strength), times the body mass. There is no gain floor.
enum HumanoidActuation {
    typealias D = CharacterDescription

    static let naturalFrequency = 2 * Double.pi * 2
    static let stanceFrequency = 2 * Double.pi * 1
    static let dampingRatio = 0.5
    static let stanceDampingRatio = 0.1
    static let gravityMargin = 6.0
    static let referenceTimestep = 1.0 / 120
    static let gravity = 9.81

    /// The sized hinges and their actuators, in hinge order. A `right_` hinge copies the sizing of its `left_`
    /// partner, so the two sides agree exactly rather than to rounding.
    /// The share of the servo damping kept as passive joint damping under `ServoDamping.actuator`.
    static let passiveDampingShare = 0.1

    static func actuate(_ specs: [HumanoidJointSpec], bodies: [D.Body], mass: Double,
                        servoDamping: HumanoidOptions.ServoDamping = .passive) -> ([D.Joint], [D.Actuator]) {
        let model = RigidModel(bodies: bodies)
        var joints: [D.Joint] = []
        var actuators: [D.Actuator] = []
        var sized: [String: (joint: D.Joint, actuator: D.Actuator)] = [:]
        for spec in specs {
            var joint = spec.joint
            if joint.name.hasPrefix("right_"), let left = sized["left_" + joint.name.dropFirst("right_".count)] {
                joint.armature = left.joint.armature
                joint.damping = left.joint.damping
                var actuator = left.actuator
                actuator.name = joint.name
                actuator.joint = joint.name
                joints.append(joint)
                actuators.append(actuator)
                continue
            }
            let point = model.position[joint.body] ?? .zero
            let axis = CharacterGeometry.normalized(CharacterGeometry.rotate(joint.axis, by: model.rotation[joint.body]
                ?? D.identityRotation))
            let below = model.subtree(of: joint.body)
            let inertia = model.inertia(of: below, about: axis, through: point)
            let rest = Set(model.names).subtracting(below)
            let gravityStiffness: Double
            switch spec.load {
            case .distal:
                let load = model.massAndCenter(of: below)
                gravityStiffness = load.mass * gravity * lever(load.center - point, axis)
            case .stance:
                let load = model.massAndCenter(of: rest)
                gravityStiffness = load.mass / 2 * gravity * lever(load.center - point, axis)
            case .toe:
                let tip = 2 * distance(model.massAndCenter(of: below).center, point)
                gravityStiffness = model.massAndCenter(of: Set(model.names)).mass / 2 * gravity * tip
            }
            let stanceInertia = spec.load == .stance ? model.inertia(of: rest, about: axis, through: point) / 2 : 0
            let kp = max(inertia * naturalFrequency * naturalFrequency, gravityMargin * gravityStiffness,
                         stanceInertia * stanceFrequency * stanceFrequency)
            let dt = referenceTimestep
            var armature = max(0, (kp + joint.stiffness) * dt * dt / 4 - inertia)
            var damping = 2 * dampingRatio * (kp * (inertia + armature)).squareRoot()
            damping = max(damping, 2 * stanceDampingRatio * (kp * stanceInertia).squareRoot())
            armature = max(armature, damping * dt / 2 - inertia)
            joint.armature = armature
            var kd = 0.0
            switch servoDamping {
            case .passive:
                joint.damping = damping
            case .actuator:
                joint.damping = passiveDampingShare * damping
                kd = damping - joint.damping
            }
            let actuator = D.Actuator(name: joint.name, joint: joint.name, kp: kp, kd: kd,
                                      forceLimit: spec.peakTorquePerKilogram * mass)
            sized[joint.name] = (joint, actuator)
            joints.append(joint)
            actuators.append(actuator)
        }
        return (joints, actuators)
    }

    private static func distance(_ a: SIMD3<Double>, _ b: SIMD3<Double>) -> Double {
        ((a - b) * (a - b)).sum().squareRoot()
    }

    /// The lever of gravity's stiffness about the unit `axis` for a mass at offset `r` from the joint: the rate of
    /// change of the gravity torque per radian is `m g (r_z - a_z (a · r))`. It is the centre's height above the
    /// joint for a horizontal axis and zero for a vertical one. Its magnitude is used, so a hanging load (which
    /// gravity stabilises) is sized as if raised.
    private static func lever(_ r: SIMD3<Double>, _ axis: SIMD3<Double>) -> Double {
        abs(r.z - axis.z * (axis * r).sum())
    }

    /// World frames and mass properties of every body at the default pose.
    private struct RigidModel {
        let names: [String]
        let position: [String: SIMD3<Double>]
        let rotation: [String: SIMD4<Double>]
        let inertials: [String: D.Inertial]
        let children: [String: [String]]

        init(bodies: [D.Body]) {
            names = bodies.map(\.name)
            rotation = CharacterGeometry.worldRotations(bodies: bodies)
            var position: [String: SIMD3<Double>] = [:]
            var children: [String: [String]] = [:]
            for body in bodies {
                // Bodies are listed parent first, so the parent's world position is already known.
                if let parent = body.parent {
                    children[parent, default: []].append(body.name)
                    let parentRotation = rotation[parent] ?? D.identityRotation
                    position[body.name] = (position[parent] ?? .zero)
                        + CharacterGeometry.rotate(body.position, by: parentRotation)
                } else {
                    position[body.name] = body.position
                }
            }
            self.position = position
            self.children = children
            inertials = Dictionary(bodies.compactMap { body in body.inertial.map { (body.name, $0) } },
                                   uniquingKeysWith: { first, _ in first })
        }

        func subtree(of name: String) -> Set<String> {
            var result: Set<String> = [name]
            var frontier = [name]
            while let next = frontier.popLast() {
                for child in children[next] ?? [] where result.insert(child).inserted { frontier.append(child) }
            }
            return result
        }

        private func worldCenter(_ name: String) -> SIMD3<Double> {
            let com = inertials[name]?.centerOfMass ?? .zero
            return (position[name] ?? .zero) + CharacterGeometry.rotate(com, by: rotation[name] ?? D.identityRotation)
        }

        func massAndCenter(of set: Set<String>) -> (mass: Double, center: SIMD3<Double>) {
            var mass = 0.0, moment = SIMD3<Double>.zero
            for name in names where set.contains(name) {
                let m = inertials[name]?.mass ?? 0
                mass += m
                moment += m * worldCenter(name)
            }
            return (mass, mass > 0 ? moment / mass : .zero)
        }

        /// Moment of inertia of `set` about the line through `point` along the unit `axis`.
        func inertia(of set: Set<String>, about axis: SIMD3<Double>, through point: SIMD3<Double>) -> Double {
            var total = 0.0
            for name in names where set.contains(name) {
                guard let inertial = inertials[name] else { continue }
                let q = rotation[name] ?? D.identityRotation
                let local = CharacterGeometry.rotate(axis, by: SIMD4(q[0], -q[1], -q[2], -q[3]))
                let r = worldCenter(name) - point
                let along = (r * axis).sum()
                total += (local * local * inertial.diagonalInertia).sum() + inertial.mass * ((r * r).sum() - along * along)
            }
            return total
        }
    }
}
