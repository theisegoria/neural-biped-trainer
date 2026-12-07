import CMuJoCo
import Foundation
import Testing
@testable import NeuralBipedKit

/// Structure, mass, symmetry and roles of the procedural humanoid and its variants.
@Suite struct CharacterHumanoidTests {
    static let variants: [HumanoidOptions] = [.standard, .minimal, .fingered, .heavyLongArmed]

    @Test(arguments: [(HumanoidOptions.standard, 37), (.minimal, 32), (.fingered, 77), (.heavyLongArmed, 37)])
    func hingeCounts(options: HumanoidOptions, hinges: Int) throws {
        let character = try CharacterDescription.humanoid(options)
        #expect(character.hingeJoints.count == hinges)
        #expect(character.actuators.count == hinges)
        #expect(character.joints.filter { $0.kind == .free }.map(\.body) == ["pelvis"])
    }

    @Test(arguments: variants)
    func segmentMassesSumToTheOption(options: HumanoidOptions) throws {
        let character = try CharacterDescription.humanoid(options)
        #expect(abs(character.totalMass - options.mass) / options.mass < 0.005)
        let sim = try CharacterSimulation(character)
        let m = sim.model.pointer.pointee
        let compiled = (0..<sim.model.bodyCount).reduce(0.0) { $0 + m.body_mass[$1] }
        #expect(abs(compiled - options.mass) / options.mass < 0.005)
        // The pelvis carries the free joint and its real share of the mass (de Leva's lower trunk).
        let pelvis = try #require(character.bodies.first { $0.name == "pelvis" })
        #expect(pelvis.parent == nil)
        #expect(character.bodyMass(pelvis) > 0.08 * options.mass)
    }

    @Test func heightAndMassScaleTheBody() throws {
        let small = try CharacterDescription.humanoid(HumanoidOptions(height: 1.5, mass: 50))
        let standard = try CharacterDescription.humanoid()
        #expect(abs(small.totalMass - 50) < 0.25)
        #expect(abs(small.roles.standingRootHeight / standard.roles.standingRootHeight - 1.5 / 1.75) < 1e-9)
        let kp = { (c: CharacterDescription, joint: String) in c.actuators.first { $0.joint == joint }?.kp ?? 0 }
        #expect(kp(small, "left_knee_flexion") < kp(standard, "left_knee_flexion"))
        let heavy = try CharacterDescription.humanoid(.heavyLongArmed)
        #expect(kp(heavy, "left_knee_flexion") > kp(standard, "left_knee_flexion"))
        let force = { (c: CharacterDescription, joint: String) in c.actuators.first { $0.joint == joint }?.forceLimit ?? 0 }
        #expect(abs(force(standard, "left_knee_flexion") - 2.8 * 75) < 1e-9)
        #expect(abs(force(heavy, "left_knee_flexion") - 2.8 * 105) < 1e-9)
    }

    @Test func heavyLongArmedBuildHasLongerHeavierArms() throws {
        let standard = try CharacterDescription.humanoid()
        let heavy = try CharacterDescription.humanoid(.heavyLongArmed)
        func arm(_ c: CharacterDescription) -> (length: Double, mass: Double) {
            let forearm = c.bodies.first { $0.name == "left_forearm" }?.position.z ?? 0
            let mass = ["left_upper_arm", "left_forearm", "left_hand"].compactMap { name in
                c.bodies.first { $0.name == name }.map(c.bodyMass)
            }.reduce(0, +)
            return (-forearm, mass)
        }
        #expect(arm(heavy).length / arm(standard).length > 1.15 * 1.80 / 1.75 - 1e-9)
        #expect(arm(heavy).mass / heavy.totalMass > arm(standard).mass / standard.totalMass * 1.1)
    }

    @Test(arguments: variants)
    func leftAndRightAreMirrorImages(options: HumanoidOptions) throws {
        let character = try CharacterDescription.humanoid(options)
        let mirror = character.roles.mirror
        #expect(mirror.lateralAxis == SIMD3(0, 1, 0))
        let leftBodies = character.bodies.filter { $0.name.hasPrefix("left_") }
        #expect(mirror.bodyPairs.count == leftBodies.count)
        let bodies = Dictionary(uniqueKeysWithValues: character.bodies.map { ($0.name, $0) })
        for pair in mirror.bodyPairs {
            let l = try #require(bodies[pair.left]), r = try #require(bodies[pair.right])
            let li = try #require(l.inertial), ri = try #require(r.inertial)
            #expect(li.mass == ri.mass, "\(pair.left) and \(pair.right) differ in mass")
            #expect(ri.centerOfMass == SIMD3(li.centerOfMass.x, -li.centerOfMass.y, li.centerOfMass.z))
            #expect(ri.diagonalInertia == li.diagonalInertia)
            #expect(r.position == SIMD3(l.position.x, -l.position.y, l.position.z))
        }
        let leftJoints = character.hingeJoints.filter { $0.name.hasPrefix("left_") }
        #expect(mirror.jointPairs.count == leftJoints.count)
        for pair in mirror.jointPairs {
            let l = try #require(character.joint(named: pair.left)), r = try #require(character.joint(named: pair.right))
            #expect(r.axis == SIMD3(-l.axis.x, l.axis.y, -l.axis.z))
            #expect(r.range == l.range && r.damping == l.damping && r.armature == l.armature)
            let la = try #require(character.actuators.first { $0.joint == pair.left })
            let ra = try #require(character.actuators.first { $0.joint == pair.right })
            #expect(la.kp == ra.kp && la.kd == ra.kd && la.forceLimit == ra.forceLimit)
        }
        let geoms = Dictionary(uniqueKeysWithValues: character.geoms.map { ($0.name, $0) })
        for geom in character.geoms where geom.name.hasPrefix("left_") {
            let mate = try #require(geoms["right_" + geom.name.dropFirst("left_".count)])
            #expect(mate.volume == geom.volume)
        }
    }

    /// Paired joints keep their angle under mirroring (each side's positive angle is the same named motion); only
    /// the centre joints' lateral bend and rotation flip sign.
    @Test(arguments: variants)
    func signFlippedJointsMatchTheGeometry(options: HumanoidOptions) throws {
        let character = try CharacterDescription.humanoid(options)
        let mirror = character.roles.mirror
        let derived = CharacterDescription.MirrorSymmetry.signFlippedJoints(
            bodies: character.bodies, joints: character.joints, jointPairs: mirror.jointPairs,
            lateralAxis: mirror.lateralAxis)
        #expect(mirror.signFlippedJoints == derived)
        let centre = character.hingeJoints.map(\.name).filter { !$0.hasPrefix("left_") && !$0.hasPrefix("right_") }
        #expect(Set(derived) == Set(centre.filter { $0.hasSuffix("_lateral_bend") || $0.hasSuffix("_rotation") }))
    }

    @Test(arguments: variants)
    func mirroringTwiceIsIdentity(options: HumanoidOptions) throws {
        let summary = try CharacterDescription.humanoid(options).summary
        let values = (0..<summary.actuatorCount).map { Float($0) * 0.37 - 3 }
        #expect(summary.mirror(summary.mirror(values)) == values)
        #expect(summary.mirrorPermutation.indices.allSatisfy { summary.mirrorPermutation[summary.mirrorPermutation[$0]] == $0 })
        #expect(summary.mirror(values) != values)
    }

    @Test(arguments: variants)
    func validatesAndRoundTripsThroughJSON(options: HumanoidOptions) throws {
        let character = try CharacterDescription.humanoid(options)
        let decoded = try JSONDecoder().decode(CharacterDescription.self, from: JSONEncoder().encode(character))
        #expect(decoded == character)
        _ = try MuJoCoModel(xml: try MJCFBuilder().build(character))
    }

    @Test func rejectsUnusableOptions() {
        #expect(throws: BipedError.self) { try CharacterDescription.humanoid(HumanoidOptions(height: 0.1)) }
        #expect(throws: BipedError.self) { try CharacterDescription.humanoid(HumanoidOptions(mass: 0)) }
        #expect(throws: BipedError.self) {
            try CharacterDescription.humanoid(HumanoidOptions(build: HumanoidOptions.Build(armLength: 0)))
        }
    }

    @Test func rolesAreComplete() throws {
        let character = try CharacterDescription.humanoid(.fingered)
        let roles = character.roles
        #expect(roles.rootBody == "pelvis")
        #expect(roles.up == CharacterDescription.UpReference(body: "pelvis", axis: SIMD3(0, 0, 1)))
        #expect(roles.feet.map(\.body) == ["left_foot", "right_foot"])
        #expect(roles.feet[0].contactGeoms == ["left_heel", "left_forefoot", "left_toes"])
        #expect(roles.groups.map(\.name) == ["legs", "toes", "spine", "head", "arms", "hands"])
        let grouped = roles.groups.flatMap(\.joints)
        #expect(grouped.count == character.hingeJoints.count && Set(grouped) == Set(character.hingeJoints.map(\.name)))
        let mitten = try CharacterDescription.humanoid(.minimal)
        #expect(mitten.roles.groups.map(\.name) == ["legs", "spine", "head", "arms"])
        #expect(mitten.roles.feet[1].contactGeoms == ["right_heel", "right_forefoot"])
    }

    /// The heel box lies behind the ankle and the forefoot box ahead of it (+x is forward), toes further ahead.
    @Test func footContactsAreAnatomical() throws {
        let character = try CharacterDescription.humanoid()
        func centre(_ name: String) throws -> SIMD3<Double> {
            let geom = try #require(character.geoms.first { $0.name == name })
            guard case let .box(_, center, _) = geom.shape else { throw BipedError("\(name) is not a box") }
            return center
        }
        #expect(try centre("left_heel").x < 0)
        #expect(try centre("left_forefoot").x > 0)
        let toes = try #require(character.bodies.first { $0.name == "left_toes" })
        #expect(toes.position.x > (try centre("left_forefoot").x))
    }

    /// Gains are sized per joint with no shared floor: a finger's servo is thousands of times softer than an
    /// ankle's, and stiffness follows the inertia or the load each joint carries.
    @Test func gainsAreSizedPerJoint() throws {
        let character = try CharacterDescription.humanoid(.fingered)
        let kp = Dictionary(uniqueKeysWithValues: character.actuators.map { ($0.joint, $0.kp) })
        let ankle = try #require(kp["left_ankle_dorsiflexion"]), finger = try #require(kp["left_index_dip_flexion"])
        #expect(ankle > 1000)
        #expect(finger < 0.1)
        #expect(try #require(kp["left_hip_flexion"]) > (try #require(kp["left_shoulder_flexion"])))
        #expect(character.actuators.allSatisfy { $0.kd == 0 && ($0.forceLimit ?? 0) > 0 })
        #expect(character.hingeJoints.allSatisfy { $0.damping > 0 })
    }

    /// With MuJoCo's own joint-space inertia at the default pose (`dof_M0`, armature included), every swinging
    /// segment's natural frequency and damping rate stay at or below 2/dt for dt = 1/120 s, as the gain rule says.
    @Test(arguments: variants)
    func servosAreStableAt120Hz(options: HumanoidOptions) throws {
        let character = try CharacterDescription.humanoid(options)
        let sim = try CharacterSimulation(character)
        let m = sim.model.pointer.pointee
        let dt = 1.0 / 120
        for actuator in character.actuators {
            let joint = try #require(character.joint(named: actuator.joint))
            let dof = Int(m.jnt_dofadr[try sim.model.requireID(of: .joint, named: joint.name)])
            let inertia = m.dof_M0[dof]
            #expect((actuator.kp / inertia).squareRoot() * dt <= 2 * 1.0001, "\(joint.name) is too stiff for 120 Hz")
            #expect(joint.damping / inertia * dt <= 2 * 1.0001, "\(joint.name) is too damped for 120 Hz")
        }
    }
}
