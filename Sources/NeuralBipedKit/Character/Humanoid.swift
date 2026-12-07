import Foundation

// The procedural humanoid.
//
// Frame: z up, +x forward, +y to the character's left; right-handed, no reflections. Every body frame is aligned
// with the world at the default pose, so a hinge axis reads the same in the body and in the world.
//
// Sign convention: a positive angle produces the motion the hinge is named for, on both sides.
//   hip_flexion           knee moves forward (+x)            axis -y
//   hip_abduction         leg moves out to its own side       axis +x left, -x right
//   hip_internal_rotation toes turn toward the midline        axis -z left, +z right
//   knee_flexion          foot moves back and up              axis +y
//   ankle_dorsiflexion    toes move up                        axis -y
//   ankle_inversion       sole turns toward the midline       axis -x left, +x right
//   toe_flexion           toes curl down                      axis +y
//   *_flexion (spine, neck)       bend forward                axis +y
//   *_lateral_bend (spine, neck)  bend to the left            axis -x
//   *_rotation (spine, neck)      turn to the left            axis +z
//   shoulder_flexion      arm swings forward and up           axis -y
//   shoulder_abduction    arm rises out to its own side       axis +x left, -x right
//   shoulder_internal_rotation  forearm (elbow bent) turns toward the body   axis -z left, +z right
//   elbow_flexion         hand moves forward and up           axis -y
//   forearm_pronation     palm turns from the thigh to face backward      axis -z left, +z right
//   wrist_flexion         hand bends toward the palm (the midline)        axis -x left, +x right
//   wrist_radial_deviation  hand bends toward the thumb (forward)        axis -y
//   finger *_flexion      finger curls toward the palm        axis -x left, +x right
//   finger mcp_abduction  index and middle spread toward the thumb, ring and little away from it
//   thumb *_flexion       thumb swings across the palm        axis +y
//   thumb_cmc_abduction   thumb lifts away from the palm       axis -x left, +x right
// The right side is the left side mirrored across the x–z plane: positions (x, y, z) → (x, -y, z), axes
// (x, y, z) → (-x, y, -z). Under the character's mirror symmetry, paired left/right joints therefore keep their
// angle (no sign flip); the centre joints' lateral bend and rotation flip sign, and their flexion does not.

extension CharacterDescription {
    /// A procedurally generated, anatomically consistent humanoid: z up, +x forward, +y left, proportions and
    /// segment masses from de Leva (1996), left/right symmetric by construction, a free-jointed pelvis with its real
    /// mass, heel and forefoot contacts under each foot, and position servos sized from the inertia each joint moves.
    /// See `HumanoidOptions` for the variants (`.realistic` adds rolling feet, shoe contact, self-collision and
    /// physiological joints) and the top of `Humanoid.swift` for the joint sign convention.
    public static func humanoid(_ options: HumanoidOptions = .standard) throws -> CharacterDescription {
        guard options.height > 0.5, options.height < 3, options.mass > 10, options.mass < 500 else {
            throw BipedError("Humanoid options have height \(options.height) m and mass \(options.mass) kg.",
                             recovery: "Use a height between 0.5 and 3 m and a mass between 10 and 500 kg.")
        }
        let b = options.build
        let scales = [b.legLength, b.armLength, b.trunkLength, b.legMass, b.armMass, b.trunkMass, b.headMass]
        guard scales.allSatisfy({ $0 > 0.25 && $0 < 4 }) else {
            throw BipedError("Humanoid build scale factors must lie between 0.25 and 4.",
                             recovery: "Use region length and mass multipliers near 1.")
        }
        let skeleton = HumanoidSkeleton(options)
        let specs = options.joints == .physiological ? HumanoidJointRealism.apply(to: skeleton.hinges) : skeleton.hinges
        let (joints, actuators) = HumanoidActuation.actuate(specs, bodies: skeleton.bodies, mass: options.mass,
                                                            servoDamping: options.servoDamping)
        let allJoints = [Joint.free(name: "root", body: "pelvis")] + joints
        let roles = humanoidRoles(skeleton: skeleton, joints: allJoints, specs: specs)
        let exclusions = options.selfCollision
            ? HumanoidSelfCollision.restingPairs(bodies: skeleton.bodies, geoms: skeleton.geoms,
                                                 clearance: selfCollisionClearance * options.height / 1.75)
            : nil
        return try CharacterDescription(name: humanoidName(options), bodies: skeleton.bodies, joints: allJoints,
                                        geoms: skeleton.geoms, sites: skeleton.sites, actuators: actuators,
                                        contact: HumanoidContact.defaults(options.contactModel), roles: roles,
                                        contactExclusions: exclusions)
    }

    /// Body pairs closer than 3 mm at the default pose (for a 1.75 m humanoid, scaled with height) are excluded
    /// from self-collision, so standing sway does not start contacts between limbs that rest against each other.
    static let selfCollisionClearance = 0.003

    private static func humanoidName(_ options: HumanoidOptions) -> String {
        var name = "humanoid_v3"
        if options.hands == .fingers { name += "_fingers" }
        if options.build == .heavyLongArmed { name += "_heavy_long_armed" } else if options.build != .average {
            name += "_custom_build"
        }
        let realistic = HumanoidOptions.realistic
        if options.foot == realistic.foot, options.contactModel == realistic.contactModel,
           options.selfCollision == realistic.selfCollision, options.joints == realistic.joints,
           options.servoDamping == realistic.servoDamping {
            name += "_realistic"
        } else if !options.hasReferencePhysics {
            name += "_custom_physics"
        }
        return name
    }

    private static func humanoidRoles(skeleton: HumanoidSkeleton, joints: [Joint],
                                      specs: [HumanoidJointSpec]) -> Roles {
        func pairs(_ names: [String]) -> [MirrorPair] {
            let all = Set(names)
            return names.compactMap { name in
                guard name.hasPrefix("left_") else { return nil }
                let right = "right_" + name.dropFirst("left_".count)
                return all.contains(right) ? MirrorPair(left: name, right: right) : nil
            }
        }
        let lateral = SIMD3<Double>(0, 1, 0)
        let jointPairs = pairs(joints.map(\.name))
        let mirror = MirrorSymmetry(
            lateralAxis: lateral, bodyPairs: pairs(skeleton.bodies.map(\.name)), jointPairs: jointPairs,
            signFlippedJoints: MirrorSymmetry.signFlippedJoints(bodies: skeleton.bodies, joints: joints,
                                                                jointPairs: jointPairs, lateralAxis: lateral))
        var groups: [JointGroup] = []
        for name in ["legs", "toes", "spine", "head", "arms", "hands"] {
            let members = specs.filter { $0.group == name }.map(\.joint.name)
            if !members.isEmpty { groups.append(JointGroup(name: name, joints: members)) }
        }
        let feet = zip(["left_foot", "right_foot"], skeleton.footContacts).map { Foot(body: $0, contactGeoms: $1) }
        return Roles(rootBody: "pelvis", feet: feet, up: UpReference(body: "pelvis", axis: SIMD3(0, 0, 1)),
                     standingRootHeight: skeleton.standingRootHeight, mirror: mirror, groups: groups)
    }
}
