import Foundation

/// What a hinge is loaded by, which decides how its gains are sized (see `HumanoidActuation`).
enum HumanoidJointLoad {
    /// The joint moves the bodies below it (arms, spine, neck, toes, fingers).
    case distal
    /// A leg joint: in double stance it carries half of everything above it.
    case stance
    /// A toe joint: at push-off it holds half the body's weight on the toe tip.
    case toe
}

/// A hinge of the humanoid before actuation is sized.
struct HumanoidJointSpec {
    var joint: CharacterDescription.Joint
    /// The curriculum group the joint belongs to.
    var group: String
    /// Peak torque per kilogram of body mass, in N·m/kg.
    var peakTorquePerKilogram: Double
    var load: HumanoidJointLoad
}

/// The humanoid's bodies, hinges, geoms and mirror pairs, built from `HumanoidOptions` and the anthropometric table.
/// Every body frame is aligned with the world at the default pose; the right side is generated from the left by
/// reflecting positions across the sagittal (x–z) plane and mapping each hinge axis `(x, y, z)` to `(-x, y, -z)`,
/// the reflection of a rotation axis, so a positive angle produces the mirrored motion. Body and joint names on
/// the two sides differ only in their `left_` / `right_` prefix.
struct HumanoidSkeleton {
    typealias D = CharacterDescription

    // Settable within the module so the foot builder in `HumanoidFoot.swift` can add to them.
    var bodies: [D.Body] = []
    var hinges: [HumanoidJointSpec] = []
    var geoms: [D.Geom] = []
    var sites: [D.Site] = []
    /// Contact geoms of each foot, left first.
    var footContacts: [[String]] = [[], []]
    /// Height of the pelvis origin (the mid-point of the hip joint centres) above the soles at the default pose.
    let standingRootHeight: Double

    let options: HumanoidOptions
    let size: Dimensions

    init(_ options: HumanoidOptions) {
        self.options = options
        size = Dimensions(options)
        standingRootHeight = size.ankleHeight + size.shank + size.thigh
        buildTrunk()
        for side in Side.allCases {
            buildLeg(side)
            buildArm(side)
        }
    }

    // MARK: Sides

    enum Side: CaseIterable {
        case left, right

        var prefix: String { self == .left ? "left_" : "right_" }
        /// +1 on the left (+y), -1 on the right.
        var sign: Double { self == .left ? 1 : -1 }

        /// A left-side position mirrored onto this side.
        func position(_ p: SIMD3<Double>) -> SIMD3<Double> { SIMD3(p.x, sign * p.y, p.z) }

        /// A left-side hinge axis mirrored onto this side: the reflection of a rotation axis across the x–z plane.
        func axis(_ a: SIMD3<Double>) -> SIMD3<Double> { self == .left ? a : SIMD3(-a.x, a.y, -a.z) }
    }

    // MARK: Dimensions

    /// Segment lengths, masses and radii for one set of options.
    struct Dimensions {
        typealias A = HumanoidAnthropometry

        let height: Double
        let mass: Double
        let ankleHeight, shank, thigh, lowerTrunk, middleTrunk, upperTrunk, head: Double
        let upperArm, forearm, hand, footLength, hipHalfWidth, shoulderHalfWidth, shoulderDrop: Double
        let headMass, upperTrunkMass, middleTrunkMass, lowerTrunkMass: Double
        let upperArmMass, forearmMass, handMass, thighMass, shankMass, footMass: Double
        /// Radius multipliers per region: girth for the body's mass and height, times sqrt(mass scale / length scale).
        let legGirth, armGirth, trunkGirth, headGirth: Double

        init(_ options: HumanoidOptions) {
            let b = options.build, h = options.height
            height = h
            mass = options.mass
            let vertical = h / A.verticalStack
            ankleHeight = A.ankleHeight * vertical * b.legLength
            shank = A.shankLength * vertical * b.legLength
            thigh = A.thighLength * vertical * b.legLength
            lowerTrunk = A.lowerTrunkLength * vertical * b.trunkLength
            middleTrunk = A.middleTrunkLength * vertical * b.trunkLength
            upperTrunk = A.upperTrunkLength * vertical * b.trunkLength
            head = A.headLength * vertical
            upperArm = A.upperArmLength * h * b.armLength
            forearm = A.forearmLength * h * b.armLength
            hand = A.handLength * h * b.armLength
            footLength = A.footLength * h
            hipHalfWidth = A.hipHalfWidth * h
            shoulderHalfWidth = A.shoulderHalfWidth * h
            shoulderDrop = A.shoulderDrop * h * b.trunkLength

            let trunk = A.upperTrunkMass + A.middleTrunkMass + A.lowerTrunkMass
            let arm = A.upperArmMass + A.forearmMass + A.handMass
            let leg = A.thighMass + A.shankMass + A.footMass
            let weighted = A.headMass * b.headMass + trunk * b.trunkMass + 2 * arm * b.armMass + 2 * leg * b.legMass
            let normal = 1 / weighted
            let m = options.mass
            headMass = A.headMass * b.headMass * normal * m
            upperTrunkMass = A.upperTrunkMass * b.trunkMass * normal * m
            middleTrunkMass = A.middleTrunkMass * b.trunkMass * normal * m
            lowerTrunkMass = A.lowerTrunkMass * b.trunkMass * normal * m
            upperArmMass = A.upperArmMass * b.armMass * normal * m
            forearmMass = A.forearmMass * b.armMass * normal * m
            handMass = A.handMass * b.armMass * normal * m
            thighMass = A.thighMass * b.legMass * normal * m
            shankMass = A.shankMass * b.legMass * normal * m
            footMass = A.footMass * b.legMass * normal * m

            let girth = ((options.mass / 75) / (h / 1.75)).squareRoot()
            legGirth = girth * (b.legMass * normal / b.legLength).squareRoot()
            armGirth = girth * (b.armMass * normal / b.armLength).squareRoot()
            trunkGirth = girth * (b.trunkMass * normal / b.trunkLength).squareRoot()
            headGirth = girth * (b.headMass * normal).squareRoot()
        }
    }

    // MARK: Ranges of motion and strength
    //
    // Ranges of motion are approximate adult active ranges after the AAOS normative values (as tabulated in Norkin
    // & White, "Measurement of Joint Motion"), trimmed where a joint stands in for several (the single spine) and
    // with 3° of hyperextension at the knee and elbow so the straight default pose is not on a limit. Peak torques
    // (N·m per kg of body mass, symmetric) are approximate adult isometric strengths, rounded; they bound the servos,
    // they are not a strength model.

    /// A range in degrees, stored in radians at full precision.
    static func degrees(_ lower: Double, _ upper: Double) -> D.Limits {
        D.Limits(lower * .pi / 180, upper * .pi / 180)
    }

    // MARK: Builders

    static let x = SIMD3<Double>(1, 0, 0), y = SIMD3<Double>(0, 1, 0), z = SIMD3<Double>(0, 0, 1)

    mutating func body(_ name: String, parent: String?, at position: SIMD3<Double>,
                               _ elements: [HumanoidMassElement]) {
        bodies.append(D.Body(name: name, parent: parent, position: position,
                             inertial: HumanoidMassElement.inertial(of: elements)))
    }

    mutating func hinge(_ name: String, body: String, axis: SIMD3<Double>, range: D.Limits, group: String,
                        torque: Double, load: HumanoidJointLoad = .distal, stiffness: Double = 0) {
        hinges.append(HumanoidJointSpec(joint: D.Joint(name: name, body: body, axis: axis, range: range,
                                                       stiffness: stiffness),
                                        group: group, peakTorquePerKilogram: torque, load: load))
    }

    /// A geom that collides with the world (contype 2, conaffinity 1 against the world's 1 and 2). Without
    /// self-collision the body's own parts never collide with each other; with it, bit 4 in both masks makes every
    /// pair of body geoms collide, less MuJoCo's parent–child filter and `HumanoidSelfCollision`'s exclusions.
    /// Its mass is ignored: every body has an explicit inertial.
    mutating func geom(_ name: String, body: String, _ shape: D.Shape, friction: SIMD3<Double>? = nil,
                       condim: Int? = nil) {
        let selfBit = options.selfCollision ? 4 : 0
        geoms.append(D.Geom(name: name, body: body, shape: shape, massSource: .density(kilogramsPerCubicMetre: 1000),
                            friction: friction, collisionType: 2 | selfBit, collisionAffinity: 1 | selfBit,
                            condim: condim))
    }

    // MARK: Trunk and head

    private mutating func buildTrunk() {
        let s = size, g = s.trunkGirth
        // Pelvis: the lower trunk, from the hip joint centres up to the omphalion. It carries the free joint.
        let pelvisRadius = 0.09 * g, pelvisHalf = 0.075 * s.height / 1.75
        let pelvisCentre = SIMD3(0, 0, 0.35 * s.lowerTrunk)
        body("pelvis", parent: nil, at: SIMD3(0, 0, standingRootHeight), [
            HumanoidMassElement.capsule(mass: s.lowerTrunkMass, radius: pelvisRadius, length: 2 * pelvisHalf, axis: 1,
                                        center: pelvisCentre)
                .centered(at: SIMD3(0, 0, (1 - HumanoidAnthropometry.lowerTrunkCOM) * s.lowerTrunk)),
        ])
        geom("pelvis", body: "pelvis", .capsule(radius: pelvisRadius, from: pelvisCentre - SIMD3(0, pelvisHalf, 0),
                                                to: pelvisCentre + SIMD3(0, pelvisHalf, 0)))

        let abdomenRadius = 0.085 * g, abdomenHalf = 0.06 * s.height / 1.75
        let thoraxRadius = 0.10 * g, thoraxHalf = 0.07 * s.height / 1.75
        let abdomenCentre = SIMD3(0, 0, 0.5 * s.middleTrunk)
        let abdomen = HumanoidMassElement.capsule(mass: s.middleTrunkMass, radius: abdomenRadius,
                                                  length: 2 * abdomenHalf, axis: 1, center: abdomenCentre)
            .centered(at: SIMD3(0, 0, (1 - HumanoidAnthropometry.middleTrunkCOM) * s.middleTrunk))
        func thorax(base: Double) -> (HumanoidMassElement, SIMD3<Double>) {
            let centre = SIMD3(0, 0, base + 0.5 * s.upperTrunk)
            let element = HumanoidMassElement.capsule(mass: s.upperTrunkMass, radius: thoraxRadius,
                                                      length: 2 * thoraxHalf, axis: 1, center: centre)
                .centered(at: SIMD3(0, 0, base + (1 - HumanoidAnthropometry.upperTrunkCOM) * s.upperTrunk))
            return (element, centre)
        }
        let lateral = SIMD3<Double>(0, 1, 0)
        let chest = chestBody, neckHeight: Double
        switch options.spine {
        case .single:
            let (upper, thoraxCentre) = thorax(base: s.middleTrunk)
            body("torso", parent: "pelvis", at: SIMD3(0, 0, s.lowerTrunk), [abdomen, upper])
            spineJoints("spine", body: "torso", flexion: (-30, 75), bend: 35, rotation: 45, torque: (3.0, 2.5, 1.2))
            geom("abdomen", body: "torso", .capsule(radius: abdomenRadius, from: abdomenCentre - abdomenHalf * lateral,
                                                    to: abdomenCentre + abdomenHalf * lateral))
            geom("thorax", body: "torso", .capsule(radius: thoraxRadius, from: thoraxCentre - thoraxHalf * lateral,
                                                   to: thoraxCentre + thoraxHalf * lateral))
            neckHeight = s.middleTrunk + s.upperTrunk
        case .lumbarThoracic:
            body("abdomen", parent: "pelvis", at: SIMD3(0, 0, s.lowerTrunk), [abdomen])
            spineJoints("lumbar", body: "abdomen", flexion: (-25, 50), bend: 25, rotation: 15, torque: (3.0, 2.5, 1.2))
            geom("abdomen", body: "abdomen", .capsule(radius: abdomenRadius, from: abdomenCentre - abdomenHalf * lateral,
                                                      to: abdomenCentre + abdomenHalf * lateral))
            let (upper, thoraxCentre) = thorax(base: 0)
            body("thorax", parent: "abdomen", at: SIMD3(0, 0, s.middleTrunk), [upper])
            spineJoints("thoracic", body: "thorax", flexion: (-20, 30), bend: 20, rotation: 35, torque: (2.4, 2.0, 1.0))
            geom("thorax", body: "thorax", .capsule(radius: thoraxRadius, from: thoraxCentre - thoraxHalf * lateral,
                                                    to: thoraxCentre + thoraxHalf * lateral))
            neckHeight = s.upperTrunk
        }

        // Head and neck, from cervicale to the vertex; de Leva's head segment includes the neck.
        let skullRadius = 0.095 * s.headGirth
        let neckRadius = 0.045 * s.headGirth
        let skullCentre = SIMD3(0, 0, s.head - skullRadius * 1.1)
        body("head", parent: chest, at: SIMD3(0, 0, neckHeight), [
            HumanoidMassElement.sphere(mass: s.headMass, radius: skullRadius, center: skullCentre)
                .centered(at: SIMD3(0, 0, (1 - HumanoidAnthropometry.headCOM) * s.head)),
        ])
        spineJoints("neck", body: "head", flexion: (-60, 45), bend: 45, rotation: 80, torque: (0.6, 0.6, 0.4),
                    group: "head")
        geom("neck", body: "head", .capsule(radius: neckRadius, from: .zero, to: SIMD3(0, 0, 0.3 * s.head)))
        geom("skull", body: "head", .sphere(radius: skullRadius, center: skullCentre))
    }

    /// The body the head and arms hang from.
    private var chestBody: String { options.spine == .single ? "torso" : "thorax" }

    /// Height of the shoulder joint centres in the chest body's frame.
    private var shoulderZ: Double {
        (options.spine == .single ? size.middleTrunk + size.upperTrunk : size.upperTrunk) - size.shoulderDrop
    }

    /// Flexion (bend forward, axis +y), lateral bend (to the left, axis -x) and rotation (turn to the left, axis +z)
    /// on a centre body. Ranges in degrees: flexion as (extension, flexion), bend and rotation symmetric.
    private mutating func spineJoints(_ prefix: String, body: String, flexion: (Double, Double), bend: Double,
                                      rotation: Double, torque: (Double, Double, Double), group: String = "spine") {
        hinge("\(prefix)_flexion", body: body, axis: Self.y, range: Self.degrees(flexion.0, flexion.1), group: group,
              torque: torque.0)
        hinge("\(prefix)_lateral_bend", body: body, axis: -Self.x, range: Self.degrees(-bend, bend), group: group,
              torque: torque.1)
        hinge("\(prefix)_rotation", body: body, axis: Self.z, range: Self.degrees(-rotation, rotation), group: group,
              torque: torque.2)
    }

    // MARK: Legs

    private mutating func buildLeg(_ side: Side) {
        let s = size, p = side.prefix, g = s.legGirth, scale = s.height / 1.75
        let thigh = p + "thigh", shank = p + "shank", foot = p + "foot"

        let thighRadius = 0.075 * g
        body(thigh, parent: "pelvis", at: side.position(SIMD3(0, s.hipHalfWidth, 0)), [
            HumanoidMassElement.capsule(mass: s.thighMass, radius: thighRadius, length: s.thigh, axis: 2,
                                        center: SIMD3(0, 0, -s.thigh / 2))
                .centered(at: SIMD3(0, 0, -HumanoidAnthropometry.thighCOM * s.thigh)),
        ])
        hinge(p + "hip_flexion", body: thigh, axis: side.axis(-Self.y), range: Self.degrees(-30, 120), group: "legs",
              torque: 2.5, load: .stance)
        hinge(p + "hip_abduction", body: thigh, axis: side.axis(Self.x), range: Self.degrees(-30, 45), group: "legs",
              torque: 2.0, load: .stance)
        hinge(p + "hip_internal_rotation", body: thigh, axis: side.axis(-Self.z), range: Self.degrees(-45, 40),
              group: "legs", torque: 1.0, load: .stance)
        geom(thigh, body: thigh, .capsule(radius: thighRadius, from: .zero, to: SIMD3(0, 0, -s.thigh)))

        let shankRadius = 0.05 * g
        body(shank, parent: thigh, at: SIMD3(0, 0, -s.thigh), [
            HumanoidMassElement.capsule(mass: s.shankMass, radius: shankRadius, length: s.shank, axis: 2,
                                        center: SIMD3(0, 0, -s.shank / 2))
                .centered(at: SIMD3(0, 0, -HumanoidAnthropometry.shankCOM * s.shank)),
        ])
        // Physiological knees stop at straight: no hyperextension.
        let kneeExtension = options.joints == .physiological ? 0.0 : -3.0
        hinge(p + "knee_flexion", body: shank, axis: side.axis(Self.y), range: Self.degrees(kneeExtension, 145),
              group: "legs", torque: 2.8, load: .stance)
        // The shank capsule stops 2 cm above the sole so it never touches flat ground in the default pose.
        let shankEnd = s.shank - max(0, shankRadius - (s.ankleHeight - 0.02 * scale))
        geom(shank, body: shank, .capsule(radius: shankRadius, from: .zero, to: SIMD3(0, 0, -shankEnd)))

        // Foot: heel behind the ankle, metatarsal heads and toes in front, soles flat at z = 0.
        let heelX = -HumanoidAnthropometry.heelBehindAnkle * s.footLength
        let metatarsalX = heelX + HumanoidAnthropometry.metatarsalFromHeel * s.footLength
        let tipX = heelX + s.footLength
        let sole = -s.ankleHeight
        let pad = 0.02 * scale
        let halfBreadth = HumanoidAnthropometry.footBreadth * s.height / 2
        let splitX = heelX + 0.35 * s.footLength
        let frontX = options.toes ? metatarsalX : tipX
        let footCOM = SIMD3(heelX + HumanoidAnthropometry.footCOM * s.footLength, 0, sole + s.ankleHeight / 2)
        let toeMass = options.toes ? HumanoidAnthropometry.toeMassShare * s.footMass : 0
        let toeHalf = SIMD3((tipX - metatarsalX) / 2, halfBreadth * 0.9, pad)
        let toeCentreInFoot = SIMD3(metatarsalX + toeHalf.x, 0, sole + pad)
        let footBlock = SIMD3((frontX - heelX) / 2, halfBreadth, s.ankleHeight / 2)
        let footCentre = (s.footMass * footCOM - toeMass * toeCentreInFoot) / (s.footMass - toeMass)
        body(foot, parent: shank, at: SIMD3(0, 0, -s.shank), [
            HumanoidMassElement.box(mass: s.footMass - toeMass, halfExtents: footBlock, center: footCentre),
        ])
        hinge(p + "ankle_dorsiflexion", body: foot, axis: side.axis(-Self.y), range: Self.degrees(-50, 20),
              group: "legs", torque: 2.5, load: .stance)
        hinge(p + "ankle_inversion", body: foot, axis: side.axis(-Self.x), range: Self.degrees(-15, 35),
              group: "legs", torque: 0.8, load: .stance)
        sites.append(D.Site(name: p + "sole", body: foot, position: SIMD3(footCOM.x, 0, sole), radius: 0.01 * scale))
        if options.foot == .rounded {
            buildRoundedFootContacts(side, toeMass: toeMass, toeHalf: toeHalf, pad: pad)
            return
        }
        let heelHalf = SIMD3((splitX - heelX) / 2, halfBreadth * 0.7, pad)
        let foreHalf = SIMD3((frontX - splitX) / 2, halfBreadth, pad)
        let contact = HumanoidContact.foot(options.contactModel)
        geom(p + "heel", body: foot, .box(halfExtents: heelHalf, center: SIMD3(heelX + heelHalf.x, 0, sole + pad),
                                          orientation: D.identityRotation),
             friction: contact.friction, condim: contact.condim)
        geom(p + "forefoot", body: foot, .box(halfExtents: foreHalf, center: SIMD3(splitX + foreHalf.x, 0, sole + pad),
                                              orientation: D.identityRotation),
             friction: contact.friction, condim: contact.condim)
        var contacts = [p + "heel", p + "forefoot"]

        if options.toes {
            let toes = p + "toes"
            body(toes, parent: foot, at: SIMD3(metatarsalX, 0, sole + pad), [
                HumanoidMassElement.box(mass: toeMass, halfExtents: toeHalf, center: SIMD3(toeHalf.x, 0, 0)),
            ])
            let stiffness = options.joints == .physiological
                ? HumanoidAnthropometry.toeStiffnessPerKilogram * s.mass : 0
            hinge(p + "toe_flexion", body: toes, axis: side.axis(Self.y), range: Self.degrees(-70, 40), group: "toes",
                  torque: 0.4, load: .toe, stiffness: stiffness)
            geom(toes, body: toes, .box(halfExtents: toeHalf, center: SIMD3(toeHalf.x, 0, 0),
                                        orientation: D.identityRotation),
                 friction: contact.friction, condim: contact.condim)
            contacts.append(toes)
        }
        footContacts[side == .left ? 0 : 1] = contacts
    }

    // MARK: Arms and hands

    private mutating func buildArm(_ side: Side) {
        let s = size, p = side.prefix, g = s.armGirth
        let upper = p + "upper_arm", forearm = p + "forearm", hand = p + "hand"

        let upperRadius = 0.042 * g
        body(upper, parent: chestBody, at: side.position(SIMD3(0, s.shoulderHalfWidth, shoulderZ)), [
            HumanoidMassElement.capsule(mass: s.upperArmMass, radius: upperRadius, length: s.upperArm, axis: 2,
                                        center: SIMD3(0, 0, -s.upperArm / 2))
                .centered(at: SIMD3(0, 0, -HumanoidAnthropometry.upperArmCOM * s.upperArm)),
        ])
        hinge(p + "shoulder_flexion", body: upper, axis: side.axis(-Self.y), range: Self.degrees(-50, 170),
              group: "arms", torque: 1.0)
        hinge(p + "shoulder_abduction", body: upper, axis: side.axis(Self.x), range: Self.degrees(-30, 170),
              group: "arms", torque: 1.0)
        hinge(p + "shoulder_internal_rotation", body: upper, axis: side.axis(-Self.z), range: Self.degrees(-90, 70),
              group: "arms", torque: 0.6)
        geom(upper, body: upper, .capsule(radius: upperRadius, from: .zero, to: SIMD3(0, 0, -s.upperArm)))

        let forearmRadius = 0.035 * g
        body(forearm, parent: upper, at: SIMD3(0, 0, -s.upperArm), [
            HumanoidMassElement.capsule(mass: s.forearmMass, radius: forearmRadius, length: s.forearm, axis: 2,
                                        center: SIMD3(0, 0, -s.forearm / 2))
                .centered(at: SIMD3(0, 0, -HumanoidAnthropometry.forearmCOM * s.forearm)),
        ])
        hinge(p + "elbow_flexion", body: forearm, axis: side.axis(-Self.y), range: Self.degrees(-3, 145),
              group: "arms", torque: 0.9)
        hinge(p + "forearm_pronation", body: forearm, axis: side.axis(-Self.z), range: Self.degrees(-85, 80),
              group: "arms", torque: 0.12)
        geom(forearm, body: forearm, .capsule(radius: forearmRadius, from: .zero, to: SIMD3(0, 0, -s.forearm)))

        // Neutral hand: hanging, palm facing the thigh (medial), thumb forward.
        let halfWidth = 0.042 * g * s.height / 1.75, halfThickness = 0.014 * g * s.height / 1.75
        let palmLength = options.hands == .fingers ? HumanoidAnthropometry.palmLength * s.hand : s.hand
        let palmMass = options.hands == .fingers ? HumanoidAnthropometry.palmMassShare * s.handMass : s.handMass
        let palmHalf = SIMD3(halfWidth, halfThickness, palmLength / 2)
        let palmCentre = SIMD3(0, 0, -palmLength / 2)
        let palmCOM = options.hands == .fingers ? palmCentre : SIMD3(0, 0, -HumanoidAnthropometry.handCOM * s.hand)
        body(hand, parent: forearm, at: SIMD3(0, 0, -s.forearm), [
            HumanoidMassElement.box(mass: palmMass, halfExtents: palmHalf, center: palmCentre).centered(at: palmCOM),
        ])
        hinge(p + "wrist_flexion", body: hand, axis: side.axis(-Self.x), range: Self.degrees(-70, 80),
              group: "arms", torque: 0.2)
        hinge(p + "wrist_radial_deviation", body: hand, axis: side.axis(-Self.y), range: Self.degrees(-30, 20),
              group: "arms", torque: 0.2)
        geom(hand, body: hand, .box(halfExtents: palmHalf, center: palmCentre, orientation: D.identityRotation))

        if options.hands == .fingers {
            buildFingers(side, hand: hand, palmLength: palmLength, halfWidth: halfWidth, halfThickness: halfThickness)
        }
    }

    /// Index to little finger at the knuckles (MCP flexion and abduction, PIP and DIP flexion) and a thumb at the
    /// base of the palm (CMC flexion and abduction, MCP and IP flexion).
    private mutating func buildFingers(_ side: Side, hand: String, palmLength: Double, halfWidth: Double,
                                       halfThickness: Double) {
        let s = size, p = side.prefix
        let fingerLength = s.hand - palmLength
        let digitMass = (1 - HumanoidAnthropometry.palmMassShare) * s.handMass
        // (name, knuckle x as a fraction of the half width, length as a fraction of the middle finger's,
        //  share of the digits' mass, abduction axis: radial (+x) for index and middle, ulnar for ring and little)
        let fingers: [(String, Double, Double, Double, SIMD3<Double>)] = [
            ("index", 0.75, 0.92, 0.20, -Self.y), ("middle", 0.25, 1.0, 0.21, -Self.y),
            ("ring", -0.25, 0.94, 0.17, Self.y), ("little", -0.75, 0.75, 0.12, Self.y),
        ]
        let phalanges: [(String, Double)] = [("proximal", 0.46), ("middle", 0.30), ("distal", 0.24)]
        let flexionRanges: [D.Limits] = [Self.degrees(-20, 90), Self.degrees(0, 100), Self.degrees(0, 80)]
        let flexionTorques = [0.03, 0.02, 0.01]
        let jointNames = ["mcp", "pip", "dip"]
        let radius = 0.0085 * s.armGirth
        for (finger, xFraction, lengthFraction, massShare, abduction) in fingers {
            var parent = hand
            var position = SIMD3(xFraction * halfWidth, 0, -palmLength)
            for (index, (phalanx, fraction)) in phalanges.enumerated() {
                let length = fingerLength * lengthFraction * fraction
                let name = "\(finger)_\(phalanx)"
                body(p + name, parent: parent, at: side.position(position), [
                    HumanoidMassElement.capsule(mass: digitMass * massShare * fraction, radius: radius, length: length,
                                                axis: 2, center: SIMD3(0, 0, -length / 2)),
                ])
                hinge("\(p)\(finger)_\(jointNames[index])_flexion", body: p + name, axis: side.axis(-Self.x),
                      range: flexionRanges[index], group: "hands", torque: flexionTorques[index])
                if index == 0 {
                    hinge("\(p)\(finger)_mcp_abduction", body: p + name, axis: side.axis(abduction),
                          range: Self.degrees(-20, 20), group: "hands", torque: 0.01)
                }
                geom(p + name, body: p + name, .capsule(radius: radius, from: .zero, to: SIMD3(0, 0, -length)))
                parent = p + name
                position = SIMD3(0, 0, -length)
            }
        }

        // Thumb: hangs from the front of the palm, slightly toward the palm side. Flexion swings it across the palm
        // toward the little finger; abduction lifts it away from the palm, in the direction the palm faces.
        let thumbRadius = 0.0105 * s.armGirth
        let thumbSegments: [(String, Double, String, D.Limits, Double)] = [
            ("thumb_metacarpal", 0.25, "cmc", Self.degrees(-10, 50), 0.03),
            ("thumb_proximal", 0.17, "mcp", Self.degrees(0, 55), 0.02),
            ("thumb_distal", 0.13, "ip", Self.degrees(-10, 80), 0.01),
        ]
        let thumbTotal = thumbSegments.reduce(0) { $0 + $1.1 }
        var parent = hand
        var position = SIMD3(halfWidth, -halfThickness, -0.25 * palmLength)
        for (index, (name, fraction, joint, range, torque)) in thumbSegments.enumerated() {
            let length = fraction * s.hand
            body(p + name, parent: parent, at: side.position(position), [
                HumanoidMassElement.capsule(mass: digitMass * 0.30 * fraction / thumbTotal, radius: thumbRadius,
                                            length: length, axis: 2, center: SIMD3(0, 0, -length / 2)),
            ])
            hinge("\(p)thumb_\(joint)_flexion", body: p + name, axis: side.axis(Self.y), range: range, group: "hands",
                  torque: torque)
            if index == 0 {
                hinge("\(p)thumb_cmc_abduction", body: p + name, axis: side.axis(-Self.x), range: Self.degrees(0, 70),
                      group: "hands", torque: 0.03)
            }
            geom(p + name, body: p + name, .capsule(radius: thumbRadius, from: .zero, to: SIMD3(0, 0, -length)))
            parent = p + name
            position = SIMD3(0, 0, -length)
        }
    }
}
