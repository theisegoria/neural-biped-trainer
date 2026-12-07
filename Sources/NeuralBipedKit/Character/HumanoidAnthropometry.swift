import Foundation

/// Segment masses, lengths and centre-of-mass locations for the procedural humanoid.
///
/// Source: P. de Leva, "Adjustments to Zatsiorsky–Seluyanov's segment inertia parameters", Journal of Biomechanics
/// 29(9):1223–1230, 1996, Table 4 (adult male; reference stature 1741 mm). Masses are fractions of body mass and sum
/// to exactly 1; lengths are fractions of the reference stature; centres of mass are fractions of the segment length
/// measured from the proximal end named in each comment. Ankle height (0.039 of stature), joint spacings, foot and
/// hand landmarks and segment radii come from Winter, "Biomechanics and Motor Control of Human Movement" (4th ed.,
/// 2009, Fig. 4.1) and are approximate.
enum HumanoidAnthropometry {
    // MARK: Mass fractions (de Leva 1996, male)

    /// Head and neck.
    static let headMass = 0.0694
    /// Upper trunk (cervicale to xiphoid).
    static let upperTrunkMass = 0.1596
    /// Middle trunk (xiphoid to omphalion).
    static let middleTrunkMass = 0.1633
    /// Lower trunk (omphalion to mid-hip), the pelvis.
    static let lowerTrunkMass = 0.1117
    static let upperArmMass = 0.0271
    static let forearmMass = 0.0162
    static let handMass = 0.0061
    static let thighMass = 0.1416
    static let shankMass = 0.0433
    static let footMass = 0.0137

    // MARK: Lengths, as fractions of the 1741 mm reference stature

    /// Vertex to cervicale (C7).
    static let headLength = 242.9 / 1741
    /// Cervicale to xiphoid.
    static let upperTrunkLength = 242.1 / 1741
    /// Xiphoid to omphalion.
    static let middleTrunkLength = 215.5 / 1741
    /// Omphalion to the mid-point of the hip joint centres.
    static let lowerTrunkLength = 145.7 / 1741
    /// Shoulder to elbow joint centre.
    static let upperArmLength = 281.7 / 1741
    /// Elbow to wrist joint centre.
    static let forearmLength = 268.9 / 1741
    /// Hip to knee joint centre.
    static let thighLength = 422.2 / 1741
    /// Knee joint centre to lateral malleolus.
    static let shankLength = 434.0 / 1741
    /// Heel to the tip of the longest toe.
    static let footLength = 258.1 / 1741

    // MARK: Centres of mass, as fractions of segment length from the proximal end

    /// From the vertex.
    static let headCOM = 0.5976
    /// From cervicale.
    static let upperTrunkCOM = 0.2999
    /// From xiphoid.
    static let middleTrunkCOM = 0.4502
    /// From omphalion.
    static let lowerTrunkCOM = 0.6115
    static let upperArmCOM = 0.5772
    static let forearmCOM = 0.4574
    /// From the wrist, along the wrist-to-fingertip length used here (de Leva's 79% of wrist–MET3).
    static let handCOM = 0.36
    static let thighCOM = 0.4095
    static let shankCOM = 0.4459
    /// From the heel.
    static let footCOM = 0.4415

    // MARK: Landmarks, as fractions of stature (Winter 2009; approximate)

    /// Lateral malleolus above the sole.
    static let ankleHeight = 0.039
    /// Half the distance between the hip joint centres.
    static let hipHalfWidth = 0.050
    /// Half the distance between the shoulder joint centres.
    static let shoulderHalfWidth = 0.107
    /// Shoulder joint centre below cervicale.
    static let shoulderDrop = 0.045
    /// Wrist to fingertip.
    static let handLength = 0.108
    /// Foot breadth across the metatarsal heads.
    static let footBreadth = 0.055

    /// Foot landmarks as fractions of foot length: heel behind the ankle, and the metatarsophalangeal joints from
    /// the heel. Approximate.
    static let heelBehindAnkle = 0.24
    static let metatarsalFromHeel = 0.73
    /// Share of the foot's mass carried by the toes when they are a separate body. Approximate.
    static let toeMassShare = 0.2

    // MARK: Rounded foot (approximate; entered from memory, unverified)
    //
    // Heel breadth over ball-of-foot breadth follows the US Army ANSUR II survey's male means (Gordon et al. 2014,
    // heel breadth about 69 mm, foot breadth about 101 mm), recalled rather than looked up. The oblique metatarsal
    // break (the fifth head about 2 cm behind the first, so the break line runs about 70° to the foot's long axis)
    // and the pad radii are rounded clinical-anatomy figures, also unverified. All are fractions of foot length
    // unless noted, so they scale with height.

    /// Heel breadth as a fraction of foot breadth.
    static let heelBreadthShare = 0.68
    /// Radius of the heel pad capsule.
    static let heelRadius = 0.06
    /// Radius of the ball-of-foot capsule; its axis sits at the height of the metatarsophalangeal joint centres.
    static let ballRadius = 0.08
    /// Radius of the toe-pad capsule.
    static let toePadRadius = 0.04
    /// How far the first metatarsal head lies ahead of `metatarsalFromHeel`, and the fifth behind it.
    static let metatarsalObliquity = 0.04
    /// How far the fifth toe's pad lies behind the hallux pad.
    static let toePadObliquity = 0.07
    /// Breadth across the toe pads as a fraction of foot breadth.
    static let toeBreadthShare = 0.9

    /// Passive metatarsophalangeal stiffness in N·m/rad per kilogram of body mass: about 0.5 N·m/deg for a 75 kg
    /// adult, the order of the MTP quasi-stiffness reported for walking push-off. From memory, unverified.
    static let toeStiffnessPerKilogram = 0.4

    /// The sum of the vertical segment lengths, sole to vertex, as a fraction of the reference stature. De Leva's
    /// segment lengths overlap slightly (they total 1.017 of stature), so the vertical stack is normalised by this.
    static let verticalStack = ankleHeight + shankLength + thighLength + lowerTrunkLength + middleTrunkLength
        + upperTrunkLength + headLength

    // MARK: Hand subdivision (approximate)

    /// Share of the hand's mass in the palm when fingers are articulated; the rest is split over the digits.
    static let palmMassShare = 0.67
    /// Palm length (wrist to the knuckles) as a fraction of hand length.
    static let palmLength = 0.53
}
