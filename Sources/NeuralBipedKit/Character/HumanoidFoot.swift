import Foundation

// The rounded foot: contact capsules instead of boxes, so the foot rolls rather than tips over an edge.
//
// In the foot frame (origin at the ankle, x forward, sole at z = -ankleHeight), for the left foot (the right is the
// mirror image, medial is -y on the left):
// - heel: a capsule across the heel breadth whose back edge is the heel's back and whose bottom is the sole;
// - ball: a capsule across the metatarsal heads, oblique like the metatarsal break (first head ahead, fifth behind),
//   its axis at the height of the metatarsophalangeal joint centres;
// - toes: a toe-pad capsule near the tip, also oblique, on the toe body (hinged at the metatarsophalangeal joint
//   centre, the ball capsule's axis) or, without toes, on the foot itself.
// As the shank rotates over the planted foot the load moves from the heel capsule to the ball capsule; once the heel
// lifts the foot rolls on the ball and the toe hinge bends, moving the load onto the toe pad.

extension HumanoidSkeleton {
    /// Adds the rounded contact geoms (and the toe body and hinge, with toes) to `side`'s foot.
    mutating func buildRoundedFootContacts(_ side: Side, toeMass: Double, toeHalf: SIMD3<Double>, pad: Double) {
        typealias A = HumanoidAnthropometry
        let s = size, p = side.prefix, length = s.footLength
        let foot = p + "foot"
        let heelX = -A.heelBehindAnkle * length
        let metatarsalX = heelX + A.metatarsalFromHeel * length
        let tipX = heelX + length
        let sole = -s.ankleHeight
        let halfBreadth = A.footBreadth * s.height / 2
        let contact = HumanoidContact.foot(options.contactModel)

        let heelRadius = A.heelRadius * length
        let heelHalf = max(A.heelBreadthShare * halfBreadth - heelRadius, 0.1 * heelRadius)
        let heelCentre = SIMD3(heelX + heelRadius, 0, sole + heelRadius)
        geom(p + "heel", body: foot, .capsule(radius: heelRadius,
                                              from: side.position(heelCentre - SIMD3(0, heelHalf, 0)),
                                              to: side.position(heelCentre + SIMD3(0, heelHalf, 0))),
             friction: contact.friction, condim: contact.condim)

        let ballRadius = A.ballRadius * length
        let ballHalf = halfBreadth - ballRadius
        let skew = A.metatarsalObliquity * length
        // Medial (first metatarsal) end first.
        geom(p + "ball", body: foot, .capsule(radius: ballRadius,
                                              from: side.position(SIMD3(metatarsalX + skew, -ballHalf, sole + ballRadius)),
                                              to: side.position(SIMD3(metatarsalX - skew, ballHalf, sole + ballRadius))),
             friction: contact.friction, condim: contact.condim)

        let toeRadius = A.toePadRadius * length
        let toeHalfBreadth = A.toeBreadthShare * halfBreadth - toeRadius
        let halluxX = tipX - toeRadius
        let littleX = halluxX - A.toePadObliquity * length
        var contacts = [p + "heel", p + "ball"]
        if options.toes {
            let toes = p + "toes"
            // The toe body's origin is the metatarsophalangeal joint centre, on the ball capsule's axis.
            let joint = SIMD3(metatarsalX, 0, sole + ballRadius)
            body(toes, parent: foot, at: side.position(joint), [
                HumanoidMassElement.box(mass: toeMass, halfExtents: toeHalf,
                                        center: SIMD3(toeHalf.x, 0, pad - ballRadius)),
            ])
            let stiffness = options.joints == .physiological ? A.toeStiffnessPerKilogram * s.mass : 0
            hinge(p + "toe_flexion", body: toes, axis: side.axis(Self.y), range: Self.degrees(-70, 40), group: "toes",
                  torque: 0.4, load: .toe, stiffness: stiffness)
            let z = sole + toeRadius - joint.z
            geom(toes, body: toes, .capsule(radius: toeRadius,
                                            from: side.position(SIMD3(halluxX - metatarsalX, -toeHalfBreadth, z)),
                                            to: side.position(SIMD3(littleX - metatarsalX, toeHalfBreadth, z))),
                 friction: contact.friction, condim: contact.condim)
            contacts.append(toes)
        } else {
            let z = sole + toeRadius
            geom(p + "toe_tip", body: foot, .capsule(radius: toeRadius,
                                                     from: side.position(SIMD3(halluxX, -toeHalfBreadth, z)),
                                                     to: side.position(SIMD3(littleX, toeHalfBreadth, z))),
                 friction: contact.friction, condim: contact.condim)
            contacts.append(p + "toe_tip")
        }
        footContacts[side == .left ? 0 : 1] = contacts
    }
}
