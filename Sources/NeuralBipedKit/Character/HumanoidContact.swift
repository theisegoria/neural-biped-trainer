import Foundation

/// Contact parameters for each `HumanoidOptions.ContactModel`.
///
/// MuJoCo combines a pair of geoms by taking the larger condim and the larger of each friction coefficient, and
/// averages solref and solimp. The character's `ContactDefaults` also set the ground's parameters (they are written
/// as the default geom class), so the foot's own friction only has to raise what it needs.
enum HumanoidContact {
    typealias D = CharacterDescription

    /// Contact shared by every geom and the ground.
    static func defaults(_ model: HumanoidOptions.ContactModel) -> D.ContactDefaults {
        switch model {
        case .reference:
            // A 3-D friction cone with sliding friction 1, MuJoCo's default soft-contact time constant (0.02 s, more
            // than twice the 120 Hz step), and an impedance of 0.95–0.99 over the first millimetre, stiffer than
            // MuJoCo's 0.9–0.95, which keeps the standing feet's sink to about 0.3 mm.
            return D.ContactDefaults(condim: 3, friction: SIMD3(1.0, 0.005, 0.0001), solref: SIMD2(0.02, 1),
                                     solimp: SIMD3(0.95, 0.99, 0.001))
        case .shoe:
            // Rubber sole on a hard, dry floor: sliding friction 0.9 (dry rubber on concrete or wood is quoted at
            // about 0.6–1.0; from memory, unverified). The impedance rises from 0.9 to 0.99 over the first 2 mm of
            // sink, a progressive cushion like a shoe's midsole, with a slightly slower, critically damped time
            // constant (0.025 s, three steps at 120 Hz) so a landing does not ring. Standing sink is about 1 mm.
            return D.ContactDefaults(condim: 3, friction: SIMD3(0.9, 0.005, 0.0001), solref: SIMD2(0.025, 1),
                                     solimp: SIMD3(0.9, 0.99, 0.002))
        }
    }

    /// The foot geoms' own friction and contact dimensionality, `nil` to use the defaults.
    static func foot(_ model: HumanoidOptions.ContactModel) -> (friction: SIMD3<Double>?, condim: Int?) {
        switch model {
        case .reference:
            return (nil, nil)
        case .shoe:
            // condim 6 adds torsional and rolling friction. Torsional friction is a length: for a circular patch of
            // radius a under uniform pressure the friction torque is (2/3) μ N a, so a heel or ball patch of about
            // 2.5 cm radius gives (2/3)(0.9)(0.025) ≈ 0.015 m. Rolling friction (0.001 m, a judgment call) only damps
            // rocking; larger values would fight the heel-to-toe roll.
            return (SIMD3(0.9, 0.015, 0.001), 6)
        }
    }
}
