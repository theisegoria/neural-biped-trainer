import Foundation
@testable import NeuralBipedKit

/// A tiny two-legged test character: a 4 kg box torso on two 0.4 m legs, one actuated hip hinge each, spherical feet
/// whose bottoms touch the ground when the torso is at its nominal height of 0.5 m.
enum TinyBiped {
    static let xml = """
    <mujoco model="tiny_biped">
      <compiler angle="radian"/>
      <option timestep="0.005"/>
      <worldbody>
        <geom name="floor" type="plane" size="5 5 0.1"/>
        <body name="torso" pos="0 0 0.5">
          <freejoint name="root"/>
          <geom name="torso_box" type="box" size="0.1 0.15 0.05" mass="4"/>
          <body name="left_leg" pos="0 0.1 -0.05">
            <joint name="left_hip" type="hinge" axis="0 1 0" range="-1 1" damping="1"/>
            <geom name="left_shin" type="capsule" fromto="0 0 0 0 0 -0.35" size="0.03" mass="1" contype="0" conaffinity="0"/>
            <body name="left_foot" pos="0 0 -0.4">
              <geom name="left_sole" type="sphere" size="0.05" mass="0.5"/>
            </body>
          </body>
          <body name="right_leg" pos="0 -0.1 -0.05">
            <joint name="right_hip" type="hinge" axis="0 1 0" range="-1 1" damping="1"/>
            <geom name="right_shin" type="capsule" fromto="0 0 0 0 0 -0.35" size="0.03" mass="1" contype="0" conaffinity="0"/>
            <body name="right_foot" pos="0 0 -0.4">
              <geom name="right_sole" type="sphere" size="0.05" mass="0.5"/>
            </body>
          </body>
        </body>
      </worldbody>
      <actuator>
        <position name="left_hip_servo" joint="left_hip" kp="50" kv="2" forcerange="-20 20" ctrlrange="-1 1"/>
        <position name="right_hip_servo" joint="right_hip" kp="50" kv="2" forcerange="-20 20" ctrlrange="-1 1"/>
      </actuator>
    </mujoco>
    """

    static let roles = CharacterRoles(rootBody: "torso", footBodies: ["left_foot", "right_foot"],
                                      mirrorPairs: [.init(left: "left_hip", right: "right_hip")], nominalHeight: 0.5)

    static let mass = 7.0
    static let legLength = 0.5

    /// A quiet configuration (no randomisation, noise, pushes or delay) with only `weights` among the new terms.
    static func configuration(_ weights: [RewardTerm: Double] = [:], walking: Bool = true) -> BipedEnvironmentConfiguration {
        var configuration = BipedEnvironmentConfiguration().withoutPerturbations()
        configuration.resetNoise = .init()
        configuration.resetNoise.jointPosition = 0
        configuration.resetNoise.jointVelocity = 0
        configuration.resetNoise.yaw = 0
        for (term, weight) in weights { configuration.rewardWeights[term.rawValue] = weight }
        configuration.commands.standingProbability = walking ? 0 : 1
        configuration.commands.forwardVelocity = 1...1
        configuration.commands.lateralVelocity = 0...0
        configuration.commands.yawRate = 0...0
        return configuration
    }

    static func environment(_ configuration: BipedEnvironmentConfiguration, count: Int = 1) throws -> BipedVectorEnvironment {
        try BipedVectorEnvironment(xml: xml, roles: roles, configuration: configuration, environmentCount: count,
                                   threadCount: 1)
    }
}

/// Environments built from a `CharacterDescription`, with roles mapped here (the shared mapping lives elsewhere).
enum DescribedCharacter {
    static func roles(_ description: CharacterDescription) -> CharacterRoles {
        let r = description.roles
        let actuated = Set(description.actuators.map(\.joint))
        let pairs = r.mirror.jointPairs.filter { actuated.contains($0.left) && actuated.contains($0.right) }
            .map { CharacterRoles.MirrorPair(left: $0.left, right: $0.right) }
        return CharacterRoles(rootBody: r.rootBody, footBodies: r.feet.map(\.body), mirrorPairs: pairs,
                              nominalHeight: r.standingRootHeight, upReferenceBody: r.up.body, upReferenceAxis: r.up.axis)
    }

    static func environment(_ description: CharacterDescription, configuration: BipedEnvironmentConfiguration,
                            count: Int, threads: Int) throws -> BipedVectorEnvironment {
        try BipedVectorEnvironment(xml: try MJCFBuilder().build(description), roles: roles(description),
                                   configuration: configuration, environmentCount: count, threadCount: threads)
    }
}
