import Foundation
import Testing
@testable import NeuralBipedKit

extension DemoTests {
    @Suite struct ScriptedGaitTests {
        struct Bodies {
            let header: FrameHeader
            func index(_ name: String) throws -> Int { try #require(header.bodyNames.firstIndex(of: name)) }
        }

        static func z(_ packet: FramePacket, _ body: Int) -> Float { packet.bodyPositions[3 * body + 2] }
        static func y(_ packet: FramePacket, _ body: Int) -> Float { packet.bodyPositions[3 * body + 1] }

        @Test func gaitLooksLikeWalking() throws {
            let (header, packets) = try DemoRecording.packets(seed: 3, duration: 10, resetTime: 6)
            #expect(packets.count == 600)
            let bodies = Bodies(header: header)
            let pelvis = try bodies.index("pelvis"), head = try bodies.index("head")
            let left = try bodies.index("left_foot"), right = try bodies.index("right_foot")
            let leftHand = try bodies.index("left_hand"), rightHand = try bodies.index("right_hand")
            let leftShoulder = try bodies.index("left_upper_arm"), rightShoulder = try bodies.index("right_upper_arm")

            for packet in packets {
                for b in 0..<packet.bodyCount { #expect(packet.bodyPositions[3 * b + 2] >= -0.01) }
                #expect(Self.z(packet, head) > Self.z(packet, pelvis) + 0.4)
                #expect(Self.z(packet, leftHand) < Self.z(packet, leftShoulder) - 0.3)
                #expect(Self.z(packet, rightHand) < Self.z(packet, rightShoulder) - 0.3)
                #expect(packet.rewardTerms.count == header.rewardTermNames.count)
                #expect(packet.command.count == header.commandCount)
            }

            // The feet alternate: which foot is lower, and which is further forward (-y), each switch about twice a
            // second over the first episode.
            let episode = packets[0..<360]
            func switches(_ value: (FramePacket) -> Bool) -> Int {
                zip(episode.dropFirst(), episode).filter { value($0) != value($1) }.count
            }
            let lowerSwitches = switches { Self.z($0, left) < Self.z($0, right) }
            let forwardSwitches = switches { Self.y($0, left) < Self.y($0, right) }
            #expect((9...14).contains(lowerSwitches), "lower foot switched \(lowerSwitches) times")
            #expect((9...14).contains(forwardSwitches), "leading foot switched \(forwardSwitches) times")
            // Each foot spends time clearly off the ground.
            #expect(episode.map { Self.z($0, left) }.max()! > episode.map { Self.z($0, left) }.min()! + 0.05)
            #expect(episode.contains { $0.contactCount == 1 } && episode.contains { $0.contactCount == 2 })
            // The arms swing against the legs: when the left foot leads, the right hand does.
            // (At mid-stride the arms pass each other while the swing knee still holds the feet apart, so only frames
            // where both pairs are clearly apart count.)
            let apart = episode.filter {
                abs(Self.y($0, left) - Self.y($0, right)) > 0.3 && abs(Self.y($0, leftHand) - Self.y($0, rightHand)) > 0.05
            }
            #expect(apart.count > 100)
            for packet in apart {
                let leftLeads = Self.y(packet, left) < Self.y(packet, right)
                #expect(leftLeads == (Self.y(packet, rightHand) < Self.y(packet, leftHand)),
                        "step \(packet.step): feet \(Self.y(packet, left) - Self.y(packet, right)), hands \(Self.y(packet, leftHand) - Self.y(packet, rightHand))")
            }

            // Forward is -y at about 1 m/s, and the reset teleports the figure back.
            let travelled = Self.y(packets[300], pelvis) - Self.y(packets[60], pelvis)
            #expect(travelled < -3.4 && travelled > -4.6, "travelled \(travelled) m in 4 s")
            #expect(Self.y(packets[360], pelvis) > Self.y(packets[359], pelvis) + 4)
            #expect(packets[360].step == 0 && packets[359].step == 359)
        }

        @Test func headerDescribesTheCanonicalHumanoid() throws {
            let gait = try ScriptedGait()
            let header = gait.header
            #expect(header.bodyNames.first == "root")
            #expect(header.bodyNames.contains("left_foot") && header.bodyNames.contains("head"))
            #expect(header.shapes.contains { $0.kind == .box } && header.shapes.contains { $0.kind == .capsule })
            #expect(header.rewardTermNames == RewardTerm.allCases.map(\.rawValue))
            #expect(try FrameHeader(decoding: header.encoded()) == header)
        }
    }
}
