import Foundation
import Testing
@testable import NeuralBipedKit

@Suite struct CharacterSummaryTests {
    @Test func canonicalHumanoidCounts() throws {
        let summary = try CharacterDescription.canonicalHumanoid().summary
        #expect(summary.jointCount == 97)
        #expect(summary.actuatorCount == 97)
        #expect(summary.actuatedJoints.count == 97)
        #expect(summary.footContactGeoms.count == 8)
        #expect(summary.footContactGeoms.first == "left_heel_contact")
        #expect(summary.suggestedHiddenWidth == 512)
        #expect(summary.suggestedActionScale > 0.1 && summary.suggestedActionScale < 0.5)
        let knee = try #require(summary.actuatedJoints.first { $0.joint == "l_lower_leg_flexion" })
        #expect(knee.kp == 205)
        #expect(knee.range == CharacterDescription.Limits(0, 2.53073))
        #expect(knee.defaultAngle == 0)
    }

    @Test func mirrorTwiceIsIdentity() throws {
        for character in [try CharacterDescription.canonicalHumanoid(), try DigitigradeCharacter.description()] {
            let summary = character.summary
            #expect(summary.mirrorPermutation.indices.allSatisfy { summary.mirrorPermutation[summary.mirrorPermutation[$0]] == $0 })
            var generator = SeededGenerator(seed: 3)
            let action = (0..<summary.actuatorCount).map { _ in generator.nextGaussian() }
            #expect(summary.mirror(summary.mirror(action)) == action)
            #expect(summary.mirror(action) != action)
        }
    }

    @Test func humanoidMirrorPairsLeftWithRight() throws {
        let summary = try CharacterDescription.canonicalHumanoid().summary
        let names = summary.actuatedJoints.map(\.joint)
        for (index, name) in names.enumerated() {
            let mirrored = names[summary.mirrorPermutation[index]]
            if name.hasPrefix("l_") {
                #expect(mirrored == "r_" + name.dropFirst(2))
            } else if name.hasPrefix("r_") {
                #expect(mirrored == "l_" + name.dropFirst(2))
            } else {
                #expect(mirrored == name)
            }
        }
        // Lateral axis x: rotations about x keep their sign, about y and z they flip.
        let signs = Dictionary(uniqueKeysWithValues: zip(names, summary.mirrorSigns))
        #expect(signs["l_upper_leg_abduction"] == 1)
        #expect(signs["l_upper_leg_flexion"] == -1)
        #expect(signs["l_upper_leg_twist"] == -1)
        #expect(signs["spine_lower_abduction"] == 1)
        #expect(signs["spine_lower_flexion"] == -1)
    }

    @Test func digitigradeMirrorFollowsItsOwnFrame() throws {
        let summary = try DigitigradeCharacter.description().summary
        let names = summary.actuatedJoints.map(\.joint)
        let signs = Dictionary(uniqueKeysWithValues: zip(names, summary.mirrorSigns))
        let partner = Dictionary(uniqueKeysWithValues: names.indices.map { (names[$0], names[summary.mirrorPermutation[$0]]) })
        #expect(partner["left_knee"] == "right_knee")
        #expect(partner["tail_2_yaw"] == "tail_2_yaw")
        // Lateral axis y: pitch about y keeps its sign; roll and yaw flip.
        #expect(signs["left_knee"] == 1)
        #expect(signs["left_hip_roll"] == -1)
        #expect(signs["tail_1_yaw"] == -1)
        #expect(signs["tail_1_pitch"] == 1)
    }

    @Test func defaultsScaleWithTheCharacter() throws {
        let humanoid = try CharacterDescription.canonicalHumanoid().summary
        let small = try DigitigradeCharacter.description().summary
        #expect(small.jointCount == 20)
        #expect(small.suggestedHiddenWidth < humanoid.suggestedHiddenWidth)
        #expect(small.suggestedActionScale > humanoid.suggestedActionScale)
        let tailPitch = try #require(small.actuatedJoints.first { $0.joint == "tail_1_pitch" })
        #expect(tailPitch.defaultAngle == 0.1)
    }
}
