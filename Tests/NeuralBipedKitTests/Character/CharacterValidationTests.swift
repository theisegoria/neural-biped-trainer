import Foundation
import Testing
@testable import NeuralBipedKit

/// Each kind of broken description is rejected with a message naming the problem and a recovery hint.
@Suite struct CharacterValidationTests {
    typealias D = CharacterDescription

    private func rejection(_ edit: (inout CharacterParts) -> Void) -> BipedError? {
        var parts = DigitigradeCharacter.parts()
        edit(&parts)
        do {
            _ = try parts.build()
            return nil
        } catch let error as BipedError {
            return error
        } catch {
            return nil
        }
    }

    private func expectRejected(containing text: String, _ edit: (inout CharacterParts) -> Void) {
        let error = rejection(edit)
        #expect(error != nil, "expected a rejection mentioning \(text)")
        #expect(error?.message.contains(text) == true, "message was: \(error?.message ?? "none")")
        #expect(error?.recovery?.isEmpty == false)
    }

    @Test func validCharacterIsAccepted() {
        #expect(rejection { _ in } == nil)
    }

    @Test func danglingParent() {
        expectRejected(containing: "body 'left_shin' has parent 'pelvis', which does not exist") { parts in
            parts.bodies[parts.bodies.firstIndex { $0.name == "left_shin" } ?? 0].parent = "pelvis"
        }
    }

    @Test func duplicateNames() {
        expectRejected(containing: "two joints are named 'left_knee'") { parts in
            parts.joints.append(D.Joint(name: "left_knee", body: "right_shin", axis: SIMD3(0, 1, 0), range: D.Limits(-1, 1)))
        }
        expectRejected(containing: "two bodies are named 'tail_2'") { parts in
            parts.bodies.append(D.Body(name: "tail_2", parent: "torso", position: .zero))
        }
    }

    @Test func invertedJointRange() {
        expectRejected(containing: "joint 'tail_2_yaw' has an inverted range") { parts in
            parts.joints[parts.joints.firstIndex { $0.name == "tail_2_yaw" } ?? 0].range = D.Limits(0.7, -0.7)
        }
    }

    @Test func actuatorOnUnknownJoint() {
        expectRejected(containing: "actuator 'neck_roll_servo' drives joint 'neck_roll', which does not exist") { parts in
            parts.actuators.append(D.Actuator(name: "neck_roll_servo", joint: "neck_roll", kp: 10))
        }
    }

    @Test func missingFeet() {
        expectRejected(containing: "declares 1 feet; a biped needs two") { parts in
            parts.roles.feet.removeLast()
        }
        expectRejected(containing: "lists contact geom 'left_heel', which does not exist") { parts in
            parts.roles.feet[0].contactGeoms.append("left_heel")
        }
    }

    @Test func mirrorPairMismatch() {
        expectRejected(containing: "mirror pair mismatch: joints 'left_knee' and 'right_ankle'") { parts in
            parts.roles.mirror.jointPairs.removeAll { $0.left == "left_knee" || $0.left == "left_ankle" }
            parts.roles.mirror.jointPairs.append(D.MirrorPair(left: "left_knee", right: "right_ankle"))
            parts.roles.mirror.jointPairs.append(D.MirrorPair(left: "left_ankle", right: "right_knee"))
        }
        expectRejected(containing: "mirror pair mismatch: joint 'left_knee' and its mirror 'right_knee' disagree") { parts in
            parts.roles.mirror.signFlippedJoints.append("left_knee")
        }
        expectRejected(containing: "mirror pair mismatch: the axes of 'left_hip_yaw' and 'right_hip_yaw' are not mirror images") { parts in
            parts.joints[parts.joints.firstIndex { $0.name == "right_hip_yaw" } ?? 0].axis = SIMD3(1, 0, 1)
        }
    }

    @Test func nonPositiveMass() {
        expectRejected(containing: "geom 'left_femur' has non-positive mass 0.0 kg") { parts in
            parts.geoms[parts.geoms.firstIndex { $0.name == "left_femur" } ?? 0].massSource = .mass(kilograms: 0)
        }
        expectRejected(containing: "body 'tail_3' has no mass") { parts in
            parts.geoms.removeAll { $0.body == "tail_3" }
        }
    }

    @Test func decodingValidates() throws {
        let character = try DigitigradeCharacter.description()
        let data = try JSONEncoder().encode(character)
        #expect(try JSONDecoder().decode(D.self, from: data) == character)

        var object = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        var roles = try #require(object["roles"] as? [String: Any])
        roles["standingRootHeight"] = -1.0
        object["roles"] = roles
        let broken = try JSONSerialization.data(withJSONObject: object)
        #expect(throws: BipedError.self) { try JSONDecoder().decode(D.self, from: broken) }
    }
}
