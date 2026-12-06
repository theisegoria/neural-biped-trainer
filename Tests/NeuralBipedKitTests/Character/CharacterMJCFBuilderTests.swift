import CMuJoCo
import Foundation
import Testing
@testable import NeuralBipedKit

@Suite struct CharacterMJCFBuilderTests {
    @Test func buildingTwiceGivesIdenticalText() throws {
        let builder = MJCFBuilder(options: .reference)
        #expect(try builder.build(try CharacterDescription.canonicalHumanoid())
            == builder.build(try CharacterDescription.canonicalHumanoid()))
        #expect(try builder.build(try DigitigradeCharacter.description())
            == builder.build(try DigitigradeCharacter.description()))
    }

    @Test func numbersAreWrittenInShortestRoundTripForm() {
        #expect(MJCFBuilder.format(0) == "0")
        #expect(MJCFBuilder.format(-0.0) == "0")
        #expect(MJCFBuilder.format(3) == "3")
        #expect(MJCFBuilder.format(-0.1054) == "-0.1054")
        #expect(MJCFBuilder.format(1.0 / 3.0) == "0.3333333333333333")
        #expect(Double(MJCFBuilder.format(0.0083333333)) == 0.0083333333)
    }

    @Test func digitigradeCharacterLoadsAndSteps() throws {
        let character = try DigitigradeCharacter.description()
        let loaded = try LoadedModel(xml: try MJCFBuilder().build(character))
        #expect(loaded.m.nu == 20)
        #expect(loaded.m.nq == 27)
        #expect(loaded.m.nkey == 1)
        let data = try #require(mj_makeData(loaded.model))
        defer { mj_deleteData(data) }
        mj_resetDataKeyframe(loaded.model, data, 0)
        let tail = loaded.id(mjOBJ_JOINT, "tail_1_pitch")
        #expect(data.pointee.qpos[Int(loaded.m.jnt_qposadr[tail])] == 0.1)
        let summary = character.summary
        for (index, joint) in summary.actuatedJoints.enumerated() { data.pointee.ctrl[index] = joint.defaultAngle }
        for _ in 0..<200 { mj_step(loaded.model, data) }
        #expect((0..<Int(loaded.m.nq)).allSatisfy { data.pointee.qpos[$0].isFinite })
        #expect((0..<Int(loaded.m.nv)).allSatisfy { data.pointee.qvel[$0].isFinite })
        #expect(data.pointee.qpos[2] > 0.2, "the character should not sink through the floor")
        #expect(close(character.totalMass, (0..<Int(loaded.m.nbody)).reduce(0.0) { $0 + loaded.m.body_mass[$1] }))
    }

    @Test func heightFieldPlaceholderLoads() throws {
        var options = SimulationOptions(ground: nil)
        options.heightField = SimulationOptions.HeightField(rows: 16, columns: 16, halfSize: SIMD2(4, 4),
                                                            maxElevation: 0.3, baseDepth: 0.1)
        let loaded = try LoadedModel(xml: try MJCFBuilder(options: options).build(try DigitigradeCharacter.description()))
        #expect(loaded.m.nhfield == 1)
        #expect(loaded.id(mjOBJ_GEOM, "terrain") >= 0)
        #expect(loaded.id(mjOBJ_GEOM, "ground") == -1)
    }

    @Test func unusableOptionsAreRejected() throws {
        let character = try DigitigradeCharacter.description()
        #expect(throws: BipedError.self) { try MJCFBuilder(options: SimulationOptions(timestep: 0)).build(character) }
        var options = SimulationOptions()
        options.heightField = SimulationOptions.HeightField(rows: 1, columns: 8, halfSize: SIMD2(1, 1),
                                                            maxElevation: 0.1, baseDepth: 0.1)
        #expect(throws: BipedError.self) { try MJCFBuilder(options: options).build(character) }
    }
}
