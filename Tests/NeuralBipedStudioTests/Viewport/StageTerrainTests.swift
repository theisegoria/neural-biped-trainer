import Foundation
import Testing
import simd
@testable import NeuralBipedKit
@testable import NeuralBipedStudio

/// NBU-17: the stage draws a run's rough ground from the same seeded heights its physics uses.
@MainActor
struct StageTerrainTests {
    private static let field = try! BipedEnvironmentConfiguration.Terrain(amplitude: 0.05, seed: 3).field()

    @Test func meshVerticesAreThePhysicsHeights() throws {
        let field = Self.field
        let heights = try #require(field.surfaceHeights)
        let mesh = try #require(StageTerrainMesh(field: field))
        #expect(mesh.rows == field.rows && mesh.columns == field.columns)
        var worst: Float = 0
        for row in 0..<field.rows {
            for column in 0..<field.columns {
                let i = row * field.columns + column
                let at = field.samplePosition(row: row, column: column)
                // MuJoCo (x, y, z up) is stage (x, z up, -y).
                let expected = SIMD3(Float(at.x), Float(heights[i]), -Float(at.y))
                worst = max(worst, simd_length(mesh.positions[i] - expected))
            }
        }
        #expect(worst < 1e-5)
        // Surface triangles, then a skirt down to the floor along each edge.
        let surface = field.rows * field.columns
        #expect(mesh.positions.count == surface + 4 * (field.rows + field.columns))
        #expect(mesh.indices.count == 6 * (field.rows - 1) * (field.columns - 1) + 12 * (field.rows + field.columns - 2))
        #expect(mesh.indices.allSatisfy { Int($0) < mesh.positions.count })
        #expect(mesh.positions[surface...].enumerated().allSatisfy { $0.offset % 2 == 0 || $0.element.y == 0 })
        #expect(mesh.normals.count == mesh.positions.count && mesh.uvs.count == mesh.positions.count)
        #expect(mesh.normals[..<surface].allSatisfy { $0.y > 0 && abs(simd_length($0) - 1) < 1e-5 })
    }

    @Test func surfaceLookupFollowsTheDrawnTriangles() throws {
        let field = Self.field
        let mesh = try #require(StageTerrainMesh(field: field))
        for (row, column) in [(3, 4), (40, 22), (64, 64), (0, 0), (17, 60)] {
            let p = mesh.positions[row * field.columns + column]
            let found = try #require(mesh.surface(x: p.x, z: p.z), "sample (\(row), \(column))")
            #expect(abs(found.height - p.y) < 1e-5)
        }
        // Halfway along a cell's shared diagonal, both triangles agree.
        let b = mesh.positions[10 * field.columns + 11], d = mesh.positions[11 * field.columns + 10]
        let middle = (b + d) / 2
        #expect(abs((mesh.surface(x: middle.x, z: middle.z)?.height ?? -1) - middle.y) < 1e-5)
        // The spawn patch is level, and off the field there is only the floor.
        #expect(mesh.surface(x: 0.1, z: -0.1).map { $0.height == 0 && $0.normal == [0, 1, 0] } == true)
        #expect(mesh.surface(x: mesh.halfExtent.x + 0.5, z: 0) == nil)
    }

    @Test func footShadowsSitOnTheTerrain() throws {
        let mesh = try #require(StageTerrainMesh(field: Self.field))
        let shape = StageShapePlan(bodyIndex: 0, mesh: .box(size: [0.24, 0.05, 0.1]), localPosition: .zero,
                                   localOrientation: simd_quatf(angle: 0, axis: [0, 1, 0]), side: .right, part: .foot)
        var pose = StagePose(bodyCount: 1)
        // A foot resting on the highest bump.
        let top = try #require(mesh.heights.indices.max { mesh.heights[$0] < mesh.heights[$1] })
        let p = mesh.positions[top]
        pose.positions[0] = [p.x, p.y + 0.025, p.z]
        pose.orientations[0] = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        let ground = try #require(mesh.surface(x: p.x, z: p.z))
        let onTerrain = StageFootprint(shape: shape, pose: pose, terrain: mesh)
        let onFloor = StageFootprint(shape: shape, pose: pose)
        #expect(abs(onTerrain.position.y - (ground.height + StageTerrainMesh.lift + 0.001)) < 1e-6)
        #expect(simd_act(onTerrain.tilt, [0, 1, 0]).y > 0.9)
        #expect(simd_length(simd_act(onTerrain.tilt, [0, 1, 0]) - ground.normal) < 1e-5)
        // Planted on the terrain, the shadow is as strong as a planted foot's on the floor; measured from the floor it
        // would read as lifted.
        #expect(onTerrain.opacity > onFloor.opacity)
    }

    @Test func recordingsShowTerrainOnlyUnderTheRoughScenario() {
        var recording = SampleRuns.recording(frames: 120)
        recording.scenarios = [
            .init(scenario: "slow walk", firstPacket: 0, packetCount: 60),
            .init(scenario: EvaluationSuite.roughGroundScenario, firstPacket: 60, packetCount: 60),
        ]
        let stage = StageModel()
        let player = RecordingPlayer()
        player.terrain = Self.field
        player.show(recording, on: stage)
        #expect(stage.terrain == nil)
        player.seek(to: 75)
        #expect(stage.terrain == Self.field)
        player.seek(to: 59)
        #expect(stage.terrain == nil)
        player.show(Recording(segments: []), on: stage)
        #expect(stage.terrain == nil)
    }

    @Test func aRunsTerrainComesFromItsRunFile() throws {
        let folder = try TemporaryFolder()
        defer { folder.cleanUp() }
        var settings = StudioRunSettings()
        settings.seed = 7
        settings.task.terrain = .rough
        settings.task.terrainRoughness = 0.04
        let rough = try RunFolders.createRun(in: folder.url, settings: settings)
        #expect(RunConfigurationMapping.terrain(in: rough) == (try BipedEnvironmentConfiguration.Terrain(amplitude: 0.04, seed: 7).field()))
        settings.task.terrain = .flat
        let flat = try RunFolders.createRun(in: folder.url, settings: settings)
        #expect(RunConfigurationMapping.terrain(in: flat) == nil)
    }
}
