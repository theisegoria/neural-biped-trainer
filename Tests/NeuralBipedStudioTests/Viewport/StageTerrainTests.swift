import CoreGraphics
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
        let a = mesh.positions[10 * field.columns + 10], e = mesh.positions[11 * field.columns + 11]
        let middle = (a + e) / 2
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

extension StageTerrainTests {
    @Test func stairsRenderAndSeekAtTheRecordedElevation() throws {
        let course = BipedEnvironmentConfiguration.Terrain.course(.stairsDown, seed: 93)
        let surface = try TerrainSurface(course)
        let mesh = try #require(StageTerrainMesh(boxes: surface.boxes))
        for i in 0...6 {
            let x = course.entryX + (Double(i) - 0.5) * course.cellSize
            let y = mesh.surface(x: Float(x), z: 0)?.height ?? 0
            #expect(abs(Double(y) - surface.height(x: x, y: 0)) < 1e-5)
        }
        var recording = SampleRuns.recording(frames: 120)
        recording.scenarios = [
            .init(scenario: "stand", firstPacket: 0, packetCount: 60),
            .init(scenario: "stairs-down", firstPacket: 60, packetCount: 60, terrain: course, evaluationSeed: 22),
        ]
        let stage = StageModel(), player = RecordingPlayer()
        player.show(recording, on: stage)
        player.seek(to: 83)
        #expect(stage.stairBoxes == surface.boxes)
        player.seek(to: 18)
        #expect(stage.stairBoxes.isEmpty)
    }

    @Test func mixedCourseDraftRetainsTheIndependentLayoutSeed() throws {
        var draft = StudioRunSettings()
        draft.task.terrain = .mixed
        draft.task.layoutSeed = 602
        draft.seed = 61
        let native = try RunConfigurationMapping.configuration(draft)
        #expect(native.ppo.network.observationCount == 161)
        #expect(native.environment.trainingCourseSeed == 602)
        #expect(native.seed == 61)
        let settings = RunConfigurationMapping.settings(from: native)
        #expect(settings.task.terrain == .mixed && settings.task.usesSensor)
        #expect(settings.task.layoutSeed == 602)
    }

    @Test(arguments: BipedEnvironmentConfiguration.Terrain.Kind.allCases)
    func treadMarkingsStayOnThePhysicalSurface(_ kind: BipedEnvironmentConfiguration.Terrain.Kind) throws {
        let course = BipedEnvironmentConfiguration.Terrain.course(kind, seed: 301)
        let physics = try TerrainSurface(course)
        let mesh = try #require(physics.field.flatMap(StageTerrainMesh.init(field:)) ?? StageTerrainMesh(boxes: physics.boxes))
        #expect(mesh.finishes.count * 3 == mesh.indices.count)
        #expect(mesh.finishes.contains(.wall) && mesh.finishes.contains(.surface))
        let edges = mesh.finishes.indices.filter { mesh.finishes[$0] == .edge }
        #expect(edges.count == 2 * physics.boxes.count)
        for face in edges {
            let vertices = mesh.indices[(face * 3)..<(face * 3 + 3)].map { mesh.positions[Int($0)] }
            let x = (vertices[0].x + vertices[1].x + vertices[2].x) / 3
            let y = physics.height(x: Double(x), y: 0)
            #expect(vertices.allSatisfy { abs(Double($0.y) - y) < 1e-5 })
        }
        let worst = zip(mesh.uvs, mesh.positions).map { uv, p in
            simd_length(uv - SIMD2(p.x + 0.5, 0.5 - p.z))
        }.max() ?? 1
        #expect(worst < 0.00001)
    }

    @Test func shellAndVisorHaveDistinctFinishes() {
        let row = (0..<7).map { StageSkinShading.sample(u: 1, v: (Float($0) + 0.5) / 32) }
        #expect(row[1].roughness > row[0].roughness && row[3].roughness < row[0].roughness)
        #expect(row[2].metallic > 0.7 && row[1].metallic == 0)
        #expect(row[4].color.x > row[4].color.z && row[5].color.z > row[5].color.x)
        #expect(StageSkinShading.sample(u: 1, v: StageSkinShading.skinRow).metallic == 0)
    }
}

extension StageTerrainTests {
    @Test func followTracksTheLandingAndKeepsCrouchesVisible() throws {
        var camera = StageCamera()
        camera.panOffset.y = 0.12
        camera.step(dt: 0.016, followTarget: [0,1.66,0], snap: true, ground: 0.78)
        let high = camera.anchor.y
        #expect(abs(high - StageCamera.default.anchor.y - 0.78) < 1e-5)
        camera.step(dt: 0.016, followTarget: [0,0.85,0], ground: 0.78)
        #expect(camera.anchor.y == high)
        camera.step(dt: 0.016, followTarget: [1,1.4,0], ground: 0.61)
        #expect(camera.anchor.y < high && camera.anchor.y > high - 0.17)
        #expect(camera.panOffset.y == 0.12)
        let course = BipedEnvironmentConfiguration.Terrain.course(.stairsUp, seed: 4)
        let surface = try TerrainSurface(course)
        let mesh = try #require(StageTerrainMesh(boxes: surface.boxes))
        let start = Float(course.entryX) - 0.12
        let arrow = StageOverlayEntities.velocityLayout([1,0,0], origin: [start,0,0], lift: 0.05, terrain: mesh)
        #expect(arrow.visible)
        #expect(arrow.origin.y > Float(surface.height(x: Double(start + arrow.length), y: 0)))
    }

    @Test(arguments: CharacterRegistry.nativeNames)
    func setupShowsTheSelectedBodyOnEverySurfaceWithoutTraining(_ name: String) throws {
        var settings = StudioRunSettings()
        settings.task.terrain = .mixed
        settings.task.layoutSeed = 12
        let base = try BipedTrainingTask.setupPreview(character: name, terrain: nil)
        for surface in SetupRequest.surfaces {
            let request = SetupRequest(name: name, settings: settings, selectedSurface: surface)
            let view = try BipedTrainingTask.setupPreview(character: request.name, terrain: request.terrain)
            #expect(view.header == base.header)
            #expect(view.frame.bodyCount == view.header.bodyNames.count)
            #expect(view.frame.time == 0 && view.frame.step == 0)
            #expect(view.frame.bodyPositions.allSatisfy { $0.isFinite })
            #expect(view.frame.bodyOrientations.allSatisfy { $0.isFinite })
            #expect(view.frame.command == [0, 0, 0])
            #expect(abs(view.frame.centerOfMass.z - base.frame.centerOfMass.z
                        - Float(view.surface.height(x: 0, y: 0))) < 0.001)
            #expect(request.terrain?.kind?.rawValue == (surface == .flat ? nil : surface.rawValue))
            var edit = settings
            edit.rewards.energy += 0.01
            #expect(SetupRequest(name: name, settings: edit, selectedSurface: surface) == request)
        }
        #expect(settings.task.terrain == .mixed)
    }

    @Test func changingStageRebindsBodyPoseAndTerrainWithIdenticalRevisionNumbers() throws {
        let driver = StageDriver()
        var previous: StageModel?
        for (body, kind) in [("humanoid", BipedEnvironmentConfiguration.Terrain.Kind.uneven),
                             ("humanoid-fingered", .stairsDown), ("humanoid-minimal", .rampUp)] {
            let pose = try BipedTrainingTask.setupPreview(character: body, terrain: .course(kind, seed: 12))
            let stage = StageModel()
            stage.header = pose.header
            stage.showSurface(pose.surface)
            stage.frame = pose.frame
            if let previous {
                #expect(previous.headerRevision == stage.headerRevision)
                #expect(previous.terrainRevision == stage.terrainRevision)
                #expect(previous.frameRevision == stage.frameRevision)
            }
            driver.tick(stage, dt: 1.0 / 60)
            try verifyScene(driver, stage)
            previous = stage
        }
    }

    private func verifyScene(_ driver: StageDriver, _ stage: StageModel) throws {
        let frame = try #require(stage.frame)
        #expect(driver.scene.plan?.bodyNames == stage.header?.bodyNames)
        try #require(driver.pose.bodyCount == frame.bodyCount)
        for i in 0..<frame.bodyCount {
            let v = frame.bodyPositions
            let point = StageAxes.stage(SIMD3(v[3*i], v[3*i+1], v[3*i+2]))
            #expect(simd_distance(point, driver.pose.positions[i]) < 0.0001)
        }
        let expected = stage.stairBoxes.isEmpty ? stage.terrain.flatMap(StageTerrainMesh.init(field:))
                                                : StageTerrainMesh(boxes: stage.stairBoxes)
        let matches = driver.scene.terrain == expected
        try #require(matches, "The renderer retained a different terrain mesh.")
    }

    /// Read the light neutral shell in the actual BGRA8 capture. The dark floor
    /// and coloured step markings must not make an empty or cropped shot pass.
    private func verifyFraming(_ image: CGImage, label: String) throws {
        let bytes = try #require(image.dataProvider?.data)
        let pixels = try #require(CFDataGetBytePtr(bytes))
        try #require(image.bitsPerPixel == 32 && CFDataGetLength(bytes) >= image.height * image.bytesPerRow)
        var top = image.height, bottom = -1, count = 0
        for y in 0..<image.height {
            let row = pixels.advanced(by: image.bytesPerRow * y)
            for x in 0..<image.width {
                let i = x * 4
                let low = min(row[i], row[i+1], row[i+2])
                guard low > 145, max(row[i], row[i+1], row[i+2]) - low < 40 else { continue }
                top = min(top, y)
                bottom = max(bottom, y)
                count += 1
            }
        }
        #expect(count > image.width * image.height / 500 && bottom - top > image.height / 3,
                "Missing or undersized shell in \(label)")
        #expect(top >= image.height / 40 && bottom < image.height - image.height / 40,
                "Head or boots cropped in \(label)")
    }

    /// Static physics reset views only. Never count these toward the movement or video gates.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["NBS_GPU_TESTS"] == "1" &&
                   ProcessInfo.processInfo.environment["NBS_VIEWPORT_REVIEW"] != nil))
    func renderCourseEntrances() async throws {
        let path = try #require(ProcessInfo.processInfo.environment["NBS_VIEWPORT_REVIEW"])
        let folder = URL(fileURLWithPath: path, isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let capture = try StageCapture(width: 1440, height: 900)
        for name in CharacterRegistry.nativeNames {
            for kind in BipedEnvironmentConfiguration.Terrain.trainingOrder {
                let route = kind.map { BipedEnvironmentConfiguration.Terrain.course($0, seed: 12) }
                let pose = try BipedTrainingTask.setupPreview(character: name, terrain: route)
                let stage = StageModel()
                stage.header = pose.header
                stage.smoothing = false
                stage.showsTrail = false
                stage.showsContacts = false
                stage.showsCenterOfMass = false
                stage.showsVelocity = false
                stage.showSurface(pose.surface)
                stage.frame = pose.frame
                stage.frameSetup(course: route != nil)
                _ = try await capture.render(stage, dt: 0.016)
                let image = try await capture.render(stage, dt: 0.016)
                try verifyScene(capture.driver, stage)
                #expect(image.width == 1440 && image.height == 900)
                let label = route?.kind?.rawValue ?? "flat"
                try StageCapture.writePNG(image, to: folder.appendingPathComponent("\(name)-\(label).png"))
                try verifyFraming(image, label: "\(name)-\(label)")
            }
        }
    }
}
