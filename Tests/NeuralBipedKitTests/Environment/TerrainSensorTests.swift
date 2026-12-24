import CMuJoCo
import Foundation
import Testing
@testable import NeuralBipedKit

@Suite struct TerrainSensorTests {
    typealias Terrain = BipedEnvironmentConfiguration.Terrain
    typealias Sensor = BipedEnvironmentConfiguration.TerrainSensing

    @Test(arguments: Terrain.Kind.allCases)
    func geometryMatchesPhysicalRaysAndHeading(_ kind: Terrain.Kind) throws {
        let route = Terrain.course(kind, seed: 381)
        var setup = BipedEnvironmentConfiguration()
        setup.terrain = route
        setup.terrainSensing = .init()
        let surface = try TerrainSurface(route)
        let character = try EvaluationCharacters.resolve("humanoid", environment: setup)
        let model = try character.makeModel()
        try surface.validate(model: model)
        let data = try MuJoCoData(model: model)
        data.forward()
        for x in [route.entryX - 0.24, route.entryX + 0.13, route.entryX + 0.73,
                  route.entryX + 1.13, route.exitX - 0.13, route.exitX + 0.45] {
            let y = 1.37
            var from = [x, y, 2], down = [0.0, 0.0, -1.0]
            let distance = mj_ray(model.pointer, data.pointer, &from, &down, nil, true, -1, nil, nil)
            #expect(abs(2 - distance - surface.height(x: x, y: y)) < 1e-5)
        }
        let origin = SIMD2(route.entryX - 0.12, 0)
        let samples = try surface.samples(at: origin, heading: .init(1, 0))
        let reverse = try surface.samples(at: origin, heading: .init(-1, 0))
        #expect(samples.count == 35)
        #expect(samples[7] == 0)
        #expect(abs(samples[12] - reverse[2]) < 1e-5)
        if kind.usesSteps {
            #expect(abs(Double(samples[12]) - (kind.descending ? -route.amplitude : route.amplitude)) < 1e-6)
        }
        if kind.descending {
            #expect(surface.height(x: 0, y: 0) > 0)
            #expect(surface.height(x: route.exitX + 0.5, y: 0) == 0)
        }
    }

    @Test(arguments: CharacterRegistry.nativeNames)
    func mixedWorkersUseOneMirroredNetwork(_ name: String) throws {
        let source = CharacterSource.builtIn(name: name, options: [:])
        let old = try RunConfiguration.defaults(character: source, gaitClock: .init())
        var config = try RunConfiguration.defaults(character: source, gaitClock: .init(), terrainSensing: .init())
        config.environment.trainingCourseSeed = 12
        #expect(config.ppo.network.observationCount == old.ppo.network.observationCount + Sensor.count)
        let task = try BipedTrainingTask(configuration: config, relativeTo: nil)
        let mirror = try #require(task.mirror)
        let env = try #require(try task.makeEnvironment(configuration: config.environment, count: 6,
                                                       threads: 2) as? BipedVectorEnvironment)
        let grid = env.layout.range(of: .terrainHeights)
        #expect(grid.count == 35)
        #expect(grid.upperBound == config.ppo.network.observationCount)
        for j in 0..<35 {
            #expect(mirror.observation.indices[grid.lowerBound + j] == grid.lowerBound + j/5*5 + 4 - j%5)
        }
        let buffers = StepBuffers(environmentCount: 6, observationCount: env.observationCount)
        env.reset(seed: 94, into: buffers)
        for i in 0..<6 {
            let instance = env.instance(i)
            #expect(instance.configuration.terrain?.kind == (i == 0 ? nil : Terrain.Kind.allCases[i-1]))
            let root = instance.rootKinematics()
            #expect(abs(instance.relativeHeight(root) - instance.topology.nominalHeight) < 0.2)
            let f = root.toWorld(instance.topology.forwardAxis)
            let surface = try TerrainSurface(instance.configuration.terrain)
            if i != 0 { #expect(abs(atan2(f.y, f.x)) <= 0.100001) }
            let expected = try surface.samples(at: .init(root.position.x,root.position.y), heading: .init(f.x,f.y))
            for j in 0..<grid.count {
                #expect(buffers.observations[i * env.observationCount + grid.lowerBound + j] == expected[j])
            }
        }
        env.step(actions: Array(repeating: 0, count: 6 * env.actionCount), into: buffers)
        #expect(buffers.terminated.allSatisfy { !$0 })
    }

    @Test func invalidVersionsMissingSamplesAndWrongWorldAreRejected() throws {
        #expect(throws: BipedError.self) { try Sensor(version: 2).validate() }
        #expect(throws: BipedError.self) { try Sensor().validate(samples: [0]) }
        #expect(throws: BipedError.self) { try Sensor().validate(samples: .init(repeating: .nan, count: 35)) }
        let flat = try EvaluationCharacters.resolve("humanoid").makeModel()
        let stairs = try TerrainSurface(.course(.stairsDown, seed: 1))
        #expect(throws: BipedError.self) { try stairs.validate(model: flat) }
    }
}

extension TerrainSensorTests {
    @Test func routesHaveIndependentSeedsAndRejectStandingStill() throws {
        var setup = BipedEnvironmentConfiguration()
        setup.terrainSensing = .init()
        setup.assistStrength = 1
        let body = try EvaluationCharacters.resolve("humanoid", environment: setup)
        var suite = EvaluationSuite.locomotion(for: body, episodes: 8)
        #expect(suite.scenarios.count == 21)
        suite.selectSeeds(evaluation: 41, layout: 89)
        try suite.validate()
        let courses = suite.scenarios.filter { $0.course != nil }
        #expect(courses.map(\.name) == EvaluationSuite.routeNames)
        #expect(courses.allSatisfy { $0.course?.seed == 89 })
        var signed = EvaluationSuite.signedTurns(for: body)
        signed.selectSeeds(evaluation: 42, layout: nil)
        #expect(signed.scenarios.map(\.seed) == [42,42])
        let runner = ScenarioRunner(character: body, threadCount: 1)
        let policy = try EvaluationTesting.constantPolicy(body)
        for route in courses {
            var short = route
            short.durationSeconds = 0.15
            short.commands = [short.commands[0]]
            let config = runner.configuration(for: short, push: nil)
            #expect(config.assistStrength == 0 && config.referenceStride == nil && config.referenceInitialisation == nil)
            let report = try runner.run(short, policy: CPUEvaluationPolicy(policy, capacity: 8), recorder: nil)
            #expect(report.metrics["course.successFraction"] == 0)
            #expect(report.metrics["course.episodes"] == 8)
            #expect(report.metrics["course.episode7.passed"] == 0)
            for episode in 0..<8 {
                let yaw = try #require(report.metrics["course.episode\(episode).startHeading"])
                #expect(abs(yaw) <= 0.100001)
            }
        }
    }
}
