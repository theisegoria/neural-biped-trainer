import Foundation
import Testing
@testable import NeuralBipedKit

/// Reference-state initialisation: training episodes that start from poses of an imported walking cycle.
@Suite struct ReferenceInitialisationTests {
    /// A two-legged reference whose left hip swings through one left–right–left cycle (frames 1 to 61).
    static func walkingReference() throws -> MotionReference {
        let joint = [0.0, 0, 0, 0, 0, 0, 1]
        let rest = Array(repeating: joint, count: 7).flatMap { $0 }
        var frames = [[Double]]()
        for i in 0..<62 {
            var frame = rest
            let theta = 0.35 * sin(Double(i - 1) * Double.pi / 30)
            frame[10] = sin(theta / 2)
            frame[13] = cos(theta / 2)
            frame[2] = 0.02 * Double(i)
            frames.append(frame)
        }
        let document: [String: Any] = [
            "schema": "neural-motion.reference/1", "fps": 60, "units": "m", "up": "+Y", "forward": "+Z",
            "names": ["root", "a", "b", "c", "d", "e", "f"], "parents": [-1, 0, 1, 2, 0, 4, 5],
            "chains": ["leftLeg": [1, 2, 3], "rightLeg": [4, 5, 6]], "rest": rest,
            "clipEndExclusive": [62], "poses": frames,
            "contacts": (0..<62).map { $0 == 1 || $0 == 61 ? 1 : ($0 == 31 ? 2 : 0) }]
        return try MotionReference.read(JSONSerialization.data(withJSONObject: document))
    }

    struct Humanoid {
        let task: BipedTrainingTask
        let environment: BipedEnvironmentConfiguration

        init() throws {
            let builtIn = try #require(CharacterRegistry.named("humanoid"))
            let defaults = try RunConfiguration.defaults(character: .builtIn(name: "humanoid", options: [:]))
            task = try BipedTrainingTask(character: builtIn.make([:]), simulation: defaults.simulation)
            environment = defaults.environment.withoutPerturbations()
        }

        func make(_ configuration: BipedEnvironmentConfiguration, count: Int = 1) throws -> BipedVectorEnvironment {
            let env = try #require(try task.makeEnvironment(configuration: configuration, count: count, threads: 1)
                                   as? BipedVectorEnvironment)
            env.staggersFirstEpisodes = false
            return env
        }
    }

    @Test func resetFromAReferenceFrameReproducesThatFrame() throws {
        let reference = try Self.walkingReference()
        let setting = try ReferenceInitialisation(probability: 1).filled(motion: reference, frameCount: 4)
        let frames = try #require(setting.frames)
        #expect(frames.count == 4)
        #expect(frames.contains { frame in frame.positions.contains { abs($0) > 0.1 } }, "the cycle should swing a hip")
        #expect(frames.allSatisfy { abs($0.rootVelocity[0]) > 0.5 }, "the root moves forward at 1.2 m/s")

        let humanoid = try Humanoid()
        var configuration = humanoid.environment
        configuration.referenceStride = try ReferenceStride(motion: reference)
        configuration.referenceInitialisation = setting
        configuration.resetNoise.yaw = 0
        let env = try humanoid.make(configuration)
        let start = try #require(env.instance(0).settings.referenceStart)
        var swung = false
        for seed in UInt64(1)...12 {
            env.reset(seed: seed, into: StepBuffers(environmentCount: 1, observationCount: env.observationCount))
            let data = env.instance(0).data
            let positions = start.positionAddresses.map { data.qpos[$0] }
            let velocities = start.velocityAddresses.map { data.qvel[$0] }
            let match = frames.first { frame in
                zip(frame.positions, positions).allSatisfy { abs($0 - $1) < 1e-9 }
                    && zip(frame.velocities, velocities).allSatisfy { abs($0 - $1) < 1e-9 }
            }
            let frame = try #require(match, "seed \(seed): the reset state is not one of the reference frames")
            let a = env.instance(0).topology.freeQposAddress + 3
            #expect(zip(frame.rootRotation, (0..<4).map { data.qpos[a + $0] }).allSatisfy { abs($0 - $1) < 1e-9 })
            let dof = env.instance(0).topology.freeDofAddress
            #expect(abs(data.qvel[dof] - frame.rootVelocity[0]) < 1e-9)
            swung = swung || positions.contains { abs($0) > 0.1 }
        }
        #expect(swung)
    }

    @Test func probabilityZeroStepsExactlyAsWithoutIt() throws {
        let reference = try Self.walkingReference()
        let humanoid = try Humanoid()
        var without = humanoid.environment
        without.referenceStride = try ReferenceStride(motion: reference)
        var zero = without
        zero.referenceInitialisation = try ReferenceInitialisation(probability: 0).filled(motion: reference)
        var always = without
        always.referenceInitialisation = try ReferenceInitialisation(probability: 1).filled(motion: reference)

        func trace(_ configuration: BipedEnvironmentConfiguration) throws -> [Float] {
            let env = try humanoid.make(configuration, count: 2)
            let buffers = StepBuffers(environmentCount: 2, observationCount: env.observationCount)
            env.reset(seed: 11, into: buffers)
            var generator = SeededGenerator(seed: 5)
            var result = buffers.observations
            for _ in 0..<40 {
                let actions = (0..<(2 * env.actionCount)).map { _ in Float.random(in: -1...1, using: &generator) }
                env.step(actions: actions, into: buffers)
                result += buffers.observations + buffers.rewards
            }
            return result
        }
        let plain = try trace(without)
        #expect(try trace(zero) == plain)
        #expect(try trace(always) != plain)
    }

    @Test func evaluationAndExportRemoveIt() throws {
        var configuration = BipedEnvironmentConfiguration()
        configuration.referenceInitialisation = ReferenceInitialisation(probability: 0.5)
        #expect(configuration.withoutPerturbations().referenceInitialisation == nil)
    }

    @Test func validationNeedsTheStrideAndTheFrames() throws {
        let reference = try Self.walkingReference()
        let filled = try ReferenceInitialisation(probability: 0.5).filled(motion: reference)
        var configuration = BipedEnvironmentConfiguration()
        configuration.referenceInitialisation = filled
        #expect(throws: BipedError.self) { try configuration.validate() }
        configuration.referenceStride = try ReferenceStride(motion: reference)
        try configuration.validate()
        configuration.referenceInitialisation = ReferenceInitialisation(probability: 0.5)
        #expect(throws: BipedError.self) { try configuration.validate() }
        configuration.referenceInitialisation = ReferenceInitialisation(probability: 1.5)
        #expect(throws: BipedError.self) { try configuration.validate() }
        var off = BipedEnvironmentConfiguration()
        off.referenceInitialisation = ReferenceInitialisation(probability: 0)
        try off.validate()
    }

    @Test func configurationsWithoutTheFieldStillDecodeAndFramesRoundTrip() throws {
        let plain = try JSONEncoder().encode(BipedEnvironmentConfiguration())
        var object = try #require(try JSONSerialization.jsonObject(with: plain) as? [String: Any])
        #expect(object["referenceInitialisation"] == nil)
        object["referenceInitialisation"] = nil
        let old = try JSONDecoder().decode(BipedEnvironmentConfiguration.self,
                                           from: JSONSerialization.data(withJSONObject: object))
        #expect(old.referenceInitialisation == nil)

        var configuration = BipedEnvironmentConfiguration()
        configuration.referenceInitialisation = try ReferenceInitialisation(probability: 0.5)
            .filled(motion: Self.walkingReference(), frameCount: 3)
        let decoded = try JSONDecoder().decode(BipedEnvironmentConfiguration.self, from: JSONEncoder().encode(configuration))
        #expect(decoded.referenceInitialisation == configuration.referenceInitialisation)
    }
}
