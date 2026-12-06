import CMuJoCo
import Foundation
import Synchronization
import Testing
@testable import NeuralBipedKit

@Suite struct PhysicsTests {
    static let pendulum = """
    <mujoco>
      <worldbody>
        <geom name="floor" type="plane" size="1 1 0.1"/>
        <body name="arm" pos="0 0 1">
          <joint name="hinge" type="hinge" axis="0 1 0"/>
          <geom name="bob" type="capsule" fromto="0 0 0 0.5 0 0" size="0.05" mass="1"/>
        </body>
      </worldbody>
      <actuator><position name="servo" joint="hinge" kp="10"/></actuator>
    </mujoco>
    """

    @Test func loadsFromFileAndString() throws {
        let file = try MuJoCoModel(contentsOf: Fixtures.url("canonical_humanoid.reference.xml"))
        #expect(file.actuatorCount == 97 && file.positionCount == 104)
        let string = try MuJoCoModel(xml: Self.pendulum)
        #expect(string.positionCount == 1 && string.actuatorCount == 1 && string.timestep > 0)
    }

    @Test func reportsMuJoCoErrors() {
        #expect {
            try MuJoCoModel(xml: "<mujoco><worldbody><body><joint type=\"nonsense\"/></body></worldbody></mujoco>")
        } throws: { error in
            (error as? BipedError)?.message.contains("MuJoCo") == true
        }
        #expect(throws: BipedError.self) { try MuJoCoModel(contentsOf: URL(fileURLWithPath: "/nonexistent/model.xml")) }
    }

    @Test func looksUpNamesAndCachesMisses() throws {
        let model = try MuJoCoModel(xml: Self.pendulum)
        let arm = try #require(model.id(of: .body, named: "arm"))
        #expect(model.name(of: .body, id: arm) == "arm")
        #expect(model.id(of: .joint, named: "hinge") == 0)
        #expect(model.id(of: .geom, named: "missing") == nil)
        #expect(model.id(of: .geom, named: "missing") == nil)
        #expect(throws: BipedError.self) { try model.requireID(of: .actuator, named: "missing") }
    }

    @Test func copiesAreIndependent() throws {
        let model = try MuJoCoModel(xml: Self.pendulum)
        let copy = try model.copy()
        copy.pointer.pointee.body_mass[1] = 5
        #expect(model.pointer.pointee.body_mass[1] == 1)
        #expect(copy.pointer.pointee.body_mass[1] == 5)
    }

    @Test func dataStepsAndExposesBuffersWithoutCopying() throws {
        let model = try MuJoCoModel(xml: Self.pendulum)
        let data = try MuJoCoData(model: model)
        data.ctrl[0] = 0.5
        for _ in 0..<200 { data.step() }
        #expect(data.time > 0.39)
        #expect(data.qpos[0] > 0.1)
        #expect(data.qpos.baseAddress == data.pointer.pointee.qpos)
        #expect(data.bodyPositions.count == 6 && data.bodyOrientations.count == 8)
        data.step1()
        data.step2()
        #expect(data.hasFiniteState && !data.hasInstabilityWarning)
        data.reset()
        #expect(data.time == 0 && data.qpos[0] == 0)
    }

    @Test func detectsInstabilityWarnings() throws {
        let model = try MuJoCoModel(xml: Self.pendulum)
        let data = try MuJoCoData(model: model)
        data.qvel[0] = .nan
        data.step()
        #expect(data.warningCount(.badVelocity) == 1)
        #expect(data.hasInstabilityWarning)
        #expect(data.hasFiniteState) // MuJoCo resets the state after a bad-state warning
        data.clearWarnings()
        #expect(!data.hasInstabilityWarning)
    }

    @Test func workerPoolRunsEveryIndexOnce() {
        final class Counter: ParallelJob {
            let hits = Mutex([Int](repeating: 0, count: 1000))
            func perform(index: Int) { hits.withLock { $0[index] += 1 } }
        }
        for threads in [1, 3, 8] {
            let pool = WorkerPool(threadCount: threads)
            let counter = Counter()
            for _ in 0..<20 { pool.run(counter, count: 1000) }
            #expect(counter.hits.withLock { $0.allSatisfy { $0 == 20 } })
        }
        #expect(ProcessorInfo.performanceCoreCount >= 1)
    }
}
