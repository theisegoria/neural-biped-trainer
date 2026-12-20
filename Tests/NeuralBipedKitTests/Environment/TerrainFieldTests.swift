import CMuJoCo
import Foundation
import Testing
@testable import NeuralBipedKit

/// NBU-17: the stage draws rough ground from `SimulationOptions.HeightField.surfaceHeights` at
/// `samplePosition(row:column:)`, so those must be where MuJoCo's surface is for the same seeded field.
struct TerrainFieldTests {
    @Test(arguments: zip([0.03, 0.2], [UInt64(1), 42]))
    func surfaceHeightsMatchThePhysics(amplitude: Double, seed: UInt64) throws {
        let humanoid = try #require(CharacterRegistry.builtIns.first { $0.name == "humanoid" })
        var environment = BipedEnvironmentConfiguration()
        environment.terrain = .init(amplitude: amplitude, seed: seed)
        let options = try environment.world(humanoid.simulation)
        let field = try #require(options.heightField)
        let heights = try #require(field.surfaceHeights)
        let model = try MuJoCoModel(xml: MJCFBuilder(options: options).build(humanoid.make([:])))
        let m = model.pointer.pointee
        try #require(m.nhfield == 1)
        #expect(Int(m.hfield_nrow[0]) == field.rows && Int(m.hfield_ncol[0]) == field.columns)
        #expect(m.hfield_size[0] == field.halfSize.x && m.hfield_size[1] == field.halfSize.y)
        #expect(m.hfield_size[2] == field.maxElevation)

        // Index for index, the heights MuJoCo stored (as floats).
        var worst = 0.0
        for i in heights.indices {
            worst = max(worst, abs(Double(m.hfield_data[i]) * m.hfield_size[2] - heights[i]))
        }
        #expect(worst < 1e-6)
        #expect(heights.max() == amplitude)

        // Where the surface is: a ray cast straight down onto a sample lands at its height. The samples are away from
        // the figure standing at the centre.
        let data = try MuJoCoData(model: model)
        mj_forward(model.pointer, data.pointer)
        let last = field.rows - 1
        for (row, column) in [(5, 10), (last - 4, 3), (50, 55), (2, field.columns - 3), (last - 1, 1), (1, field.columns - 2)] {
            let p = field.samplePosition(row: row, column: column)
            var from = [p.x, p.y, 2.0], down = [0.0, 0.0, -1.0]
            let distance = mj_ray(model.pointer, data.pointer, &from, &down, nil, true, -1, nil, nil)
            #expect(abs((2 - distance) - heights[row * field.columns + column]) < 1e-6, "sample (\(row), \(column))")
        }

        // The spawn patch at the field's centre is level, and sample positions run from minus to plus the half size.
        #expect(heights[(field.rows / 2) * field.columns + field.columns / 2] == 0)
        #expect(field.samplePosition(row: field.rows / 2, column: field.columns / 2) == .zero)
        #expect(field.samplePosition(row: 0, column: field.columns - 1) == SIMD2(field.halfSize.x, -field.halfSize.y))
    }

    @Test func theSameSeedGivesTheSameField() throws {
        let a = try BipedEnvironmentConfiguration.Terrain(amplitude: 0.05, seed: 9).field()
        let b = try BipedEnvironmentConfiguration.Terrain(amplitude: 0.05, seed: 9).field()
        let c = try BipedEnvironmentConfiguration.Terrain(amplitude: 0.05, seed: 10).field()
        #expect(a == b)
        #expect(a.elevation != c.elevation)
    }
}
