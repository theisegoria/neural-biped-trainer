import Foundation
import Testing
import simd
@testable import NeuralBipedStudio

@Suite struct StageSkinShadingTests {
    /// A square sheet of `n` × `n` vertices at height zero, with its middle pushed down into a pit.
    private func sheet(n: Int = 21, pit: Float) -> (positions: [SIMD3<Float>], indices: [UInt32]) {
        var positions: [SIMD3<Float>] = [], indices: [UInt32] = []
        for z in 0..<n {
            for x in 0..<n {
                let p = SIMD2(Float(x), Float(z)) / Float(n - 1) - SIMD2(0.5, 0.5)
                positions.append(SIMD3(p.x * 0.4, simd_length(p) < 0.12 ? -pit : 0, p.y * 0.4))
            }
        }
        for z in 0..<(n - 1) {
            for x in 0..<(n - 1) {
                let a = UInt32(z * n + x), b = a + 1, c = a + UInt32(n), d = c + 1
                indices += [a, c, b, b, c, d]   // facing +y
            }
        }
        return (positions, indices)
    }

    @Test func aFlatSheetIsOpenAndAPitIsNot() {
        let flat = sheet(pit: 0)
        #expect(StageOcclusion.openness(positions: flat.positions, indices: flat.indices).allSatisfy { $0 > 0.99 })
        let dented = sheet(pit: 0.06)
        let openness = StageOcclusion.openness(positions: dented.positions, indices: dented.indices)
        let middle = 10 * 21 + 10, corner = 0
        #expect(openness[middle] < 0.8)
        #expect(openness[corner] > 0.95)
        #expect(openness.allSatisfy { $0 >= 0 && $0 <= 1 })
    }

    @Test func theLookupPaintsClayAndEyes() {
        let open = StageSkinShading.sample(u: 1, v: StageSkinShading.skinRow)
        let crease = StageSkinShading.sample(u: 0.05, v: StageSkinShading.skinRow)
        #expect(simd_reduce_max(abs(open.color - StagePalette.skin)) < 0.01)
        #expect(crease.color.x < open.color.x * 0.6)
        #expect(crease.specular == 0 && open.specular > 0.2)
        // An eyeball: dark pupil, grey iris, light white.
        let v = StageSkinShading.eyeRows.upperBound
        func grey(_ degrees: Float) -> Float { StageSkinShading.sample(u: degrees / 90, v: v).color.x }
        #expect(grey(2) < 0.1)
        #expect(grey(20) > 0.25 && grey(20) < 0.45)
        #expect(grey(60) > 0.8)
        let eye = StageSkinShading.eye(angle: .pi / 4, openness: 1)
        #expect(abs(eye.x - 0.5) < 1e-6 && eye.y == v)
    }

    @Test(arguments: [StageBodyStyle.male, .female])
    func theBundledBodiesHaveRoundEyesAndStoredShading(style: StageBodyStyle) throws {
        let asset = try #require(StageBodyAsset.bundled(style))
        #expect(asset.eyes.count == 2)
        #expect(asset.openness.count == asset.positions.count)
        for eye in asset.eyes {
            #expect(eye.radius > 0.008 && eye.radius < 0.016)
            for i in eye.vertices { #expect(abs(simd_length(asset.positions[i] - eye.center) - eye.radius) < 1e-4) }
        }
        // The stored file is what the stage read; without it every launch would measure the mesh again.
        let folder = try #require(StageBodyAsset.bundledDirectory)
        let stored = try Data(contentsOf: folder.appendingPathComponent("\(style.rawValue).nbsshade"))
        #expect(StageBodyAsset.openness(from: stored, count: asset.positions.count) == asset.openness)
        #expect(StageBodyAsset.openness(from: stored.dropLast(), count: asset.positions.count) == nil)
        // Most of a body is open; its creases are not.
        let sorted = asset.openness.sorted()
        #expect(sorted[sorted.count / 2] > 0.8)
        #expect(sorted[sorted.count / 100] < 0.4)
    }
}
