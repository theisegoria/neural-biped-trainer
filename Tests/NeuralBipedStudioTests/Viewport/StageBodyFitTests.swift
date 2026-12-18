import Foundation
@testable import NeuralBipedKit
import Testing
import simd
@testable import NeuralBipedStudio

/// The modelled bodies: reading the bundled files, and fitting them to the built-in characters. No rendering.
@Suite struct StageBodyFitTests {
    /// A built-in character as the app receives it from training: the header (world body first) and the standing
    /// pose of its initial configuration.
    private static func standing(_ name: String) throws -> (StageScenePlan, StagePose) {
        let builtIn = try #require(CharacterRegistry.builtIns.first { $0.name == name })
        let character = try builtIn.make([:])
        let model = try MuJoCoModel(xml: MJCFBuilder().build(character))
        let data = try MuJoCoData(model: model)
        data.forward()
        let header = BipedTrainingTask.header(character: character, model: model)
        let positions = data.bodyPositions.map(Float.init), orientations = data.bodyOrientations.map(Float.init)
        var pose = StagePose(bodyCount: header.bodyNames.count)
        for b in 0..<header.bodyNames.count {
            (pose.positions[b], pose.orientations[b]) = StageAxes.bodyPose(positions: positions, orientations: orientations, index: b)
        }
        return (StageScenePlan(header: header), pose)
    }

    @Test func bundledBodiesRead() throws {
        for style in [StageBodyStyle.male, .female] {
            let asset = try #require(StageBodyAsset.bundled(style))
            #expect(asset.positions.count > 10_000)
            #expect(asset.indices.count % 3 == 0)
            let top = asset.positions.map(\.y).max()!, bottom = asset.positions.map(\.y).min()!
            #expect(abs(bottom) < 0.01 && top > 1.5 && top < 1.8, "\(style): \(bottom)...\(top)")
            for i in 0..<asset.positions.count {
                let w = asset.weights[(i * 3)..<(i * 3 + 3)].reduce(0, +)
                #expect(abs(w - 1) < 0.02)
                if abs(w - 1) >= 0.02 { break }
            }
        }
        #expect(StageBodyAsset.bundled(.generated) == nil)
        #expect(StageBodyAsset(data: Data("NBSBODY1".utf8) + Data(count: 16)) == nil)
    }

    @Test(arguments: ["humanoid", "humanoid-realistic", "humanoid-minimal", "humanoid-fingered", "humanoid-heavy"],
          [StageBodyStyle.male, .mannequin])
    func fitsTheBuiltInCharacters(name: String, style: StageBodyStyle) throws {
        let (plan, pose) = try Self.standing(name)
        let skeleton = try #require(StageSkeleton(plan: plan, pose: pose), "\(name): no skeleton")
        let asset = try #require(StageBodyAsset.bundled(style))
        let skin = try #require(StageBodyFit.skin(asset: asset, plan: plan, skeleton: skeleton), "\(name): no fit")
        if style == .mannequin {
            #expect(skin.shade == asset.coatings)
            #expect(asset.coatings.count == skin.vertexCount)
            #expect(Set(asset.coatings.map(\.y)).count == 7)
            #expect(asset.weights.allSatisfy { $0 == 0 || $0 == 1 })
            #expect(StageSkinShading.coatings(Data(count: 12), count: 2) == nil)
        }
        // Posed as the character stands, the body is as tall as the character and stands on its soles.
        var buffer = [Float](repeating: 0, count: skin.vertexCount * 6)
        buffer.withUnsafeMutableBytes { skin.write(pose: pose, origin: .zero, into: $0) }
        var lo = SIMD3<Float>(repeating: .infinity), hi = SIMD3<Float>(repeating: -.infinity)
        for i in 0..<skin.vertexCount {
            let p = SIMD3(buffer[i * 6], buffer[i * 6 + 1], buffer[i * 6 + 2])
            lo = simd_min(lo, p); hi = simd_max(hi, p)
        }
        var shapeTop: Float = -.infinity, shapeBottom: Float = .infinity
        for s in plan.shapes {
            let b = StageSkin.volume(for: s, bodyPosition: pose.positions[s.bodyIndex],
                                     bodyOrientation: pose.orientations[s.bodyIndex], inset: 1).bounds
            shapeTop = max(shapeTop, b.hi.y); shapeBottom = min(shapeBottom, b.lo.y)
        }
        print("\(name): body \(lo.y)...\(hi.y), shapes \(shapeBottom)...\(shapeTop), \(skeleton.parent.compactMap { $0 }.count + 1) bodies")
        #expect(abs(lo.y - shapeBottom) < 0.03, "\(name): sole \(lo.y) against \(shapeBottom)")
        #expect(abs(hi.y - shapeTop) < 0.08, "\(name): top \(hi.y) against \(shapeTop)")
        #expect(hi.z - lo.z < 1.2, "\(name): width \(hi.z - lo.z)")
    }

    /// The reference humanoid faces along another axis (its left is along x), so which side is which cannot be read
    /// from it: it gets the generated body.
    @Test func theReferenceHumanoidGetsTheGeneratedBody() throws {
        let (plan, pose) = try Self.standing("reference-humanoid")
        let skeleton = try #require(StageSkeleton(plan: plan, pose: pose))
        let asset = try #require(StageBodyAsset.bundled(.male))
        #expect(StageBodyFit.skin(asset: asset, plan: plan, skeleton: skeleton) == nil)
        #expect(StageSkin.build(plan: plan, pose: pose, style: .male, cell: 0.03) != nil)
    }

    @Test func otherShapesGetTheGeneratedBody() throws {
        // Without arms the fit must refuse, and the generated body is used instead.
        let (plan, pose) = try Self.standing("humanoid")
        let armless = plan.bodyNames.enumerated().filter { $0.element.contains("arm") || $0.element.contains("hand") }.map(\.offset)
        var cut = plan
        cut.shapes.removeAll { armless.contains($0.bodyIndex) }
        let skeleton = try #require(StageSkeleton(plan: cut, pose: pose))
        let asset = try #require(StageBodyAsset.bundled(.male))
        #expect(StageBodyFit.skin(asset: asset, plan: cut, skeleton: skeleton) == nil)
        #expect(StageSkin.build(plan: cut, pose: pose, style: .male, cell: 0.03) != nil)
    }
}
