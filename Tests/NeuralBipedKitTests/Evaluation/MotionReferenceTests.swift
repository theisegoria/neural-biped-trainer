import Foundation
import Testing
@testable import NeuralBipedKit

@Suite struct MotionReferenceTests {
    private func document() -> [String:Any] {
        let joint = [0.0,0,0,0,0,0,1]
        let rest = Array(repeating:joint,count:7).flatMap { $0 }
        var next = rest
        next[2] = 0.2
        return ["schema":"neural-motion.reference/1","fps":60,"units":"m","up":"+Y","forward":"+Z",
                "names":["root","a","b","c","d","e","f"],"parents":[-1,0,1,2,0,4,5],
                "chains":["leftLeg":[1,2,3],"rightLeg":[4,5,6]],"rest":rest,
                "clipEndExclusive":[2,4],"poses":[rest,next,rest,next],"contacts":[1,2,1,2]]
    }

    @Test func replayAndClipBoundaries() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at:dir,withIntermediateDirectories:false)
        defer { try? FileManager.default.removeItem(at:dir) }
        let source = dir.appendingPathComponent("source.nbref"), target = dir.appendingPathComponent("output")
        try JSONSerialization.data(withJSONObject:document()).write(to:source)
        #expect(try ReferencePlayback.write(source:source,folder:target) == 4)
        let url = RunLayout.url(RunLayout.recording,in:target)
        let (header,samples) = try EvaluationRecorder.read(url)
        let body = try #require(header.bodyNames.firstIndex(of:"pelvis"))
        #expect(samples.map(\.time) == [0,1.0/60.0,0,1.0/60.0])
        #expect(abs(samples[1].bodyPositions[3*body] - samples[0].bodyPositions[3*body] - 0.2) < 1e-5)
        #expect(samples[0].bodyPositions == samples[2].bodyPositions)
        #expect(throws:(any Error).self) { try ReferencePlayback.write(source:source,folder:target) }
    }

    private func measurements(travel: [Double], hips: [Double], contacts: [Int], cuts: [Int]) throws
        -> [String: Double] {
        var doc = document()
        var rest = try #require(doc["rest"] as? [Double])
        for joint in [2,3,5,6] { rest[7*joint+1] = -0.5 } // One metre legs.
        doc["rest"] = rest
        doc["poses"] = travel.indices.map { i in
            var row = rest
            row[2] = travel[i]
            row[10] = sin(hips[i]/2)
            row[13] = cos(hips[i]/2)
            return row
        }
        doc["contacts"] = contacts
        doc["clipEndExclusive"] = cuts
        let source = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID()).nbref")
        try JSONSerialization.data(withJSONObject:doc).write(to:source, options:.withoutOverwriting)
        defer { try? FileManager.default.removeItem(at:source) }
        return try ReferencePlayback.measurements(source:source)
    }

    @Test func referenceMetricsCountTwoFrameTakesWithoutBridgingCuts() throws {
        let values = try measurements(travel:[0,0.125, 100, 50,50.25], hips:[0,0,0,0,0],
                                      contacts:[1,2,1,2,1], cuts:[2,3,5])
        let seconds = try #require(values["gait.measured.seconds"])
        let speed = try #require(values["gait.measured.speed"])
        #expect(abs(seconds - 2.0/60) < 1e-12)
        #expect(abs(speed - 0.375 / seconds / sqrt(9.81)) < 1e-10)
        #expect(values["gait.measured.leftStrides"] == 0 && values["gait.measured.rightStrides"] == 0)
        #expect(values["gait.measured.stepAsymmetry"] == nil)
    }

    @Test func referenceMetricsExcludeEarlyAndLateSwingFromAnkleLift() throws {
        // A straight one-metre leg lifts by 1 - cos(angle). The five-frame
        // swing starts at frame 3 and lands at 8, leaving only 5 and 6.
        let hips = [0.0, 0, 0, 0.01, 0.10, 0.40, 0.35, 0.15, 0, 0, 0]
        let values = try measurements(travel: Array(repeating: 0, count: hips.count), hips: hips,
                                      contacts: [1,1,1,0,0,0,0,0,1,1,1], cuts: [hips.count])
        let lift = try #require(values["gait.measured.ankleLift"])
        #expect(abs(lift - (1 - cos(0.35))) < 1e-6)
    }

    @Test func referenceMetricsUnwrapHipExcursionAcrossHalfTurns() throws {
        let hips = (0..<24).map { $0 < 12 ? Double.pi - 0.02 : -Double.pi + 0.02 }
        let contacts = (0..<24).map { (4...9).contains($0) || $0 >= 17 ? 1 : 0 }
        let values = try measurements(travel:Array(repeating:0,count:24), hips:hips, contacts:contacts, cuts:[24])
        #expect(values["gait.measured.leftStrides"] == 1)
        let angle = try #require(values["gait.measured.hipRange"])
        #expect(abs(angle - 0.04) < 1e-6)
    }

    @Test func rejectsInvalidInput() throws {
        let invalid: [String:Any] = ["schema":"unknown","parents":[-1,2,1,2,0,4,5],
            "chains":["leftLeg":[1,2,3],"rightLeg":[4,5,9]],"clipEndExclusive":[2,2,4],
            "contacts":[1,2,4,0],"rest":Array(repeating:0,count:49),"poses":[[0],[1],[2],[3]],"fps":30]
        for (key,value) in invalid {
            var data = document()
            data[key] = value
            let bytes = try JSONSerialization.data(withJSONObject:data)
            #expect(throws:(any Error).self) { try MotionReference.read(bytes) }
        }
    }
}

extension MotionReferenceTests {
    private enum Step {
        case walk, plantedRight, frozen(hip: Double), clippedHips(both: Bool), hyperextension
    }

    /// The moving step advances 1.2 m/s with double support at each right landing.
    private func reference(_ steps: [Step], separateTakes: Bool = false,
                           firstKnee: ((Int) -> Double)? = nil) throws -> Data {
        var doc = document()
        let rest = try #require(doc["rest"] as? [Double])
        var poses = [[Double]](), contacts = [Int](), ends = [Int]()
        for step in steps {
            for i in 0..<62 {
                var frame = rest
                let angle: Double
                let phase = sin(Double(i - 1) * .pi / 30)
                var right = (31...47).contains(i)
                switch step {
                case let .frozen(hip): angle = hip
                case let .clippedHips(both):
                    // Source rotations map to negative hip flexion. The target stops at −π/6.
                    angle = 0.8 + 0.1 * phase
                    if both {
                        frame[31] = sin((angle + 0.2) / 2)
                        frame[34] = cos((angle + 0.2) / 2)
                        // Retain knee motion to isolate loss of hip separation.
                        frame[17] = sin((0.2 + 0.1 * phase) / 2)
                        frame[20] = cos((0.2 + 0.1 * phase) / 2)
                    }
                case .hyperextension:
                    angle = 0.35
                    // In range on Standard, entirely clipped to zero on Realistic.
                    frame[17] = sin((-0.03 + 0.01 * phase) / 2)
                    frame[20] = cos((-0.03 + 0.01 * phase) / 2)
                case .walk, .plantedRight:
                    angle = 0.35 * phase
                    frame[2] = 0.02 * Double(i)
                    if case .plantedRight = step { right = true }
                }
                frame[10] = sin(angle / 2)
                frame[13] = cos(angle / 2)
                if ends.isEmpty, let firstKnee {
                    let knee = firstKnee(i)
                    frame[17] = sin(knee / 2)
                    frame[20] = cos(knee / 2)
                }
                poses.append(frame)
                let left = (1...34).contains(i) || i == 61
                contacts.append((left ? 1 : 0) | (right ? 2 : 0))
            }
            ends.append(poses.count)
        }
        doc["poses"] = poses
        doc["contacts"] = contacts
        doc["clipEndExclusive"] = separateTakes ? ends : [poses.count]
        return try JSONSerialization.data(withJSONObject: doc)
    }

    @Test func referenceChecksBetweenGuidePhasesAndIntoTheNextLanding() throws {
        let starts = ReferenceInitialisation(probability: 1)
        let walk = try MotionReference.read(reference([.walk]))
        let guide = try ReferenceStride(motion: walk)
        let cleanStarts = try starts.filled(motion: walk)
        #expect(guide.samples.count == 16)
        // Guide frames 1 and 4 miss the step at 2, which is used by the default
        // 32-pose initialiser. The step from 60 into the next landing also counts.
        for spike in [3,61] {
            let jump: (Int) -> Double = { $0 == spike ? 1.3 : 0 }
            let bytes = try reference([.walk], firstKnee: jump)
            let review = try ReferencePlayback.Summary(data: bytes)
            #expect(review.stride == nil && review.strideFrames == nil)
            #expect(review.strideIssue?.contains("60 rad/s") == true)
            let invalid = try MotionReference.read(bytes)
            #expect(throws: BipedError.self) { try starts.filled(motion: invalid) }
            let combined = try reference([.walk,.walk], separateTakes: true, firstKnee: jump)
            let later = try ReferencePlayback.Summary(data: combined)
            #expect(later.strideFrames == 63..<123)
            #expect(later.stride == guide)
            let selected = try starts.filled(motion: MotionReference.read(combined))
            #expect(selected == cleanStarts)
        }
        // The short source arc across ±π maps to a 148° jump on Standard.
        let wrapped = try reference([.walk], firstKnee: { $0 < 3 ? 3.13 : -3.13 })
        let review = try ReferencePlayback.Summary(data: wrapped)
        #expect(review.stride == nil)
        #expect(review.strideIssue?.contains("Mapped hip or knee") == true)
    }

    @Test func referenceSkipsStaticLeadInForReviewDraftAndStartingPoses() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: dir) }
        let bytes = try reference([.frozen(hip: 0), .walk])
        let source = dir.appendingPathComponent("walk.nbref")
        let draft = dir.appendingPathComponent("draft")
        try bytes.write(to: source)
        let summary = try ReferencePlayback.Summary(source: source)
        #expect(summary.strideFrames == 63..<123)
        #expect(summary.strideIssue == nil)
        let clean = try MotionReference.read(reference([.walk]))
        let guide = try ReferenceStride(motion: clean)
        #expect(summary.stride == guide)
        let starts = ReferenceInitialisation(probability: 1)
        let expected = try starts.filled(motion: clean, frameCount: 4)
        #expect(try starts.filled(from: source, frameCount: 4) == expected)
        #expect(try ReferenceStride(from: source) == guide)
        try ReferencePlayback.writeDraft(summary, folder: draft, character: CharacterRegistry.defaultName)
        let config = try RunConfiguration.read(from: RunLayout.url(RunLayout.configuration, in: draft))
        #expect(config.environment.referenceStride == guide)
        #expect(try Data(contentsOf: source) == bytes)
    }

    @Test func reviewExplainsAnUnusableReference() throws {
        let source = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".nbref")
        try reference([.plantedRight]).write(to: source, options: .withoutOverwriting)
        defer { try? FileManager.default.removeItem(at: source) }
        let review = try ReferencePlayback.Summary(source: source)
        #expect(review.stride == nil && review.strideFrames == nil)
        #expect(review.strideIssue?.contains("left–right–left") == true)
        let error: any Error = BipedError("Cannot open the reference.", recovery: "Select a new file.")
        #expect(error.localizedDescription == "Cannot open the reference. Select a new file.")
    }

    @Test func referenceRequiresAnInterveningRightLanding() throws {
        let held = try MotionReference.read(reference([.plantedRight]))
        #expect(throws: BipedError.self) { try ReferenceStride(motion: held) }
        #expect(throws: BipedError.self) { try ReferenceInitialisation(probability: 1).filled(motion: held) }
        let walk = try MotionReference.read(reference([.walk]))
        #expect(try ReferenceStride(motion: walk).samples.count == 16)
    }

    @Test func referenceSkipsFrozenSplitStanceAcrossTakes() throws {
        let frozen = try MotionReference.read(reference([.frozen(hip: 0.35)]))
        #expect(throws: BipedError.self) { try ReferenceStride(motion: frozen) }
        let combined = try MotionReference.read(reference([.frozen(hip: 0.35), .walk], separateTakes: true))
        let walk = try MotionReference.read(reference([.walk]))
        let expected = try ReferenceStride(motion: walk)
        #expect(try ReferenceStride(motion: combined) == expected)
    }

    @Test func referenceSkipsStridesThatCollapseAtNativeJointLimits() throws {
        let walk = try MotionReference.read(reference([.walk]))
        let expected = try ReferenceStride(motion: walk)
        for step in [Step.clippedHips(both: false), .clippedHips(both: true), .hyperextension] {
            let unusable = try MotionReference.read(reference([step]))
            #expect(throws: BipedError.self) { try ReferenceStride(motion: unusable) }
            let later = try MotionReference.read(reference([step, .walk]))
            #expect(try ReferenceStride(motion: later) == expected)
            let starts = ReferenceInitialisation(probability: 1)
            let correct = try starts.filled(motion: walk, character: "humanoid-realistic", frameCount: 4)
            #expect(try starts.filled(motion: later, character: "humanoid-realistic", frameCount: 4) == correct)
        }
    }

    @Test func previouslySavedGuidesRetainOriginalValidationAndTracking() throws {
        let fixed = ReferenceStride.Sample(angles: SIMD4(-0.8, 0, 0, 0), speeds: .zero)
        let data = try JSONEncoder().encode(["samples": Array(repeating: fixed, count: 16)])
        let saved = try JSONDecoder().decode(ReferenceStride.self, from: data)
        try saved.validate()
        let model = try EvaluationCharacters.resolve("humanoid").makeModel()
        let mapped = try StrideTracking(stride: saved, model: model).stride
        #expect(mapped.samples.allSatisfy { abs($0.angles.x + .pi / 6) < 1e-12 && $0.speeds == .zero })
    }

    @Test func strideIsOptionalAndCannotSpanCuts() throws {
        var doc = document()
        let rest = try #require(doc["rest"] as? [Double])
        var frames = [[Double]]()
        for i in 0..<62 {
            var frame = rest
            let theta = 0.35 * sin(Double(i-1)*Double.pi/30)
            frame[10] = sin(theta/2)
            frame[13] = cos(theta/2)
            frames.append(frame)
        }
        doc["poses"] = frames
        doc["contacts"] = (0..<62).map { $0 == 1 || $0 == 61 ? 1 : ($0 == 31 ? 2 : 0) }
        doc["clipEndExclusive"] = [62]
        let guide = try ReferenceStride(motion:MotionReference.read(JSONSerialization.data(withJSONObject:doc)))
        let pose = guide.samples[4]
        #expect(guide.match(angles:pose.angles,speeds:pose.speeds) == 1)
        #expect(guide.match(angles:.zero,speeds:.zero) < 1)
        var settings = BipedEnvironmentConfiguration()
        settings.referenceStride = guide
        let saved = try JSONEncoder().encode(settings)
        #expect(try JSONDecoder().decode(BipedEnvironmentConfiguration.self,from:saved).referenceStride == guide)
        #expect(settings.withoutPerturbations().referenceStride == nil)
        doc["clipEndExclusive"] = [31,62]
        let cut = try MotionReference.read(JSONSerialization.data(withJSONObject:doc))
        #expect(throws:BipedError.self) { try ReferenceStride(motion:cut) }
    }
}
