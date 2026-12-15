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
