import Foundation
import Testing
@testable import NeuralBipedKit

extension FormatsTests {
    @Suite struct TensorArchiveTests {
        struct Header: Codable, Equatable {
            var run: String
            var step: Int
            var seeds: [UInt64]
            var nested: [String: Double]
        }

        static let header = Header(run: "walk-001", step: 1234, seeds: [7, 0xFFFF_FFFF_FFFF], nested: ["z": 1.5, "a": -2])

        static func sample() throws -> TensorArchive {
            var a = try TensorArchive(header: header)
            a.attributes = ["note": "sample", "activation": "elu"]
            try a.set("weights", floats: (0..<15).map { Float($0) * 0.25 - 1 }, shape: [3, 5])
            try a.set("adam.step", ints: [42, -1, Int64.max], shape: [3])
            try a.set("count", doubles: [1e300, -0.0, .pi])
            try a.set("scalar", floats: [3], shape: [])
            try a.set("empty", floats: [], shape: [0, 4])
            return a
        }

        @Test func roundTripsEveryTypeAndTheHeader() throws {
            let a = try Self.sample()
            let b = try TensorArchive(data: try a.encoded())
            #expect(b == a)
            #expect(try b.header(as: Header.self) == Self.header)
            #expect(try b.floats("weights", shape: [3, 5]) == (0..<15).map { Float($0) * 0.25 - 1 })
            #expect(try b.ints("adam.step") == [42, -1, Int64.max])
            #expect(try b.doubles("count").map(\.bitPattern) == [1e300, -0.0, Double.pi].map(\.bitPattern))
            #expect(try b.tensor("scalar").shape == [])
            #expect(try b.tensor("empty").shape == [0, 4])
            #expect(try b.attribute("activation") == "elu")
        }

        @Test func sameContentsGiveIdenticalBytesWhateverTheInsertionOrder() throws {
            let a = try Self.sample()
            var b = try TensorArchive(header: Self.header)
            try b.set("empty", floats: [], shape: [0, 4])
            try b.set("scalar", floats: [3], shape: [])
            try b.set("count", doubles: [1e300, -0.0, .pi])
            try b.set("adam.step", ints: [42, -1, Int64.max], shape: [3])
            try b.set("weights", floats: (0..<15).map { Float($0) * 0.25 - 1 }, shape: [3, 5])
            b.attributes = ["activation": "elu", "note": "sample"]
            #expect(try a.encoded() == b.encoded())

            let dir = try FormatsTestSupport.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: dir) }
            let first = dir.appendingPathComponent("a.nbpolicy"), second = dir.appendingPathComponent("b.nbpolicy")
            try a.write(to: first)
            try b.write(to: second)
            #expect(try Data(contentsOf: first) == Data(contentsOf: second))
            #expect(try TensorArchive(contentsOf: first) == a)
            // No temporary files are left behind by the atomic write.
            #expect(try FileManager.default.contentsOfDirectory(atPath: dir.path).sorted() == ["a.nbpolicy", "b.nbpolicy"])
        }

        @Test func goldenBytes() throws {
            try Goldens.check(Goldens.hex([UInt8](try Self.sample().encoded())), against: "formats_tensor_archive.golden.hex")
        }

        @Test func everyTensorIsSixteenByteAligned() throws {
            let a = try Self.sample()
            let data = try a.encoded()
            let bytes = [UInt8](data)
            let tableLength = Int(bytes[8..<16].reversed().reduce(UInt64(0)) { $0 << 8 | UInt64($1) })
            let table = try JSONDecoder().decode(TensorArchive.Table.self, from: data[32..<(32 + tableLength)])
            let headerLength = Int(bytes[16..<24].reversed().reduce(UInt64(0)) { $0 << 8 | UInt64($1) })
            let headerEnd = 32 + tableLength + headerLength
            let dataStart = headerEnd + TensorArchive.padding(headerEnd)
            #expect(dataStart % 16 == 0)
            #expect(table.tensors.map(\.name) == ["adam.step", "count", "empty", "scalar", "weights"])
            for entry in table.tensors {
                #expect((dataStart + entry.offset) % 16 == 0)
            }
            // The weights sit where the table says, as raw little-endian floats.
            let w = try #require(table.tensors.first { $0.name == "weights" })
            let raw = data[(dataStart + w.offset)..<(dataStart + w.offset + w.bytes)]
            #expect(ProtobufMessage.littleEndianFloats(Data(raw)) == (try a.floats("weights")))
        }

        @Test func rejectsTruncation() throws {
            let data = try Self.sample().encoded()
            for cut in [0, 1, 3, 4, 20, 31, 32, 100, data.count / 2, data.count - 8, data.count - 1] {
                #expect(throws: TensorArchive.Errors.truncated) {
                    try TensorArchive(data: data.prefix(cut))
                }
            }
        }

        @Test func rejectsTrailingBytes() throws {
            var data = try Self.sample().encoded()
            data.append(0)
            #expect(throws: TensorArchive.Errors.trailingBytes) { try TensorArchive(data: data) }
        }

        @Test func rejectsAnyFlippedByteWithTheChecksum() throws {
            let data = try Self.sample().encoded()
            // Past the fixed prefix (whose fields have their own checks), every byte is covered by the checksum.
            for index in stride(from: 32, to: data.count, by: 7) {
                var bad = data
                bad[index] ^= 0x40
                #expect(throws: TensorArchive.Errors.badChecksum) { try TensorArchive(data: bad) }
            }
        }

        @Test func rejectsUnknownVersionAndForeignFiles() throws {
            var data = try Self.sample().encoded()
            data[4] = 2
            #expect(throws: TensorArchive.Errors.unknownVersion(2)) { try TensorArchive(data: data) }
            #expect(throws: TensorArchive.Errors.notAnArchive) { try TensorArchive(data: Data("{\"json\": true}".utf8)) }
        }

        @Test func reportsMissingTensorsShapeAndTypeMismatches() throws {
            let a = try Self.sample()
            #expect(throws: TensorArchive.Errors.missingTensor("nope")) { try a.floats("nope") }
            #expect(throws: TensorArchive.Errors.shapeMismatch("weights", expected: [5, 3], found: [3, 5])) {
                try a.floats("weights", shape: [5, 3])
            }
            #expect(throws: TensorArchive.Errors.typeMismatch("count", expected: .float32, found: .float64)) { try a.floats("count") }
            #expect(throws: TensorArchive.Errors.missingAttribute("x")) { try a.attribute("x") }
            var b = a
            #expect(throws: BipedError.self) { try b.set("bad", floats: [1, 2, 3], shape: [2, 2]) }
        }

        @Test func storesAndLoadsPoliciesUnderAPrefix() throws {
            let policy = FormatsTestSupport.policy(observations: 9, hidden: [12, 7], actions: 4, activation: .elu, seed: 77)
            let critic = MLPWeights(layers: [DenseLayer(inputCount: 9, outputCount: 1, weights: .init(repeating: 0.5, count: 9), biases: [2])],
                                    hiddenActivation: .tanh, outputActivation: .identity)
            var a = try TensorArchive(header: ["kind": "checkpoint"])
            try a.store(policy, prefix: "actor")
            try a.store(critic, prefix: "critic")
            try a.store(NormalizerState.identity(count: 1, clip: 3), prefix: "returns")
            let b = try TensorArchive(data: try a.encoded())
            #expect(try b.loadPolicy(prefix: "actor") == policy)
            #expect(try b.loadMLP(prefix: "critic") == critic)
            #expect(try b.loadNormalizer(prefix: "returns") == NormalizerState.identity(count: 1, clip: 3))
            #expect(try b.tensor("actor.actor.layer1.weight").shape == [7, 12])

            var broken = b
            try broken.set("actor.actor.layer1.weight", floats: .init(repeating: 0, count: 7 * 11), shape: [7, 11])
            #expect(throws: TensorArchive.Errors.shapeMismatch("actor.actor.layer1.weight", expected: [7, 12], found: [7, 11])) {
                try broken.loadPolicy(prefix: "actor")
            }
            #expect(throws: TensorArchive.Errors.missingAttribute("value.layers")) { try b.loadMLP(prefix: "value") }
        }
    }
}
