import Foundation
import Testing
@testable import NeuralBipedKit

extension FormatsTests {
    @Suite struct FramePacketTests {
        static let header = FrameHeader(
            bodyNames: ["pelvis", "thigh_l"], rewardTermNames: ["upright", "velocity"], commandCount: 3,
            shapes: [.init(bodyIndex: 0, kind: .box, size: SIMD3(0.1, 0.15, 0.08)),
                     .init(bodyIndex: 1, kind: .capsule, size: SIMD3(0.05, 0.2, 0), position: SIMD3(0, 0, -0.2),
                           orientation: SIMD4(0.5, 0.5, 0.5, 0.5))])

        static let frame = FramePacket(step: 0x0102_0304_0506_0708, time: 1.25, centerOfMass: SIMD3(0.5, -0.25, 0.875),
                                       bodyPositions: [0, 0, 1, 0.1, 0, 0.6],
                                       bodyOrientations: [1, 0, 0, 0, 0.5, 0.5, 0.5, 0.5],
                                       contacts: [0.1, 0.05, 0, 400.5],
                                       command: [1, 0, -0.5], rewardTerms: [0.75, -2])

        @Test func frameGoldenBytes() throws {
            let bytes = try Self.frame.encoded()
            #expect(bytes.count == FramePacket.byteCount(bodies: 2, contacts: 1, commands: 3, rewardTerms: 2))
            #expect(bytes.count == 44 + 56 + 16 + 20)
            // Hand-checked fields, independent of the golden file.
            #expect(Array(bytes[0..<4]) == [0x46, 1, 0, 0])
            #expect(Array(bytes[4..<16]) == [2, 0, 0, 0, 1, 0, 0, 0, 3, 0, 2, 0])
            #expect(Array(bytes[16..<24]) == [8, 7, 6, 5, 4, 3, 2, 1])
            #expect(Array(bytes[24..<32]) == [0, 0, 0, 0, 0, 0, 0xF4, 0x3F])   // 1.25 as a little-endian double
            #expect(Array(bytes[44..<56]) == [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x80, 0x3F])   // body 0 at (0, 0, 1)
            try Goldens.check(Goldens.hex(bytes), against: "formats_frame_packet.golden.hex")
        }

        @Test func headerGoldenBytes() throws {
            let bytes = try Self.header.encoded()
            #expect(Array(bytes[0..<20]) == [0x48, 1, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 2, 0, 0, 0])
            #expect(Array(bytes[20..<28]) == [6, 0] + Array("pelvis".utf8))
            #expect(bytes.count == 20 + (2 + 6) + (2 + 7) + (2 + 7) + (2 + 8) + 2 * 48)
            try Goldens.check(Goldens.hex(bytes), against: "formats_frame_header.golden.hex")
        }

        @Test func roundTrips() throws {
            #expect(try FramePacket(decoding: try Self.frame.encoded()) == Self.frame)
            #expect(try FrameHeader(decoding: try Self.header.encoded()) == Self.header)
            #expect(FramePacketKind.of(try Self.frame.encoded()) == .frame)
            #expect(FramePacketKind.of(try Self.header.encoded()) == .header)
            let empty = FramePacket()
            #expect(try FramePacket(decoding: try empty.encoded()) == empty)
        }

        @Test func decodeReusesStorage() throws {
            var big = Self.frame
            big.bodyPositions = .init(repeating: 0.5, count: 3 * 60)
            big.bodyOrientations = .init(repeating: 0.5, count: 4 * 60)
            var reusable = try FramePacket(decoding: try big.encoded())
            let positionCapacity = reusable.bodyPositions.capacity
            let bytes = try Self.frame.encoded()
            try reusable.decode(bytes)
            #expect(reusable == Self.frame)
            #expect(reusable.bodyPositions.capacity == positionCapacity)
            // Encoding into a reused buffer keeps its storage too.
            var out = [UInt8](repeating: 0, count: 4096)
            let capacity = out.capacity
            try Self.frame.encode(into: &out)
            #expect(out == bytes && out.capacity == capacity)
        }

        @Test func rejectsTruncatedAndOversizedPackets() throws {
            let bytes = try Self.frame.encoded()
            for cut in [0, 1, 3, 15, 43, 44, bytes.count - 1] {
                #expect(throws: FrameWireErrors.truncated) { try FramePacket(decoding: Array(bytes.prefix(cut))) }
            }
            #expect(throws: FrameWireErrors.oversized) { try FramePacket(decoding: bytes + [0]) }

            let header = try Self.header.encoded()
            for cut in [1, 19, 20, 25, header.count - 1] {
                #expect(throws: FrameWireErrors.truncated) { try FrameHeader(decoding: Array(header.prefix(cut))) }
            }
            #expect(throws: FrameWireErrors.oversized) { try FrameHeader(decoding: header + [9]) }
        }

        @Test func rejectsWrongKindVersionAndAbsurdCounts() throws {
            var bytes = try Self.frame.encoded()
            #expect(throws: FrameWireErrors.wrongKind(0x46)) { try FrameHeader(decoding: bytes) }
            bytes[1] = 2
            #expect(throws: FrameWireErrors.unknownVersion(2)) { try FramePacket(decoding: bytes) }
            bytes[1] = 1
            bytes[4..<8] = [0xFF, 0xFF, 0xFF, 0x7F]
            #expect(throws: FrameWireErrors.limit("bodies", 0x7FFF_FFFF, FrameLimits.maxBodies)) { try FramePacket(decoding: bytes) }

            var header = try Self.header.encoded()
            header[16..<20] = [0x00, 0x01, 0x00, 0x00]   // 256 shapes, far more than the bytes hold
            #expect(throws: FrameWireErrors.truncated) { try FrameHeader(decoding: header) }
            var badShape = Self.header
            badShape.shapes[0].bodyIndex = 5
            #expect(throws: BipedError.self) { try badShape.encoded() }
        }

        @Test func streamReaderReassemblesPacketsFromAnyChunking() throws {
            let packets = [try Self.header.encoded(), try Self.frame.encoded(), [], try FramePacket(step: 9).encoded(), try Self.frame.encoded()]
            var stream: [UInt8] = []
            for p in packets { try FrameStream.append(p, to: &stream) }

            var g = SeededGenerator(seed: 99)
            for chunkLimit in [1, 2, 3, 7, 64, stream.count] {
                var reader = FrameStreamReader()
                var received: [[UInt8]] = []
                var offset = 0
                while offset < stream.count {
                    let size = min(Int.random(in: 1...chunkLimit, using: &g), stream.count - offset)
                    reader.append(stream[offset..<(offset + size)])
                    offset += size
                    while let p = try reader.next() { received.append(p) }
                }
                #expect(received == packets)
                #expect(reader.bufferedByteCount == 0)
            }
        }

        @Test func streamReaderRejectsAnAbsurdLength() throws {
            var reader = FrameStreamReader()
            reader.append([0xFF, 0xFF, 0xFF, 0xFF, 0])
            #expect(throws: BipedError.self) { try reader.next() }
            var partial = FrameStreamReader()
            partial.append(try FrameStream.framed([1, 2, 3]).prefix(5))
            #expect(try partial.next() == nil)
        }

        @Test func filePacketsMatchTheStreamAtEveryCut() throws {
            // The recording is a view into a larger buffer with a nonzero,
            // unaligned start. Exercise partial prefixes as well as partial poses.
            let prefix = 5
            var storage = [UInt8](repeating: 0xff, count: prefix)
            let packets = [try Self.header.encoded(), [], [0xab], try Self.frame.encoded()]
            for packet in packets { try FrameStream.append(packet, to: &storage) }
            let bytes = Data(storage)
            for end in prefix...bytes.endIndex {
                let chunk = bytes[prefix..<end]
                var file = FrameFileReader(chunk)
                var stream = FrameStreamReader()
                stream.append(chunk)
                var count = 0
                while let expected = try stream.next() {
                    let payload = try #require(try file.next())
                    #expect(payload.elementsEqual(expected))
                    count += 1
                }
                #expect(try file.next() == nil)
                #expect(file.bufferedByteCount == stream.bufferedByteCount)
                if end == bytes.endIndex { #expect(count == packets.count) }
            }
            var corrupt = FrameFileReader(Data([0, 0, 0, 0, 1, 0, 0, 1]))
            #expect(try corrupt.next() == Data())
            #expect(throws: BipedError.self) { try corrupt.next() }
            #expect(corrupt.bufferedByteCount == 4)
        }

        @Test func fileReadersStillRequireACompleteRecording() throws {
            let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            defer { try? FileManager.default.removeItem(at: url) }
            let complete = try DemoRecording.encoded(header: Self.header, packets: [Self.frame])
            try complete.write(to: url)
            #expect(try DemoRecording.read(url).1 == [Self.frame])
            #expect(try EvaluationRecorder.read(url).packets == [Self.frame])
            try complete.dropLast().write(to: url)
            #expect(throws: BipedError.self) { try DemoRecording.read(url) }
            #expect(throws: BipedError.self) { try EvaluationRecorder.read(url) }
        }
    }
}
