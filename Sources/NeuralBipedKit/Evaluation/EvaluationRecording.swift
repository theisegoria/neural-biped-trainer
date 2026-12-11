import CMuJoCo
import Foundation

/// Where each scenario's recorded episode lies in a recording file.
public struct RecordingIndex: Codable, Sendable, Equatable {
    public struct Segment: Codable, Sendable, Equatable {
        public var scenario: String
        /// Index of the segment's first `FramePacket` (0 is the first packet after the header).
        public var firstPacket: Int
        public var packetCount: Int
    }

    public var path: String
    public var segments: [Segment]
}

/// Records one episode per scenario as a `FrameStream` file: a `FrameHeader` followed by `FramePacket`s, every one
/// length-prefixed. Packets carry a step counter that keeps rising across scenarios and the episode's own time, which
/// restarts at each scenario. Written once, at the end, atomically.
final class EvaluationRecorder {
    let url: URL
    private var bytes: [UInt8] = []
    private var packetScratch: [UInt8] = []
    private var packets = 0
    private var step: UInt64 = 0
    private var segments: [RecordingIndex.Segment] = []
    private var hasHeader = false
    private var contactForce = [Double](repeating: 0, count: 6)

    init(url: URL) { self.url = url }

    /// Writes the header from the first model seen.
    func prepare(model: MuJoCoModel) throws {
        guard !hasHeader else { return }
        try FrameStream.append(Self.header(model: model).encoded(), to: &bytes)
        hasHeader = true
    }

    func beginSegment(_ scenario: String) {
        segments.append(.init(scenario: scenario, firstPacket: packets, packetCount: 0))
    }

    /// Appends the current state of `environment`'s environment `index`, showing `command`.
    func record(_ environment: BipedVectorEnvironment, index: Int, command: SIMD3<Double>) throws {
        let instance = environment.instance(index)
        let frame = instance.viewerFrame()
        let data = instance.data
        let orientations = data.bodyOrientations
        var contacts: [Float] = []
        let contactList = data.contacts
        contacts.reserveCapacity(contactList.count * 4)
        contactForce.withUnsafeMutableBufferPointer { force in
            guard let base = force.baseAddress else { return }
            for (i, contact) in contactList.enumerated() {
                mj_contactForce(instance.model.pointer, data.pointer, Int32(i), base)
                contacts += [Float(contact.pos.0), Float(contact.pos.1), Float(contact.pos.2), Float(base[0])]
            }
        }
        let packet = FramePacket(
            step: step, time: frame.time, centerOfMass: frame.centerOfMass,
            bodyPositions: frame.bodyPositions.flatMap { [$0.x, $0.y, $0.z] },
            bodyOrientations: orientations.map { Float($0) },
            contacts: contacts, command: [Float(command.x), Float(command.y), Float(command.z)],
            rewardTerms: environment.rewardTerms(environment: index).map { Float($0) })
        try packet.encode(into: &packetScratch)
        try FrameStream.append(packetScratch, to: &bytes)
        step += 1
        packets += 1
        if !segments.isEmpty { segments[segments.count - 1].packetCount += 1 }
    }

    /// Writes the file and returns its index.
    func finish() throws -> RecordingIndex {
        let index = RecordingIndex(path: url.path, segments: segments)
        do {
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            guard let lock = ExportRequestLock(folder: url.deletingLastPathComponent(), wait: true) else {
                throw BipedError("Could not reserve the recording folder.")
            }
            defer { withExtendedLifetime(lock) {} }
            let sidecar = url.appendingPathExtension("index.json")
            if FileManager.default.fileExists(atPath: sidecar.path) { try FileManager.default.removeItem(at: sidecar) }
            try Data(bytes).write(to: url, options: .atomic)
            try FormatsJSON.write(index, to: sidecar)
        } catch {
            throw BipedError("Could not write the evaluation recording \(url.lastPathComponent): \(error.localizedDescription)",
                             recovery: "Check that the folder is writable.")
        }
        return index
    }

    /// Body names and the drawable geoms (capsules, boxes, spheres) of a compiled model.
    static func header(model: MuJoCoModel) -> FrameHeader {
        let m = model.pointer.pointee
        let names = (0..<model.bodyCount).map { model.name(of: .body, id: $0) ?? "body\($0)" }
        var shapes: [FrameHeader.Shape] = []
        for g in 0..<model.geomCount {
            let body = Int(m.geom_bodyid[g])
            guard body > 0 else { continue }
            let s = SIMD3(Float(m.geom_size[3 * g]), Float(m.geom_size[3 * g + 1]), Float(m.geom_size[3 * g + 2]))
            let kind: FrameHeader.Shape.Kind, size: SIMD3<Float>
            switch Int(m.geom_type[g]) {
            case Int(mjGEOM_CAPSULE.rawValue): (kind, size) = (.capsule, SIMD3(s.x, s.y, 0))
            case Int(mjGEOM_BOX.rawValue): (kind, size) = (.box, s)
            case Int(mjGEOM_SPHERE.rawValue): (kind, size) = (.sphere, SIMD3(s.x, 0, 0))
            default: continue
            }
            shapes.append(FrameHeader.Shape(
                bodyIndex: body, kind: kind, size: size,
                position: SIMD3(Float(m.geom_pos[3 * g]), Float(m.geom_pos[3 * g + 1]), Float(m.geom_pos[3 * g + 2])),
                orientation: SIMD4(Float(m.geom_quat[4 * g]), Float(m.geom_quat[4 * g + 1]), Float(m.geom_quat[4 * g + 2]),
                                   Float(m.geom_quat[4 * g + 3]))))
        }
        return FrameHeader(bodyNames: names, rewardTermNames: RewardTerm.allCases.map(\.rawValue), commandCount: 3,
                           shapes: shapes)
    }

    /// Reads a recording file back: its header and packets.
    static func read(_ url: URL) throws -> (header: FrameHeader, packets: [FramePacket]) {
        var reader = FrameStreamReader()
        reader.append(try Data(contentsOf: url))
        guard let first = try reader.next() else { throw BipedError("The recording \(url.lastPathComponent) is empty.") }
        let header = try FrameHeader(decoding: first)
        var packets: [FramePacket] = []
        while let next = try reader.next() { packets.append(try FramePacket(decoding: next)) }
        guard reader.bufferedByteCount == 0 else { throw BipedError("The recording \(url.lastPathComponent) is truncated.") }
        return (header, packets)
    }
}
