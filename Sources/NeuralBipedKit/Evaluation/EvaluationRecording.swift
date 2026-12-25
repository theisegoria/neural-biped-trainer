import CMuJoCo
import CryptoKit
import Darwin
import Foundation

/// Where each scenario's recorded episode lies in a recording file.
public struct RecordingIndex: Codable, Sendable, Equatable {
    public struct Segment: Codable, Sendable, Equatable {
        public var scenario: String
        /// Index of the segment's first `FramePacket` (0 is the first packet after the header).
        public var firstPacket: Int
        public var packetCount: Int
        public var terrain: BipedEnvironmentConfiguration.Terrain?
        public var evaluationSeed: UInt64?
        public var episode: Int?
    }

    public var path: String
    public var segments: [Segment]

    /// Optional for legacy, demo and live recordings. The segment seed identifies
    /// one scenario. The evaluation seed here identifies the entire suite.
    public struct Evidence: Codable, Sendable, Equatable {
        public var role, engine, body, characterSHA256, sourceSHA256: String
        public var checkpointSHA256, reportSHA256, recordingSHA256: String?
        public var trainingSeed, evaluationSeed, layoutSeed: UInt64?
    }
    public var evidence: Evidence?

    static func digest(_ bytes: Data) -> String {
        SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
    }

    public func validateSource(_ data: Data) throws {
        if let expected = evidence?.recordingSHA256, Self.digest(data) != expected {
            throw BipedError("The recording and its index describe different frames. Reopen the matching pair.")
        }
    }

    /// The two hashes cover different files. A correctly indexed recording
    /// alone cannot establish that its contact labels belong to those poses.
    public func matchesReference(_ source: Data, recording: Data) -> Bool {
        guard let evidence, evidence.role == "reference", evidence.engine == "kinematic",
              let expected = evidence.recordingSHA256 else { return false }
        return evidence.sourceSHA256 == Self.digest(source) && expected == Self.digest(recording)
    }
}

/// Evaluation writes several files, including an index whose name the user never selects.
/// Only replace a previous output of the same kind or an empty placeholder.
enum EvaluationOutput {
    case recording, index, report

    static func validateRecording(at file: URL) throws {
        // Legacy Motion imports have no evidence field, or no index at all.
        // The sibling reference reserves only the canonical replay filename.
        let folder = file.deletingLastPathComponent()
        let name = file.lastPathComponent
        if name.caseInsensitiveCompare(RunLayout.recording) == .orderedSame {
            let volume = try? folder.resourceValues(forKeys: [.volumeSupportsCaseSensitiveNamesKey])
            if name == RunLayout.recording || volume?.volumeSupportsCaseSensitiveNames != true,
               try existingSize(at: folder.appendingPathComponent("reference.nbref")) != nil {
                throw BipedError("The recording belongs to a motion reference.",
                                 recovery: "Choose a different recording filename or folder.")
            }
        }
        let frames = try recording.validate(file)
        try index.validate(file.appendingPathExtension("index.json"), frames: frames)
    }

    static func existingSize(at file: URL) throws -> Int64? {
        var info = stat()
        if lstat(file.path, &info) != 0 {
            if errno == ENOENT { return nil }
            throw BipedError("Could not inspect the evaluation destination \(file.path).")
        }
        guard info.st_mode & S_IFMT == S_IFREG, info.st_nlink == 1 else {
            throw BipedError("Choose a regular file for evaluation. \(file.path) is a folder, link or special file.")
        }
        return info.st_size
    }

    @discardableResult
    func validate(_ file: URL, frames: Data? = nil) throws -> Data? {
        guard let size = try Self.existingSize(at: file), size > 0 else { return nil }
        let conflict = BipedError("Evaluation would replace another file at \(file.path).",
                                  recovery: "Choose a new path or move the existing file first.")
        guard let bytes = try? Data(contentsOf: file, options: .mappedIfSafe) else { throw conflict }
        switch self {
        case .recording:
            var reader = FrameFileReader(bytes)
            guard let first = try? reader.next(), (try? FrameHeader(decoding: first)) != nil else { throw conflict }
        case .index:
            // Validate the adjacent file already inspected above. The absolute
            // path stored in an index can predate a library move or restore.
            guard let frames,
                  let previous = try? FormatsJSON.decoder().decode(RecordingIndex.self, from: bytes),
                  previous.evidence?.role != "reference" else { throw conflict }
            try previous.validateSource(frames)
        case .report:
            guard (try? FormatsJSON.decoder().decode(EvaluationReport.self, from: bytes)) != nil else { throw conflict }
        }
        return bytes
    }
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

    let episode: Int
    init(url: URL, episode: Int = 0) { self.url = url; self.episode = episode }

    /// Writes the header from the first model seen.
    func prepare(model: MuJoCoModel) throws {
        guard !hasHeader else { return }
        try FrameStream.append(Self.header(model: model).encoded(), to: &bytes)
        hasHeader = true
    }

    func beginSegment(_ scenario: String, terrain: BipedEnvironmentConfiguration.Terrain? = nil, seed: UInt64? = nil) {
        segments.append(.init(scenario: scenario, firstPacket: packets, packetCount: 0, terrain: terrain, evaluationSeed: seed, episode: seed == nil ? nil : episode))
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
    func finish(evidence: RecordingIndex.Evidence? = nil, report: EvaluationReport? = nil) throws -> RecordingIndex {
        let data = Data(bytes)
        var index = RecordingIndex(path: url.path, segments: segments, evidence: evidence)
        if evidence != nil {
            index.evidence?.recordingSHA256 = RecordingIndex.digest(data)
            if let report {
                // Match the actual bytes published by FormatsJSON.write.
                var output = try FormatsJSON.prettyEncoder().encode(report)
                output.append(0x0A)
                index.evidence?.reportSHA256 = RecordingIndex.digest(output)
            }
        }
        do {
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            guard let lock = ExportRequestLock(folder: url.deletingLastPathComponent(), wait: true) else {
                throw BipedError("Could not reserve the recording folder.")
            }
            defer { withExtendedLifetime(lock) {} }
            // A long evaluation can finish after another writer has populated the output paths.
            if report != nil { try EvaluationOutput.validateRecording(at: url) }
            let sidecar = url.appendingPathExtension("index.json")
            // Invalidate the old labels before replacing the frames. Never recursively
            // remove a folder, even if the path changed after the initial checks.
            if try EvaluationOutput.existingSize(at: sidecar) != nil, unlink(sidecar.path) != 0 {
                throw BipedError("Could not invalidate the previous recording index.")
            }
            try data.write(to: url, options: .atomic)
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
        var reader = FrameFileReader(try Data(contentsOf: url, options: .mappedIfSafe))
        guard let first = try reader.next() else { throw BipedError("The recording \(url.lastPathComponent) is empty.") }
        let header = try FrameHeader(decoding: first)
        var packets: [FramePacket] = []
        while let next = try reader.next() { packets.append(try FramePacket(decoding: next)) }
        guard reader.bufferedByteCount == 0 else { throw BipedError("The recording \(url.lastPathComponent) is truncated.") }
        return (header, packets)
    }
}
