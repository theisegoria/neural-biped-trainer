import CMuJoCo
import Foundation

/// Kinds of named MuJoCo objects that can be looked up by name.
public enum MuJoCoObjectType: Sendable, Hashable {
    case body, joint, geom, site, actuator, sensor, keyframe

    var raw: Int32 {
        switch self {
        case .body: Int32(mjOBJ_BODY.rawValue)
        case .joint: Int32(mjOBJ_JOINT.rawValue)
        case .geom: Int32(mjOBJ_GEOM.rawValue)
        case .site: Int32(mjOBJ_SITE.rawValue)
        case .actuator: Int32(mjOBJ_ACTUATOR.rawValue)
        case .sensor: Int32(mjOBJ_SENSOR.rawValue)
        case .keyframe: Int32(mjOBJ_KEY.rawValue)
        }
    }
}

/// A compiled MuJoCo model (`mjModel`), freed when the wrapper is released.
///
/// Concurrency rule: a model and every `MuJoCoData` made from it belong to one thread at a time. MuJoCo itself
/// tolerates concurrent readers of a model, but this wrapper also allows writes (domain randomisation edits masses,
/// friction and gains in place), so the type is deliberately not `Sendable`: the compiler refuses to share it, and
/// code that moves a model to a worker thread must hand it over whole (as `BipedVectorEnvironment` does, one
/// model and one data per environment, each touched by exactly one worker per step). To give several threads the
/// same physics, `copy()` the model.
public final class MuJoCoModel {
    /// The underlying model. Valid for the wrapper's lifetime. Writing to it changes the physics of every data made
    /// from this model; keep such writes on the owning thread and between steps.
    public let pointer: UnsafeMutablePointer<mjModel>
    private var nameCache: [NameKey: Int] = [:]

    private struct NameKey: Hashable {
        var type: MuJoCoObjectType
        var name: String
    }

    private init(owning pointer: UnsafeMutablePointer<mjModel>) {
        self.pointer = pointer
    }

    deinit { mj_deleteModel(pointer) }

    /// Loads and compiles an MJCF file.
    public convenience init(contentsOf url: URL) throws {
        var error = [CChar](repeating: 0, count: 1024)
        guard let model = mj_loadXML(url.path, nil, &error, Int32(error.count)) else {
            throw BipedError("MuJoCo could not load \(url.lastPathComponent): \(Self.message(error)).",
                             recovery: "Check that the file exists and is valid MJCF.")
        }
        self.init(owning: model)
    }

    /// Parses and compiles MJCF given as a string. Assets referenced by relative path are resolved against the
    /// current directory, so self-contained MJCF works best here.
    public convenience init(xml: String) throws {
        var error = [CChar](repeating: 0, count: 1024)
        guard let spec = mj_parseXMLString(xml, nil, &error, Int32(error.count)) else {
            throw BipedError("MuJoCo could not parse the model: \(Self.message(error)).",
                             recovery: "Check the MJCF for syntax errors.")
        }
        defer { mj_deleteSpec(spec) }
        guard let model = mj_compile(spec, nil) else {
            let reason = mjs_getError(spec).map { String(cString: $0) } ?? "unknown error"
            throw BipedError("MuJoCo could not compile the model: \(reason).",
                             recovery: "Check the MJCF for inconsistent elements.")
        }
        self.init(owning: model)
    }

    /// An independent deep copy, for per-environment randomisation or for another thread.
    public func copy() throws -> MuJoCoModel {
        guard let duplicate = mj_copyModel(nil, pointer) else {
            throw BipedError("MuJoCo could not copy the model (out of memory).")
        }
        return MuJoCoModel(owning: duplicate)
    }

    private static func message(_ buffer: [CChar]) -> String {
        let text = String(decoding: buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
        return text.isEmpty ? "unknown error" : text
    }

    // MARK: Sizes

    public var positionCount: Int { Int(pointer.pointee.nq) }
    public var velocityCount: Int { Int(pointer.pointee.nv) }
    public var actuatorCount: Int { Int(pointer.pointee.nu) }
    public var bodyCount: Int { Int(pointer.pointee.nbody) }
    public var jointCount: Int { Int(pointer.pointee.njnt) }
    public var geomCount: Int { Int(pointer.pointee.ngeom) }
    public var sensorDataCount: Int { Int(pointer.pointee.nsensordata) }
    /// Physics time step in seconds.
    public var timestep: Double { pointer.pointee.opt.timestep }

    // MARK: Names

    /// The id of a named object, or nil if there is none. Lookups are cached; keep them out of the step path anyway.
    public func id(of type: MuJoCoObjectType, named name: String) -> Int? {
        let key = NameKey(type: type, name: name)
        if let cached = nameCache[key] { return cached >= 0 ? cached : nil }
        let id = Int(mj_name2id(pointer, type.raw, name))
        nameCache[key] = id
        return id >= 0 ? id : nil
    }

    /// The id of a named object, or an error naming what was missing.
    public func requireID(of type: MuJoCoObjectType, named name: String) throws -> Int {
        guard let id = id(of: type, named: name) else {
            throw BipedError("The model has no \(type) named \"\(name)\".",
                             recovery: "Check the character's role names against the model.")
        }
        return id
    }

    /// The name of an object, or nil if it is unnamed.
    public func name(of type: MuJoCoObjectType, id: Int) -> String? {
        guard let cString = mj_id2name(pointer, type.raw, Int32(id)) else { return nil }
        return String(cString: cString)
    }

    /// The default joint configuration (`qpos0`).
    public var defaultPositions: UnsafeBufferPointer<Double> {
        UnsafeBufferPointer(start: pointer.pointee.qpos0, count: positionCount)
    }
}
