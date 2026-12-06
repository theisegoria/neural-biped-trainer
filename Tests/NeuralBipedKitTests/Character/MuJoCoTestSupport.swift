import CMuJoCo
import Foundation
import Testing
@testable import NeuralBipedKit

/// A compiled MuJoCo model owned by a test, with name lookups.
final class LoadedModel {
    let model: UnsafeMutablePointer<mjModel>

    /// Compiles MJCF text by writing it to a temporary file.
    convenience init(xml: String) throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("character-\(UUID().uuidString).xml")
        try xml.write(to: url, atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: url) }
        try self.init(path: url.path)
    }

    init(path: String) throws {
        var error = [CChar](repeating: 0, count: 1024)
        guard let model = mj_loadXML(path, nil, &error, 1024) else {
            let message = String(decoding: error.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
            throw BipedError("MuJoCo could not load the model: \(message)")
        }
        self.model = model
    }

    deinit { mj_deleteModel(model) }

    var m: mjModel { model.pointee }

    func name(_ type: mjtObj, _ id: Int) -> String {
        guard id >= 0, let cName = mj_id2name(model, Int32(type.rawValue), Int32(id)) else { return "" }
        return String(cString: cName)
    }

    func id(_ type: mjtObj, _ name: String) -> Int {
        Int(mj_name2id(model, Int32(type.rawValue), name))
    }

    func names(_ type: mjtObj, count: some BinaryInteger) -> [String] {
        (0..<Int(count)).map { name(type, $0) }
    }
}

/// `true` when `a` and `b` agree to `relative` of their size, or to `absolute` near zero.
func close(_ a: Double, _ b: Double, relative: Double = 1e-6, absolute: Double = 1e-9) -> Bool {
    abs(a - b) <= max(absolute, relative * max(abs(a), abs(b)))
}

/// Row `index` of a MuJoCo array with `width` values per row.
func slice(_ pointer: UnsafeMutablePointer<mjtNum>, _ index: Int, _ width: Int) -> [Double] {
    (0..<width).map { pointer[index * width + $0] }
}

func allClose(_ a: [Double], _ b: [Double], relative: Double = 1e-6, absolute: Double = 1e-9) -> Bool {
    a.count == b.count && zip(a, b).allSatisfy { close($0, $1, relative: relative, absolute: absolute) }
}
