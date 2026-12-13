import Foundation
import Testing
@testable import NeuralBipedKit

extension FormatsTests {
    /// The ONNX export, checked twice: structurally in Swift (decode the bytes back into a graph), and, when the reference
    /// Python environment is present, by `onnx.checker` and onnxruntime through `Scripts/formats/onnx_parity.py`.
    @Suite struct ONNXExportTests {
        /// The repository checkout these tests were built from.
        static let repositoryRoot = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()

        /// The reference interpreter: `NBS_REFERENCE_PYTHON`, else `.venv/evo_motion_py311/bin/python` in this checkout or
        /// a folder above it (an agent worktree lives inside the main checkout).
        static let referencePython: URL? = {
            let fm = FileManager.default
            if let path = ProcessInfo.processInfo.environment["NBS_REFERENCE_PYTHON"] {
                return fm.isExecutableFile(atPath: path) ? URL(fileURLWithPath: path) : nil
            }
            var dir = repositoryRoot
            while dir.path != "/" {
                let candidate = dir.appendingPathComponent(".venv/evo_motion_py311/bin/python")
                if fm.isExecutableFile(atPath: candidate.path) { return candidate }
                dir.deleteLastPathComponent()
            }
            return nil
        }()

        struct DecodedNode {
            var op: String
            var inputs: [String]
            var output: String
            var attributes: [String: ProtobufMessage]
        }

        private func decodeGraph(_ data: Data) throws -> (model: ProtobufMessage, graph: ProtobufMessage, nodes: [DecodedNode]) {
            let model = try ProtobufMessage(data)
            let graph = try #require(try model.message(7))
            let nodes = try graph.messages(1).map { n in
                DecodedNode(op: n.string(4) ?? "", inputs: n.strings(1), output: n.strings(2).first ?? "",
                            attributes: Dictionary(uniqueKeysWithValues: try n.messages(5).map { ($0.string(1) ?? "", $0) }))
            }
            return (model, graph, nodes)
        }

        @Test func graphDecodesToTheExpectedOperators() throws {
            let policy = FormatsTestSupport.policy(observations: 6, hidden: [10, 8], actions: 4, activation: .elu, seed: 21)
            let data = ONNXPolicyExporter.modelData(for: policy, metadata: ["b": "2", "a": "1"])
            #expect(data == ONNXPolicyExporter.modelData(for: policy, metadata: ["a": "1", "b": "2"]))
            let (model, graph, nodes) = try decodeGraph(data)

            #expect(model.int(1) == 8)
            let opset = try #require(try model.message(8))
            #expect(opset.string(1) == "" && opset.int(2) == 17)
            #expect(try model.messages(14).map { "\($0.string(1) ?? "")=\($0.string(2) ?? "")" } == ["a=1", "b=2"])

            #expect(nodes.map(\.op) == ["Sub", "Mul", "Clip", "Gemm", "Elu", "Gemm", "Elu", "Gemm", "Tanh"])
            #expect(nodes[0].inputs == ["observation", "norm_mean"])
            #expect(nodes[2].inputs == ["norm_scaled", "norm_clip_low", "norm_clip_high"])
            #expect(nodes.last?.output == "action")
            // Each node consumes the previous node's output.
            for (a, b) in zip(nodes, nodes.dropFirst()) { #expect(b.inputs.first == a.output) }
            for gemm in nodes where gemm.op == "Gemm" {
                #expect(gemm.attributes["transB"]?.int(3) == 1)
                #expect(gemm.attributes["transB"]?.int(20) == 2)
            }
            #expect(nodes[4].attributes["alpha"]?.float(2) == 1)

            // Initializers hold the policy's numbers exactly.
            let initializers = Dictionary(uniqueKeysWithValues: try graph.messages(5).map { ($0.string(8) ?? "", $0) })
            let w1 = try #require(initializers["layer1_weight"])
            #expect(try w1.ints(1) == [8, 10])
            #expect(w1.int(2) == 1)
            #expect(ProtobufMessage.littleEndianFloats(try #require(w1.bytes(9))) == policy.actor.layers[1].weights)
            let clipHigh = try #require(initializers["norm_clip_high"])
            #expect(try clipHigh.ints(1).isEmpty)
            #expect(ProtobufMessage.littleEndianFloats(try #require(clipHigh.bytes(9))) == [policy.observationNormalizer.clip])

            // Input and output: float32 with a symbolic batch.
            for (info, name, width) in [(try graph.message(11), "observation", 6), (try graph.message(12), "action", 4)] {
                let info = try #require(info)
                #expect(info.string(1) == name)
                let tensor = try #require(try info.message(2)?.message(1))
                #expect(tensor.int(1) == 1)
                let dims = try #require(try tensor.message(2)).messages(1)
                #expect(dims.count == 2)
                #expect(dims.first?.string(2) == "batch")
                #expect(dims.last?.int(1) == Int64(width))
            }
        }

        @Test(arguments: [Activation.tanh, .relu, .elu, .identity])
        func passesCheckerAndMatchesRuntime(activation: Activation) throws {
            guard let python = Self.referencePython else {
                print("Skipping ONNX runtime parity: no reference Python (set NBS_REFERENCE_PYTHON).")
                return
            }
            let dir = try FormatsTestSupport.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: dir) }
            let policy = FormatsTestSupport.policy(observations: 23, hidden: [32, 24], actions: 9, activation: activation, seed: 31)
            let modelURL = dir.appendingPathComponent("policy.onnx")
            try ONNXPolicyExporter.write(policy, to: modelURL)

            let worst = try maximumRuntimeError(python: python, policy: policy, modelURL: modelURL, temporaryFolder: dir)
            print("ONNX Runtime \(activation): max abs error \(worst)")
            #expect(worst < 1e-5)
        }

        @Test(.enabled(if: ProcessInfo.processInfo.environment["NBS_EXPORTED_POLICY"] != nil))
        func exportedBundleMatchesONNXRuntime() throws {
            let path = try #require(ProcessInfo.processInfo.environment["NBS_EXPORTED_POLICY"])
            let folder = URL(fileURLWithPath: path)
            let bundle = try PolicyBundle.read(from: folder)
            let python = try #require(Self.referencePython)
            let dir = try FormatsTestSupport.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: dir) }
            let worst = try maximumRuntimeError(python: python, policy: bundle.policy,
                                                modelURL: folder.appendingPathComponent(PolicyBundle.onnxName), temporaryFolder: dir)
            print("Exported policy ONNX Runtime max absolute action error (64 observations): \(worst)")
            #expect(worst < 1e-5)
        }

        private func maximumRuntimeError(python: URL, policy: PolicySnapshot, modelURL: URL, temporaryFolder: URL) throws -> Float {
            let width = policy.observationCount, actionCount = policy.actionCount
            let rows = 64
            let x = FormatsTestSupport.observations(rows: 32, count: width, seed: 32, spread: 1.5)
                + FormatsTestSupport.observations(rows: 32, count: width, seed: 33, spread: 60)
            let inputURL = temporaryFolder.appendingPathComponent("observations.json")
            let input: [String: Any] = ["rows": rows, "width": width, "values": x.map(Double.init)]
            try JSONSerialization.data(withJSONObject: input).write(to: inputURL)

            let process = Process()
            process.executableURL = python
            process.arguments = ["-I", Self.repositoryRoot.appendingPathComponent("Scripts/formats/onnx_parity.py").path,
                                 modelURL.path, inputURL.path]
            let out = Pipe(), err = Pipe()
            process.standardOutput = out
            process.standardError = err
            try process.run()
            let stdout = out.fileHandleForReading.readDataToEndOfFile()
            let stderr = err.fileHandleForReading.readDataToEndOfFile()
            process.waitUntilExit()
            try #require(process.terminationStatus == 0, "onnx_parity.py failed: \(String(decoding: stderr, as: UTF8.self))")

            let result = try #require(try JSONSerialization.jsonObject(with: stdout) as? [String: Any])
            #expect(result["checker"] as? String == "ok")
            #expect(result["opset"] as? Int == 17)
            #expect((result["input_shape"] as? [Any])?.first as? String == "batch")
            let actions = try #require(result["actions"] as? [Double]).map(Float.init)
            try #require(actions.count == rows * actionCount)
            var worst: Float = 0
            for r in 0..<rows {
                let want = FormatsTestSupport.referenceAction(policy, Array(x[(r * width)..<((r + 1) * width)]))
                worst = max(worst, FormatsTestSupport.maxAbsDifference(Array(actions[(r * actionCount)..<((r + 1) * actionCount)]), want))
            }
            return worst
        }
    }
}
