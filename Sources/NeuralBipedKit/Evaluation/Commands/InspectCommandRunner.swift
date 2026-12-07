import Foundation

/// A small tree of facts that prints as indented text or encodes as JSON.
indirect enum InspectNode: Encodable {
    case text(String)
    case number(Double)
    case flag(Bool)
    case list([InspectNode])
    case object([(String, InspectNode)])

    private struct Key: CodingKey {
        var stringValue: String
        var intValue: Int? { nil }
        init(_ string: String) { stringValue = string }
        init?(stringValue: String) { self.stringValue = stringValue }
        init?(intValue: Int) { nil }
    }

    func encode(to encoder: any Encoder) throws {
        switch self {
        case .text(let s): var c = encoder.singleValueContainer(); try c.encode(s)
        case .number(let n): var c = encoder.singleValueContainer(); try c.encode(n.isFinite ? n : 0)
        case .flag(let b): var c = encoder.singleValueContainer(); try c.encode(b)
        case .list(let items): var c = encoder.unkeyedContainer(); for item in items { try c.encode(item) }
        case .object(let fields):
            var c = encoder.container(keyedBy: Key.self)
            for (key, value) in fields { try c.encode(value, forKey: Key(key)) }
        }
    }

    func lines(indent: String = "") -> [String] {
        switch self {
        case .text, .number, .flag: return [indent + scalar]
        case .list(let items):
            return items.flatMap { item -> [String] in
                if item.isScalar { return ["\(indent)- \(item.scalar)"] }
                return ["\(indent)-"] + item.lines(indent: indent + "  ")
            }
        case .object(let fields):
            return fields.flatMap { key, value -> [String] in
                if value.isScalar { return ["\(indent)\(key): \(value.scalar)"] }
                if case .list(let items) = value, items.isEmpty { return ["\(indent)\(key): none"] }
                return ["\(indent)\(key):"] + value.lines(indent: indent + "  ")
            }
        }
    }

    private var isScalar: Bool {
        switch self {
        case .text, .number, .flag: true
        default: false
        }
    }

    private var scalar: String {
        switch self {
        case .text(let s): s
        case .number(let n): n == n.rounded() && abs(n) < 1e15 ? String(Int(n)) : EvaluationFormat.number(n)
        case .flag(let b): b ? "yes" : "no"
        default: ""
        }
    }
}

extension NeuralBipedCommands {
    static let inspectUsage = """
        usage: neural-biped inspect <character name | character .json | run folder | checkpoint | .nbpolicy | bundle folder> [--json]
        """

    /// `inspect`: describes a character, a run folder, a checkpoint or policy file, or a policy bundle.
    public static func inspect(_ arguments: [String], output: CommandOutput) throws -> Int32 {
        if arguments.contains("--help") { output.line(inspectUsage); return 0 }
        let args = try CommandArguments(arguments, command: "inspect", options: [], flags: ["json"])
        guard args.positionals.count == 1, let target = args.positionals.first else {
            throw BipedError("'inspect' needs one path or built-in character name.", recovery: inspectUsage)
        }
        let (kind, node) = try describe(target)
        if args.flag("json") {
            output.line(try CommandHelpers.json(InspectNode.object([("kind", .text(kind)), ("details", node)])))
        } else {
            output.line("\(target) — \(kind)")
            node.lines(indent: "  ").forEach(output.line)
        }
        return 0
    }

    static func describe(_ target: String) throws -> (String, InspectNode) {
        if CharacterRegistry.builtIns[target] != nil { return ("character", try describeCharacter(CharacterRegistry.resolve(target))) }
        let url = CommandHelpers.url(target)
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory) else {
            throw BipedError("No built-in character named '\(target)', and nothing at that path.",
                             recovery: "Built-in characters: \(CharacterRegistry.builtInNames.joined(separator: ", ")).")
        }
        if isDirectory.boolValue {
            if FileManager.default.fileExists(atPath: url.appendingPathComponent(PolicyBundle.manifestName).path) {
                return ("policy bundle", try describeBundle(url))
            }
            return ("run folder", try describeRun(url))
        }
        if url.pathExtension == "json" { return ("character", try describeCharacter(CharacterRegistry.resolve(url.path))) }
        if url.pathExtension == "nbframes" { return ("recording", try describeRecording(url)) }
        return ("tensor archive", try describeArchive(url))
    }

    static func describeCharacter(_ character: EvaluationCharacter) throws -> InspectNode {
        let d = character.description, s = d.summary, r = d.roles
        let env = try BipedVectorEnvironment(model: character.makeModel(), roles: character.roles,
                                             configuration: character.environment, environmentCount: 1, threadCount: 1)
        func vector(_ v: SIMD3<Double>) -> InspectNode { .text(vectorText(v)) }
        return .object([
            ("name", .text(d.name)),
            ("bodies", .number(Double(d.bodies.count))),
            ("hinge joints", .number(Double(s.jointCount))),
            ("actuators", .number(Double(s.actuatorCount))),
            ("total mass kg", .number(d.totalMass)),
            ("roles", .object([
                ("root body", .text(r.rootBody)),
                ("feet", .list(r.feet.map { .text("\($0.body) (\($0.contactGeoms.count) contact geoms)") })),
                ("up", .text("\(r.up.body) axis \(vectorText(r.up.axis))")),
                ("standing root height m", .number(r.standingRootHeight)),
                ("mirror joint pairs", .number(Double(r.mirror.jointPairs.count))),
                ("joint groups", .list(r.groups.map { .text("\($0.name) (\($0.joints.count))") })),
            ])),
            ("derived", .object([
                ("environment root body", .text(character.roles.rootBody)),
                ("forward axis (root frame)", vector(character.roles.forwardAxis)),
                ("observation size", .number(Double(env.observationCount))),
                ("action size", .number(Double(env.actionCount))),
                ("control rate Hz", .number(1 / env.controlTimestep)),
                ("natural speed sqrt(g h) m/s", .number(character.speedScale)),
                ("suggested hidden width", .number(Double(s.suggestedHiddenWidth))),
                ("suggested action scale", .number(s.suggestedActionScale)),
                ("load-bearing body", .text(EvaluationSuite.loadBearingBody(d))),
                ("evaluation memory MB (8 episodes)",
                 .number((Double(try PolicyEvaluator(character: character).memoryEstimate()) / 1_048_576 * 10).rounded() / 10)),
            ])),
        ])
    }

    static func describeBundle(_ url: URL) throws -> InspectNode {
        let bundle = try PolicyBundle.read(from: url)
        let m = bundle.manifest
        var fields: [(String, InspectNode)] = [
            ("character", .text("\(m.characterName) (\(m.characterHash.prefix(12)))")),
            ("kit version", .text(m.kitVersion)),
            ("observations", .number(Double(m.observationCount))),
            ("actions", .number(Double(m.actionCount))),
            ("observation layout", .list(m.observationLayout.map { .text("\($0.name) [\($0.start), \($0.start + $0.count))") })),
            ("core ml", .text("\(m.coreMLPrecision.rawValue), batch \(batchText(m.coreMLBatch))")),
            ("network", .text(networkText(bundle.policy))),
            ("provenance", .object(m.provenance.sorted { $0.key < $1.key }.map { ($0.key, .text($0.value)) })),
        ]
        if let v = try bundle.validationReport() {
            fields.append(("validation", .object([
                ("passed", .flag(v.passed)), ("compute units", .text(v.computeUnits)),
                ("max abs error", .number(v.coreMLMaxAbsoluteError)), ("tolerance", .number(v.tolerance)),
                ("exports match policy", .flag(v.exportsMatchPolicy)),
            ])))
        } else {
            fields.append(("validation", .text("not run")))
        }
        let evaluationURL = url.appendingPathComponent(bundleEvaluationName)
        if let report = try? FormatsJSON.read(EvaluationReport.self, from: evaluationURL) {
            fields.append(("evaluation", evaluationNode(report)))
        }
        return .object(fields)
    }

    static func describeRun(_ url: URL) throws -> InspectNode {
        let fm = FileManager.default
        let markers = [RunLayout.status, RunLayout.configuration, RunLayout.metrics, RunLayout.checkpoints]
        guard markers.contains(where: { fm.fileExists(atPath: RunLayout.url($0, in: url).path) }) else {
            throw BipedError("\(url.lastPathComponent) is neither a policy bundle nor a run folder.",
                             recovery: "A bundle has policy.json; a run folder has status.json, run.json, metrics.jsonl or checkpoints.")
        }
        var fields: [(String, InspectNode)] = []
        let statusURL = RunLayout.url(RunLayout.status, in: url)
        if let status = try? FormatsJSON.read(RunStatus.self, from: statusURL) {
            var s: [(String, InspectNode)] = [
                ("state", .text(status.state.rawValue)), ("health", .text(status.health.rawValue)),
                ("progress", .number(status.progress)), ("update", .number(Double(status.updateIndex))),
                ("total steps", .number(Double(status.totalSteps))), ("elapsed s", .number(status.elapsedSeconds)),
                ("samples per second", .number(status.samplesPerSecond)),
            ]
            if let stage = status.curriculumStage { s.append(("stage", .text(stage))) }
            if let score = status.bestEvaluationScore { s.append(("best evaluation score", .number(score))) }
            if let message = status.message { s.append(("message", .text(message))) }
            fields.append(("status", .object(s)))
        } else {
            fields.append(("status", .text(fm.fileExists(atPath: statusURL.path) ? "unreadable" : "none")))
        }
        let metricsLines = jsonLines(RunLayout.url(RunLayout.metrics, in: url))
        if let last = metricsLines.last, let record = try? FormatsJSON.decoder().decode(MetricsRecord.self, from: Data(last.utf8)) {
            fields.append(("last metrics", .object([
                ("update", .number(Double(record.updateIndex))), ("steps", .number(Double(record.totalSteps))),
                ("mean return", .number(record.meanReturn)), ("mean episode length", .number(record.meanEpisodeLength)),
                ("approximate KL", .number(record.approximateKL)), ("learning rate", .number(record.learningRate)),
                ("collect samples/s", .number(record.collectSamplesPerSecond)),
            ])))
        }
        fields.append(("metrics records", .number(Double(metricsLines.count))))
        let interventions = jsonLines(RunLayout.url(RunLayout.interventions, in: url))
            .compactMap { try? FormatsJSON.decoder().decode(InterventionRecord.self, from: Data($0.utf8)) }
        fields.append(("interventions", .list(interventions.suffix(10).map {
            .text("update \($0.updateIndex): \($0.signal) → \($0.action) (\($0.detail))")
        })))
        let evaluations = RunLayout.url(RunLayout.evaluations, in: url)
        let evaluationFiles = ((try? fm.contentsOfDirectory(atPath: evaluations.path)) ?? []).filter { $0.hasSuffix(".json") }.sorted()
        var evaluationList: [InspectNode] = []
        for name in evaluationFiles {
            if let report = try? FormatsJSON.read(EvaluationReport.self, from: evaluations.appendingPathComponent(name)) {
                let passed = report.scenarios.filter(\.passed).count
                evaluationList.append(.text("\(name): \(report.passed ? "passed" : "failed") (\(passed)/\(report.scenarios.count))"))
            }
        }
        fields.append(("evaluations", .list(evaluationList)))
        let checkpoints = RunLayout.url(RunLayout.checkpoints, in: url)
        let checkpointFiles = ((try? fm.contentsOfDirectory(atPath: checkpoints.path)) ?? []).sorted()
        fields.append(("checkpoints", .list(checkpointFiles.map { .text($0) })))
        let recording = RunLayout.url(RunLayout.recording, in: url)
        fields.append(("recording", .flag(fm.fileExists(atPath: recording.path))))
        return .object(fields)
    }

    static func describeArchive(_ url: URL) throws -> InspectNode {
        let archive = try TensorArchive(contentsOf: url)
        let size = (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int) ?? 0
        let header = String(decoding: archive.headerJSON, as: UTF8.self)
        let tensors = archive.tensors.keys.sorted().compactMap { name -> InspectNode? in
            guard let t = archive.tensors[name] else { return nil }
            return .text("\(name) \(t.values.dataType.rawValue) [\(t.shape.map(String.init).joined(separator: ", "))] "
                         + "\(t.values.count) values")
        }
        let policies = PolicyLoader.policyPrefixes(in: archive).compactMap { prefix -> InspectNode? in
            guard let policy = try? archive.loadPolicy(prefix: prefix) else { return nil }
            return .text("\(prefix): \(networkText(policy))")
        }
        return .object([
            ("file bytes", .number(Double(size))),
            ("header", .text(header.count > 2000 ? String(header.prefix(2000)) + "…" : header)),
            ("attributes", .object(archive.attributes.sorted { $0.key < $1.key }.map { ($0.key, .text($0.value)) })),
            ("tensors", .list(tensors)),
            ("policies", .list(policies)),
        ])
    }

    static func describeRecording(_ url: URL) throws -> InspectNode {
        let (header, packets) = try EvaluationRecorder.read(url)
        return .object([
            ("bodies", .number(Double(header.bodyNames.count))), ("shapes", .number(Double(header.shapes.count))),
            ("frames", .number(Double(packets.count))),
            ("episodes", .number(Double(packets.indices.filter { $0 == 0 || packets[$0].time < packets[$0 - 1].time }.count))),
        ])
    }

    static func evaluationNode(_ report: EvaluationReport) -> InspectNode {
        .object([("suite", .text(report.suite)), ("passed", .flag(report.passed)),
                 ("scenarios", .list(report.scenarios.map { .text("\($0.name): \($0.passed ? "pass" : "FAIL")") }))])
    }

    static func vectorText(_ v: SIMD3<Double>) -> String {
        "(" + [v.x, v.y, v.z].map { String(format: "%.3g", $0 == 0 ? 0 : $0) }.joined(separator: ", ") + ")"
    }

    static func networkText(_ policy: PolicySnapshot) -> String {
        let sizes = [policy.observationCount] + policy.actor.layers.map(\.outputCount)
        return sizes.map(String.init).joined(separator: " → ") + " (\(policy.actor.hiddenActivation.rawValue))"
    }

    static func batchText(_ batch: CoreMLPolicyExporter.BatchDimension) -> String {
        switch batch {
        case .fixed(let n): "fixed \(n)"
        case .enumerated(let sizes): "one of \(sizes.map(String.init).joined(separator: ", "))"
        case .flexible(let maximum): "1...\(maximum.map(String.init) ?? "any")"
        }
    }

    static func jsonLines(_ url: URL) -> [String] {
        guard let text = try? String(contentsOf: url, encoding: .utf8) else { return [] }
        return text.split(separator: "\n").map(String.init).filter { !$0.isEmpty }
    }
}
