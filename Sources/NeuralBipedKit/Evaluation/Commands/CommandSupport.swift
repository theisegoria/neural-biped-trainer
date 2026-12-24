import Foundation

/// Where a command writes its text. The command-line tool prints to standard output; tests collect the lines.
public final class CommandOutput: @unchecked Sendable {
    // `@unchecked Sendable`: `collected` is only touched with `lock` held; `sink` is immutable and called with the lock held.
    private let lock = NSLock()
    private var collected: [String] = []
    private let sink: (@Sendable (String) -> Void)?

    /// Prints each line to standard output.
    public static var standard: CommandOutput { CommandOutput(sink: { print($0) }) }

    /// Collects lines in `lines` and prints nothing.
    public init() { sink = nil }

    init(sink: @escaping @Sendable (String) -> Void) { self.sink = sink }

    public func line(_ text: String = "") {
        lock.lock()
        defer { lock.unlock() }
        collected.append(text)
        sink?(text)
    }

    /// Everything written so far.
    public var lines: [String] {
        lock.lock()
        defer { lock.unlock() }
        return collected
    }

    public var text: String { lines.joined(separator: "\n") }
}

/// Plain `--option value` / `--flag` parsing with errors that say what is wrong and what is accepted.
struct CommandArguments {
    let command: String
    private(set) var values: [String: String] = [:]
    private(set) var flags: Set<String> = []
    private(set) var positionals: [String] = []

    /// - Parameters:
    ///   - options: names (without `--`) that take a value.
    ///   - flags: names that take none.
    init(_ arguments: [String], command: String, options: Set<String>, flags allowedFlags: Set<String>) throws {
        self.command = command
        var index = 0
        while index < arguments.count {
            let argument = arguments[index]
            index += 1
            guard argument.hasPrefix("--"), argument.count > 2 else {
                positionals.append(argument)
                continue
            }
            var name = String(argument.dropFirst(2))
            var inline: String?
            if let equals = name.firstIndex(of: "=") {
                inline = String(name[name.index(after: equals)...])
                name = String(name[..<equals])
            }
            if allowedFlags.contains(name) {
                guard inline == nil else { throw BipedError("--\(name) takes no value.") }
                flags.insert(name)
            } else if options.contains(name) {
                if let inline {
                    values[name] = inline
                } else {
                    guard index < arguments.count, !arguments[index].hasPrefix("--") else {
                        throw BipedError("--\(name) needs a value.")
                    }
                    values[name] = arguments[index]
                    index += 1
                }
            } else {
                let known = (options.map { "--\($0) <value>" } + allowedFlags.map { "--\($0)" }).sorted()
                throw BipedError("Unknown option '\(argument)' for '\(command)'.", recovery: "Options: \(known.joined(separator: ", ")).")
            }
        }
    }

    func value(_ name: String) -> String? { values[name] }

    func required(_ name: String, _ what: String) throws -> String {
        guard let value = values[name] else { throw BipedError("'\(command)' needs --\(name) <\(what)>.") }
        return value
    }

    func flag(_ name: String) -> Bool { flags.contains(name) }

    func integer(_ name: String, range: ClosedRange<Int>) throws -> Int? {
        guard let text = values[name] else { return nil }
        guard let value = Int(text), range.contains(value) else {
            throw BipedError("--\(name) must be a whole number from \(range.lowerBound) to \(range.upperBound), not '\(text)'.")
        }
        return value
    }

    func integerList(_ name: String) throws -> [Int]? {
        guard let text = values[name] else { return nil }
        let parts = text.split(separator: ",").map { Int($0.trimmingCharacters(in: .whitespaces)) }
        guard !parts.isEmpty, parts.allSatisfy({ ($0 ?? 0) > 0 }) else {
            throw BipedError("--\(name) must be a comma-separated list of positive whole numbers, not '\(text)'.")
        }
        return parts.compactMap { $0 }
    }

    func noPositionals() throws {
        guard positionals.isEmpty else {
            throw BipedError("Unexpected argument '\(positionals[0])' for '\(command)'.")
        }
    }
}

/// Runs async work from a synchronous command and waits for it. Commands run on the main thread of a tool with no
/// other work, so blocking it is safe.
func runBlocking<T: Sendable>(_ body: @escaping @Sendable () async throws -> T) throws -> T {
    let box = BlockingResult<T>()
    let done = DispatchSemaphore(value: 0)
    Task.detached {
        do { box.result = .success(try await body()) } catch { box.result = .failure(error) }
        done.signal()
    }
    done.wait()
    guard let result = box.result else { throw BipedError("Internal error: an async task finished without a result.") }
    return try result.get()
}

/// The result slot of `runBlocking`. `@unchecked Sendable`: written once by the task before it signals the
/// semaphore, read only after the waiting thread is woken by it.
private final class BlockingResult<T>: @unchecked Sendable {
    var result: Result<T, any Error>?
}

/// Shared helpers for the commands.
enum CommandHelpers {
    static func url(_ path: String) -> URL {
        URL(fileURLWithPath: (path as NSString).expandingTildeInPath).standardizedFileURL
    }

    /// Resolve the exact trained character and physics for both standalone commands.
    static func policyContext(_ args: CommandArguments) throws
        -> (loaded: LoadedPolicy, character: EvaluationCharacter, suite: String?, run: URL?, trainingSeed: UInt64?) {
        guard args.value("run") == nil || args.value("policy") == nil else {
            throw BipedError("Use either --run or --policy, not both.")
        }
        let input = try args.value("run") ?? args.required("policy", "checkpoint, bundle or run folder")
        let inputURL = url(input)
        var run: URL?
        for folder in [inputURL, inputURL.deletingLastPathComponent(), inputURL.deletingLastPathComponent().deletingLastPathComponent()] {
            let config = RunLayout.url(RunLayout.configuration, in: folder)
            if FileManager.default.fileExists(atPath: config.path) {
                run = folder
                break
            }
        }
        if args.value("run") != nil && run == nil {
            throw BipedError("The run has no run.json configuration: \(inputURL.path).")
        }
        var policyURL = inputURL
        if let selection = args.value("checkpoint") {
            guard let run, inputURL == run else {
                throw BipedError("--checkpoint requires a run folder.")
            }
            policyURL = try CheckpointStore(run: run, healthyWindow: 0).selectedURL(stem: selection)
        }
        let loaded = try PolicyLoader.load(policyURL, prefix: args.value("prefix"))
        let override = try args.value("environment").map { try self.environment($0, policyURL: nil) }
        // A copied bundle or .nbpolicy may sit inside a different run. Never take that
        // run's physics, or publish manual assessments into its evaluations folder.
        if loaded.source == .bundle || loaded.source == .policyArchive, let manifest = loaded.manifest {
            guard args.value("run") == nil else { throw BipedError("Use --policy to open a standalone export.") }
            try manifest.check(against: loaded.policy)
            let stored = manifest.playbackSettings
            let environment = override ?? stored?.environment ?? BipedEnvironmentConfiguration()
            let description: CharacterDescription
            let simulation: SimulationOptions
            if let selected = args.value("character") {
                let chosen = try EvaluationCharacters.resolve(selected, environment: environment)
                description = chosen.description
                simulation = stored?.simulation ?? chosen.simulation
            } else {
                // Legacy archives can have a mesh name instead of a registry key. Identify the
                // exact built-in by its description, independent of the enclosing directory.
                let match = try CharacterRegistry.builtIns.lazy.compactMap { entry -> (CharacterDescription, SimulationOptions)? in
                    if let key = stored?.builtIn, entry.name != key { return nil }
                    guard let body = try? entry.make([:]),
                          try NeuralBipedCommands.characterHash(body) == manifest.characterHash else { return nil }
                    return (body, entry.simulation)
                }.first
                guard let match else {
                    throw BipedError("The original character is unavailable.",
                                     recovery: "Supply the trained character with --character <name or file>.")
                }
                description = match.0
                simulation = stored?.simulation ?? match.1
            }
            guard try NeuralBipedCommands.characterHash(description) == manifest.characterHash,
                  description.actuators.map(\.name) == manifest.actionNames else {
                throw BipedError("The character or its actuator order differs from the exported policy.")
            }
            let character = try EvaluationCharacter(description, simulation: simulation, environment: environment)
            let probe = try BipedVectorEnvironment(model: character.makeModel(), roles: character.roles,
                                                   configuration: environment, environmentCount: 1, threadCount: 1)
            let layout = probe.layout.entries.map {
                PolicyManifest.ObservationSegment(name: $0.field.rawValue, start: $0.range.lowerBound, count: $0.range.count)
            }
            guard layout == manifest.observationLayout, probe.actionCount == manifest.actionCount else {
                throw BipedError("The observation or action layout differs from the exported policy.")
            }
            return (loaded, character, manifest.provenance["evaluationSuite"], nil,
                    manifest.provenance["trainingSeed"].flatMap(UInt64.init))
        }
        let configuration = try run.map { try RunConfiguration.read(from: RunLayout.url(RunLayout.configuration, in: $0)) }
        let environment = try override ?? configuration?.environment ?? self.environment(nil, policyURL: inputURL)
        let character: EvaluationCharacter
        if let configuration, args.value("character") == nil {
            character = try EvaluationCharacter(configuration.character.load(relativeTo: run),
                                                simulation: configuration.simulation, environment: environment)
        } else {
            character = try NeuralBipedCommands.resolveCharacter(args.value("character"), manifest: loaded.manifest,
                                                                 environment: environment)
        }
        return (loaded, character, configuration?.evaluation.suite, run, configuration?.seed)
    }

    /// The environment configuration a policy was trained with: from `--environment` (a `BipedEnvironmentConfiguration`
    /// JSON file, or a run's `run.json` with an `environment` key), else from the run folder holding the policy, else
    /// the default.
    static func environment(_ path: String?, policyURL: URL?) throws -> BipedEnvironmentConfiguration {
        if let path { return try readEnvironment(url(path), strict: true) ?? BipedEnvironmentConfiguration() }
        guard let policyURL else { return BipedEnvironmentConfiguration() }
        for folder in [policyURL, policyURL.deletingLastPathComponent(), policyURL.deletingLastPathComponent().deletingLastPathComponent()] {
            let run = RunLayout.url(RunLayout.configuration, in: folder)
            if FileManager.default.fileExists(atPath: run.path), let found = try readEnvironment(run, strict: false) {
                return found
            }
        }
        return BipedEnvironmentConfiguration()
    }

    private static func readEnvironment(_ url: URL, strict: Bool) throws -> BipedEnvironmentConfiguration? {
        struct Wrapper: Decodable { var environment: BipedEnvironmentConfiguration }
        guard let data = try? Data(contentsOf: url) else {
            if strict { throw BipedError("Could not read \(url.path).") }
            return nil
        }
        if let direct = try? JSONDecoder().decode(BipedEnvironmentConfiguration.self, from: data) { return direct }
        if let wrapped = try? JSONDecoder().decode(Wrapper.self, from: data) { return wrapped.environment }
        if strict {
            throw BipedError("\(url.lastPathComponent) is not an environment configuration.",
                             recovery: "Give a BipedEnvironmentConfiguration JSON file or a run.json with an 'environment' key.")
        }
        return nil
    }

    static func writeJSON<T: Encodable>(_ value: T, to url: URL) throws {
        do {
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try FormatsJSON.write(value, to: url)
        } catch let error as BipedError {
            throw error
        } catch {
            throw BipedError("Could not write \(url.path): \(error.localizedDescription)")
        }
    }

    static func json<T: Encodable>(_ value: T) throws -> String {
        String(decoding: try FormatsJSON.prettyEncoder().encode(value), as: UTF8.self)
    }

    /// Pads columns to equal widths.
    static func table(_ rows: [[String]]) -> [String] {
        guard let width = rows.map(\.count).max() else { return [] }
        let widths = (0..<width).map { column in rows.map { column < $0.count ? $0[column].count : 0 }.max() ?? 0 }
        return rows.map { row in
            row.enumerated().map { $0.element.padding(toLength: widths[$0.offset], withPad: " ", startingAt: 0) }
                .joined(separator: "  ").trimmingCharacters(in: .whitespaces)
        }
    }
}
