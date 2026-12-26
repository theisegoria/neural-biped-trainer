import CryptoKit
import Foundation

/// A policy read from disk, and what it was read from.
public struct LoadedPolicy: Sendable {
    public enum Source: String, Sendable {
        case checkpoint, policyArchive, bundle, runFolder
    }

    public var policy: PolicySnapshot
    public var source: Source
    /// The file the weights came from.
    public var url: URL
    /// The archive prefix the policy was stored under.
    public var prefix: String
    public var checkpointUpdate: Int? = nil
    public var checkpointSHA256: String? = nil
    /// The export manifest, whether read from a bundle or its standalone archive.
    public var manifest: PolicyManifest?
}

/// Reads a `PolicySnapshot` from a checkpoint, a `.nbpolicy` archive, a `PolicyBundle` folder or a run folder.
///
/// Checkpoints are `TensorArchive`s whose contents the training loop defines; the policy is read through
/// `TensorArchive.loadPolicy(prefix:)` under `prefix`. With no prefix given, `"policy"` is tried first and, if nothing
/// is stored there and the archive holds exactly one policy under another prefix, that one is used.
public enum PolicyLoader {
    public static let defaultPrefix = "policy"

    public static func load(_ url: URL, prefix: String? = nil) throws -> LoadedPolicy {
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory) else {
            throw BipedError("There is nothing at \(url.path).", recovery: "Give a checkpoint, a .nbpolicy file, a bundle folder or a run folder.")
        }
        if isDirectory.boolValue {
            if FileManager.default.fileExists(atPath: url.appendingPathComponent(PolicyBundle.manifestName).path) {
                let bundle = try PolicyBundle.read(from: url)
                return LoadedPolicy(policy: bundle.policy, source: .bundle, url: url.appendingPathComponent(PolicyBundle.archiveName),
                                    prefix: PolicyBundle.archivePrefix, manifest: bundle.manifest)
            }
            let checkpoints = RunLayout.url(RunLayout.checkpoints, in: url)
            for name in ["best.nbcheckpoint", "latest.nbcheckpoint"] {
                let candidate = checkpoints.appendingPathComponent(name)
                if FileManager.default.fileExists(atPath: candidate.path) {
                    return try loadArchive(candidate, prefix: prefix ?? defaultPrefix, strict: prefix != nil, source: .runFolder)
                }
            }
            throw BipedError("\(url.lastPathComponent) is a folder with neither a policy bundle nor checkpoints.",
                             recovery: "Give a bundle folder (with policy.json), a run folder with checkpoints/best.nbcheckpoint, or a file.")
        }
        let source: LoadedPolicy.Source = url.pathExtension.lowercased() == "nbpolicy" ? .policyArchive : .checkpoint
        return try loadArchive(url, prefix: prefix ?? (source == .policyArchive ? PolicyBundle.archivePrefix : defaultPrefix),
                               strict: prefix != nil, source: source)
    }

    static func loadArchive(_ url: URL, prefix: String, strict: Bool, source: LoadedPolicy.Source) throws -> LoadedPolicy {
        let bytes = try Data(contentsOf: url, options: .mappedIfSafe)
        let archive = try TensorArchive(data: bytes)
        struct SchemaHeader: Decodable { var schema: String }
        let schema = try? archive.header(as: SchemaHeader.self).schema
        // A renamed export still owns its physics and must never acquire the
        // enclosing run's report destinations. A damaged or newer manifest
        // must not silently downgrade to a generic tensor checkpoint either.
        let manifest: PolicyManifest?
        if source == .policyArchive || schema?.hasPrefix("neural-biped-policy/") == true {
            guard source != .runFolder else {
                throw BipedError("\(url.lastPathComponent) is a standalone policy in a checkpoint slot.",
                                 recovery: "Use --policy with the archive file or restore the run's original checkpoint.")
            }
            manifest = try archive.header(as: PolicyManifest.self)
        } else {
            manifest = nil
        }
        if schema == Checkpoint.schema {
            guard !strict || prefix == defaultPrefix else {
                throw BipedError("Native training checkpoints contain one policy; --prefix must be policy or omitted.")
            }
            let checkpoint = try Checkpoint(archive: archive)
            let trainer = checkpoint.trainer
            let policy = PolicySnapshot(actor: trainer.parameters.actor,
                observationNormalizer: trainer.observationNormalizer.state(clip: trainer.configuration.observationClip),
                logStd: trainer.parameters.logStd)
            return LoadedPolicy(policy: policy, source: source, url: url, prefix: "native",
                                checkpointUpdate: checkpoint.progress.updatesPerformed,
                                checkpointSHA256: SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined(), manifest: nil)
        }
        var selected = prefix
        if archive.attributes["\(prefix).actor.layers"] == nil {
            let candidates = policyPrefixes(in: archive)
            guard !strict, candidates.count == 1, let only = candidates.first else {
                throw BipedError("\(url.lastPathComponent) holds no policy under the prefix '\(prefix)'.",
                                 recovery: candidates.isEmpty ? "The file holds no policy at all."
                                     : "It holds policies under: \(candidates.joined(separator: ", ")); pass one with --prefix.")
            }
            selected = only
        }
        let policy = try archive.loadPolicy(prefix: selected)
        try manifest?.check(against: policy)
        return LoadedPolicy(policy: policy, source: manifest == nil ? source : .policyArchive,
                            url: url, prefix: selected, manifest: manifest)
    }

    /// Prefixes under which the archive stores a whole policy (actor, normaliser and logStd).
    public static func policyPrefixes(in archive: TensorArchive) -> [String] {
        let suffix = ".actor.layers"
        return archive.attributes.keys.filter { $0.hasSuffix(suffix) }.map { String($0.dropLast(suffix.count)) }
            .filter { archive.tensors["\($0).logStd"] != nil }.sorted()
    }
}
