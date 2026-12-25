import Foundation
import NeuralBipedKit

/// Maps the Studio editor to the native helper configuration, and reads legacy Studio drafts for migration.
enum RunConfigurationMapping {
    static let schema = RunConfiguration.currentSchema
    static let legacySchema = "neural-biped-run-configuration/0-studio"

    /// The legacy document read from older Studio drafts.
    struct Document: Codable, Sendable, Equatable {
        var schema: String = RunConfigurationMapping.legacySchema
        /// The character to train, by name (the canonical humanoid until character import exists).
        var character: String
        var seed: UInt64
        var settings: StudioRunSettings
        var createdBy: String
    }

    static let defaultCharacter = CharacterRegistry.defaultName

    /// Native helper configuration, with the editor values alongside it for lossless draft editing.
    static func encode(_ settings: StudioRunSettings, character: String = defaultCharacter, threadCount: Int? = nil) throws -> Data {
        let native = try configuration(settings, character: character, threadCount: threadCount)
        let object = try document(settings, native: native)
        var data = try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
        data.append(0x0A)
        return data
    }

    private static func document(_ settings: StudioRunSettings, native: RunConfiguration) throws -> [String: Any] {
        guard var object = try JSONSerialization.jsonObject(with: FormatsJSON.prettyEncoder().encode(native)) as? [String: Any] else {
            throw BipedError(String(localized: "Could not encode the native run configuration."))
        }
        object["studioSettings"] = try JSONSerialization.jsonObject(with: FormatsJSON.prettyEncoder().encode(settings))
        return object
    }

    static func configuration(_ s: StudioRunSettings, character: String = defaultCharacter, threadCount: Int? = nil,
                              presetURL: URL = HardwarePreset.defaultURL) throws -> RunConfiguration {
        let errors = s.validate().filter { $0.severity == .error }
        guard errors.isEmpty else { throw BipedError(errors.map(\.message).joined(separator: " ")) }
        var c = try RunConfiguration.defaults(character: .builtIn(name: character, options: [:]),
                                              environmentCount: s.budget.environmentCount,
                                              threadCount: threadCount ?? HardwarePreset.load(from: presetURL)?.threadCount ?? ProcessorInfo.performanceCoreCount,
                                              seed: s.seed, gaitClock: s.gaitClock,
                                              terrainSensing: s.task.usesSensor ? .init() : nil)
        c.budget.maximumSamples = s.budget.totalSteps
        c.budget.maximumMinutes = s.budget.timeLimitHours > 0 ? s.budget.timeLimitHours * 60 : nil
        c.budget.stopOnPass = s.budget.stopOnPass
        c.environment.episodeSeconds = s.task.episodeSeconds
        let layoutSeed = s.task.layoutSeed ?? 0
        if s.task.terrain == .rough {
            c.environment.terrain = .init(amplitude: s.task.terrainRoughness, seed: s.task.layoutSeed ?? s.seed)
        } else if s.task.terrain == .mixed {
            c.environment.trainingCourseSeed = layoutSeed
        } else if let kind = BipedEnvironmentConfiguration.Terrain.Kind(rawValue: s.task.terrain.rawValue) {
            c.environment.terrain = .course(kind, seed: layoutSeed)
        }
        if s.task.command == .forward {
            c.environment.commands.forwardVelocity = s.task.targetSpeed...s.task.targetSpeed
            c.environment.commands.lateralVelocity = 0...0
            c.environment.commands.yawRate = 0...0
            c.environment.commands.standingProbability = 0
        } else {
            c.environment.commands.forwardVelocity = -s.task.targetSpeed...s.task.targetSpeed
            c.environment.commands.yawRate = -s.task.maxTurnRate...s.task.maxTurnRate
        }
        c.environment.rewardWeights[RewardTerm.linearVelocityTracking.rawValue] = s.rewards.forwardVelocity
        c.environment.rewardWeights[RewardTerm.uprightness.rawValue] = s.rewards.upright
        c.environment.rewardWeights[RewardTerm.alive.rawValue] = s.rewards.alive
        c.environment.rewardWeights[RewardTerm.energy.rawValue] = s.rewards.energy
        c.environment.rewardWeights[RewardTerm.actionRate.rawValue] = s.rewards.actionRate
        c.environment.rewardWeights[RewardTerm.footSlip.rawValue] = s.rewards.footSlip
        c.environment.rewardWeights[RewardTerm.jointLimit.rawValue] = s.rewards.jointLimit
        c.environment.rewardWeights[RewardTerm.feetAirTime.rawValue] = s.rewards.feetAirTime
        c.environment.randomization.massScale = (1 - s.randomization.massScale)...(1 + s.randomization.massScale)
        c.environment.randomization.stiffnessScale = (1 - s.randomization.motorStrength)...(1 + s.randomization.motorStrength)
        c.environment.randomization.frictionScale = s.randomization.frictionLow...max(s.randomization.frictionLow, s.randomization.frictionHigh)
        c.environment.pushes.forceNewtons = 0...max(0, s.randomization.pushForce)
        c.environment.pushes.intervalSeconds = s.randomization.pushInterval...s.randomization.pushInterval
        c.environment.observation.gravityNoise = s.randomization.observationNoise
        c.environment.observation.linearVelocityNoise = s.randomization.observationNoise
        c.environment.observation.angularVelocityNoise = s.randomization.observationNoise
        c.environment.observation.heightNoise = s.randomization.observationNoise
        c.environment.observation.jointPositionNoise = s.randomization.observationNoise
        c.environment.observation.jointVelocityNoise = s.randomization.observationNoise
        c.ppo.stepsPerRollout = s.budget.horizon
        c.ppo.entropyCoefficient = s.optimizer.entropyCoefficient == 0 ? nil : s.optimizer.entropyCoefficient
        c.ppo.epochs = s.optimizer.epochs
        c.ppo.minibatchCount = s.optimizer.minibatches
        c.ppo.initialLearningRate = Float(s.optimizer.learningRate)
        c.ppo.minimumLearningRate = s.optimizer.adaptiveLearningRate ? min(1e-6, c.ppo.initialLearningRate) : c.ppo.initialLearningRate
        c.ppo.maximumLearningRate = s.optimizer.adaptiveLearningRate ? max(1e-2, c.ppo.initialLearningRate) : c.ppo.initialLearningRate
        c.ppo.targetKL = Float(s.optimizer.targetKL)
        c.ppo.clipRange = Float(s.optimizer.clipRange)
        c.ppo.gamma = Float(s.optimizer.discount)
        c.ppo.lambda = Float(s.optimizer.gaeLambda)
        c.ppo.network.actorHidden = Array(repeating: s.optimizer.hiddenWidth, count: max(0, s.optimizer.hiddenLayers))
        c.ppo.network.criticHidden = c.ppo.network.actorHidden
        let episodeSteps = s.task.episodeSeconds / (c.simulation.timestep * Double(c.environment.controlDecimation))
        c.curriculum = CurriculumStage.locomotionDefaults(environment: c.environment, episodeSteps: episodeSteps)
        if s.referenceStride != nil, !ReferencePlayback.supports(character) {
            throw BipedError(String(localized: "Choose a native humanoid to match the stride."))
        }
        c.environment.referenceStride = s.referenceStride
        if s.curriculum.restoreStageBest == true {
            for i in c.curriculum.indices where c.curriculum[i].demotion != nil {
                c.curriculum[i].demotion?.restoreStageBest = true
            }
        }
        c.curriculum[0].assist = AssistSchedule(start: s.curriculum.initialAssist, end: min(0.3, s.curriculum.initialAssist))
        c.curriculum[1].assist = AssistSchedule(start: min(0.3, s.curriculum.initialAssist), end: 0)
        for i in c.curriculum.indices.dropLast() { c.curriculum[i].promotion.minimumScore = s.curriculum.promotionScore }
        return c
    }

    private struct EditorMetadata: Decodable {
        let studioSettings: StudioRunSettings
    }

    /// Keep editor-only values such as inactive terrain controls only when they still
    /// describe the configuration the trainer will use. A native edit can leave an
    /// otherwise valid, but outdated, copy of the settings beside it.
    private static func matchingEditor(_ data: Data, native: RunConfiguration) -> StudioRunSettings? {
        guard native.schema == schema, case let .builtIn(name, options) = native.character, options.isEmpty,
              let editor = try? FormatsJSON.decoder().decode(EditorMetadata.self, from: data).studioSettings,
              let rebuilt = try? configuration(editor, character: name, threadCount: native.threadCount),
              rebuilt == native else { return nil }
        return editor
    }

    static func decode(_ data: Data) -> StudioRunSettings? {
        if let document = try? FormatsJSON.decoder().decode(Document.self, from: data), document.schema == legacySchema {
            var settings = document.settings
            settings.seed = document.seed
            return settings
        }
        guard let native = try? FormatsJSON.decoder().decode(RunConfiguration.self, from: data), native.schema == schema else { return nil }
        return matchingEditor(data, native: native) ?? settings(from: native)
    }

    /// Native runs remain unchanged when started or resumed; this projection is for display and duplication.
    static func settings(from c: RunConfiguration) -> StudioRunSettings {
        var s = StudioRunSettings()
        s.seed = c.seed
        s.budget.environmentCount = c.environmentCount
        s.budget.horizon = c.ppo.stepsPerRollout
        s.budget.totalSteps = c.budget.maximumSamples ?? 100_000_000
        s.budget.timeLimitHours = (c.budget.maximumMinutes ?? 0) / 60
        s.budget.stopOnPass = c.budget.stopOnPass != false
        s.task.episodeSeconds = c.environment.episodeSeconds
        if let seed = c.environment.trainingCourseSeed {
            s.task.terrain = .mixed
            s.task.layoutSeed = seed
        } else if let terrain = c.environment.terrain {
            s.task.terrain = terrain.kind.flatMap { .init(rawValue: $0.rawValue) } ?? .rough
            s.task.layoutSeed = terrain.seed
            if terrain.kind == nil { s.task.terrainRoughness = terrain.amplitude }
        }
        if c.environment.terrainSensing != nil { s.task.senseTerrain = true }
        s.task.targetSpeed = c.environment.commands.forwardVelocity.upperBound
        s.task.command = c.environment.commands.forwardVelocity.lowerBound == c.environment.commands.forwardVelocity.upperBound ? .forward : .velocityTracking
        s.task.maxTurnRate = c.environment.commands.yawRate.upperBound
        s.optimizer.entropyCoefficient = c.ppo.entropyCoefficient ?? 0
        s.optimizer.learningRate = Double(c.ppo.initialLearningRate)
        s.optimizer.adaptiveLearningRate = c.ppo.minimumLearningRate != c.ppo.maximumLearningRate
        s.optimizer.targetKL = Double(c.ppo.targetKL)
        s.optimizer.clipRange = Double(c.ppo.clipRange)
        s.optimizer.epochs = c.ppo.epochs
        s.optimizer.minibatches = c.ppo.minibatchCount
        s.optimizer.discount = Double(c.ppo.gamma)
        s.optimizer.gaeLambda = Double(c.ppo.lambda)
        s.optimizer.hiddenWidth = c.ppo.network.actorHidden.first ?? 256
        s.optimizer.hiddenLayers = c.ppo.network.actorHidden.count
        s.curriculum.initialAssist = c.curriculum.first?.assist.start ?? 0
        let rules = c.curriculum.compactMap(\.demotion)
        if !rules.isEmpty, rules.allSatisfy({ $0.restoreStageBest == true }) {
            s.curriculum.restoreStageBest = true
        }
        s.referenceStride = c.environment.referenceStride
        s.gaitClock = c.environment.gaitClock
        s.curriculum.promotionScore = c.curriculum.first?.promotion.minimumScore ?? 1
        s.rewards.forwardVelocity = c.environment.rewardWeights[RewardTerm.linearVelocityTracking.rawValue] ?? 0
        s.rewards.upright = c.environment.rewardWeights[RewardTerm.uprightness.rawValue] ?? 0
        s.rewards.alive = c.environment.rewardWeights[RewardTerm.alive.rawValue] ?? 0
        s.rewards.energy = c.environment.rewardWeights[RewardTerm.energy.rawValue] ?? 0
        s.rewards.actionRate = c.environment.rewardWeights[RewardTerm.actionRate.rawValue] ?? 0
        s.rewards.footSlip = c.environment.rewardWeights[RewardTerm.footSlip.rawValue] ?? 0
        s.rewards.jointLimit = c.environment.rewardWeights[RewardTerm.jointLimit.rawValue] ?? 0
        s.rewards.feetAirTime = c.environment.rewardWeights[RewardTerm.feetAirTime.rawValue] ?? 0
        s.randomization.massScale = c.environment.randomization.massScale.upperBound - 1
        s.randomization.motorStrength = c.environment.randomization.stiffnessScale.upperBound - 1
        s.randomization.frictionLow = c.environment.randomization.frictionScale.lowerBound
        s.randomization.frictionHigh = c.environment.randomization.frictionScale.upperBound
        s.randomization.pushForce = c.environment.pushes.forceNewtons.upperBound
        s.randomization.pushInterval = c.environment.pushes.intervalSeconds.lowerBound
        s.randomization.observationNoise = c.environment.observation.jointPositionNoise
        return s
    }

    static var draftChanged: BipedError {
        BipedError(String(localized: "The draft changed. Select it again before editing or starting training."))
    }

    /// Setup may only replace the exact configuration it displayed. Never recreate a
    /// removed run.json or replace a link, even if the link refers to matching bytes.
    private static func checkedDraft(in run: URL, expected: Data?) throws -> Data {
        try TrainingRun.validateDraft(in: run)
        let file = RunLayout.url(RunLayout.configuration, in: run)
        let files = FileManager.default
        guard let directory = try? files.attributesOfItem(atPath: run.path),
              directory[.type] as? FileAttributeType == .typeDirectory,
              let attributes = try? files.attributesOfItem(atPath: file.path),
              attributes[.type] as? FileAttributeType == .typeRegular,
              let data = try? Data(contentsOf: file), expected == nil || data == expected else { throw draftChanged }
        return data
    }

    static func saveDraft(_ settings: StudioRunSettings, character: String?, in run: URL, expected: Data) throws -> Data {
        guard isEditableDraft(expected) else { throw draftChanged }
        let previous = try? FormatsJSON.decoder().decode(RunConfiguration.self, from: expected)
        let name = character ?? Self.character(in: expected) ?? defaultCharacter
        guard CharacterRegistry.named(name) != nil else { throw draftChanged }
        let data = try encode(settings, character: name, threadCount: previous?.threadCount)
        // Recheck after encoding. Training or another editor may have changed the folder during the debounce.
        _ = try checkedDraft(in: run, expected: expected)
        try FormatsJSON.writeAtomically(data, to: RunLayout.url(RunLayout.configuration, in: run))
        return data
    }

    /// Only old, never-started drafts are migrated. Existing native configurations keep all advanced fields.
    @discardableResult
    static func prepareDraft(in run: URL, expected: Data? = nil) throws -> Data {
        let file = RunLayout.url(RunLayout.configuration, in: run)
        var data = try checkedDraft(in: run, expected: expected)
        if let legacy = try? FormatsJSON.decoder().decode(Document.self, from: data), legacy.schema == legacySchema {
            guard legacy.character == "canonical-humanoid" || legacy.character == defaultCharacter else {
                throw BipedError("This legacy draft uses an unknown character.")
            }
            var settings = legacy.settings
            settings.seed = legacy.seed
            guard !settings.hasErrors else { throw BipedError("Fix the settings marked in Setup first.") }
            data = try saveDraft(settings, character: nil, in: run, expected: data)
        }
        // Native drafts start unchanged. Stale editor metadata cannot veto a valid run.
        let native = try RunConfiguration.read(from: file)
        try native.validate(evaluatorAvailable: native.evaluation.enabled != false)
        return try checkedDraft(in: run, expected: data)
    }

    /// Only configurations fully represented by the editor may be rewritten by it.
    static func isEditableDraft(in run: URL) -> Bool {
        guard let data = try? Data(contentsOf: RunLayout.url(RunLayout.configuration, in: run)) else { return false }
        return isEditableDraft(data)
    }

    static func isEditableDraft(_ data: Data) -> Bool {
        guard let source = try? JSONSerialization.jsonObject(with: data) else { return false }
        if let legacy = try? FormatsJSON.decoder().decode(Document.self, from: data), legacy.schema == legacySchema {
            guard legacy.character == "canonical-humanoid" || legacy.character == defaultCharacter,
                  let known = try? JSONSerialization.jsonObject(with: FormatsJSON.compactEncoder().encode(legacy)) else { return false }
            return ProjectDocument.represented(source, by: known)
        }
        // Codable equality alone misses future fields that both decoders skip.
        guard let native = try? FormatsJSON.decoder().decode(RunConfiguration.self, from: data),
              let settings = matchingEditor(data, native: native),
              let known = try? document(settings, native: native) else { return false }
        return ProjectDocument.represented(source, by: known)
    }

    /// Writes `run.json` into `run`, atomically.
    static func write(_ settings: StudioRunSettings, to run: URL, character: String = defaultCharacter) throws {
        let file = RunLayout.url(RunLayout.configuration, in: run)
        let previous = try? RunConfiguration.read(from: file)
        let name: String
        if case let .builtIn(existing, _) = previous?.character { name = existing } else { name = character }
        try FormatsJSON.writeAtomically(encode(settings, character: name, threadCount: previous?.threadCount), to: file)
    }

    /// Writes `run.json` into `run` with `character` in place of the one it named.
    static func write(_ settings: StudioRunSettings, to run: URL, replacingCharacterWith character: String) throws {
        guard CharacterRegistry.named(character) != nil else {
            throw BipedError(String(localized: "Unknown built-in character."), recovery: CharacterRegistry.names.joined(separator: ", "))
        }
        let file = RunLayout.url(RunLayout.configuration, in: run)
        let previous = try? RunConfiguration.read(from: file)
        try FormatsJSON.writeAtomically(encode(settings, character: character, threadCount: previous?.threadCount), to: file)
    }

    /// The built-in character `run`'s `run.json` names, if it names one.
    static func character(in data: Data) -> String? {
        guard let native = try? FormatsJSON.decoder().decode(RunConfiguration.self, from: data),
              case let .builtIn(name, _) = native.character else { return nil }
        return name
    }

    static func character(in run: URL) -> String? {
        guard let native = try? RunConfiguration.read(from: RunLayout.url(RunLayout.configuration, in: run)),
              case let .builtIn(name, _) = native.character else { return nil }
        return name
    }

    /// The seeded height field `run`'s training environment is simulated on, from its `run.json`; nil for flat
    /// ground or an unreadable file.
    static func surface(in run: URL) -> TerrainSurface? {
        guard let course = try? RunConfiguration.read(from: RunLayout.url(RunLayout.configuration, in: run)).environment.terrain
        else { return nil }
        return try? TerrainSurface(course)
    }

    static func terrain(in run: URL) -> SimulationOptions.HeightField? {
        guard let native = try? RunConfiguration.read(from: RunLayout.url(RunLayout.configuration, in: run)) else { return nil }
        return try? native.environment.terrain?.field()
    }

    /// Reads `run.json` from `run`.
    static func read(from run: URL) -> StudioRunSettings? {
        (try? Data(contentsOf: RunLayout.url(RunLayout.configuration, in: run))).flatMap(decode)
    }

    /// The settings that differ between runs, as a title and one value per run, in Setup-tab order: the compare
    /// view's settings diff.
    static func differences(_ settings: [StudioRunSettings]) -> [(title: String, values: [String])] {
        guard settings.count > 1 else { return [] }
        var rows: [(String, [String])] = []
        func add(_ title: String, _ value: (StudioRunSettings) -> String) {
            let values = settings.map(value)
            if Set(values).count > 1 { rows.append((title, values)) }
        }
        add(String(localized: "Command")) { $0.task.command.title }
        add(String(localized: "Terrain")) { $0.task.terrain.title }
        add(String(localized: "Recover previous stage")) { $0.curriculum.restoreStageBest == true ? String(localized: "On") : String(localized: "Off") }
        add(String(localized: "Match reference stride")) { $0.referenceStride == nil ? String(localized: "Off") : String(localized: "On") }
        add(String(localized: "Gait clock")) { $0.gaitClock == nil ? String(localized: "Off") : String(localized: "On") }
        for field in SettingField.all { add(field.title) { field.format(field.get($0)) + (field.unit.isEmpty ? "" : " \(field.unit)") } }
        add(String(localized: "Adaptive learning rate")) { $0.optimizer.adaptiveLearningRate ? String(localized: "On") : String(localized: "Off") }
        add(String(localized: "Advance on competence")) { $0.curriculum.advanceOnCompetence ? String(localized: "On") : String(localized: "Off") }
        add(String(localized: "Stop when passed")) { $0.budget.stopOnPass ? String(localized: "On") : String(localized: "Off") }
        add(String(localized: "Seed")) { String($0.seed) }
        return rows
    }
}
