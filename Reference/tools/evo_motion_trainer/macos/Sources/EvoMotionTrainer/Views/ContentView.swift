import Foundation
import SwiftUI

struct ContentView: View {
    @ObservedObject var store: MotionTrainerStore

    var body: some View {
        NavigationSplitView {
            ControlPanel(store: store)
                .navigationTitle("Neural Biped Trainer")
                .navigationSplitViewColumnWidth(min: 300, ideal: 340, max: 420)
        } detail: {
            TrainerWorkbenchDetail(store: store)
                .navigationTitle("Neural Biped Trainer")
                .navigationSubtitle(store.workerState.title)
        }
        .navigationSplitViewStyle(.balanced)
        .toolbar {
            ToolbarItemGroup(placement: .primaryAction) {
                Button {
                    store.refreshStatus()
                } label: {
                    Label("Refresh", systemImage: "arrow.clockwise")
                }
                .help("Refresh the active run status")

                Button {
                    store.attachLatestRun()
                } label: {
                    Label("Attach Live", systemImage: "dot.radiowaves.left.and.right")
                }
                .help("Attach to the latest run folder")
            }
            ToolbarSpacer(.fixed, placement: .primaryAction)
            ToolbarItemGroup(placement: .primaryAction) {
                Button {
                    store.capturePerformanceProfile()
                } label: {
                    Label("Profile", systemImage: "speedometer")
                }
                .disabled(store.profilerIsCapturing)
                .help("Capture an app-readable Apple Silicon performance profile")

                Button {
                    store.setHardwarePreset("m5_throughput")
                } label: {
                    Label("M5 Throughput", systemImage: "cpu")
                }
                .help("Apply the M5 throughput training preset")

                Button {
                    if workerIsActive {
                        store.stopWorker()
                    } else {
                        store.startWorker()
                    }
                } label: {
                    Label(primaryRunLabel, systemImage: primaryRunSymbol)
                }
                .disabled(!canUsePrimaryRunButton)
                .buttonStyle(.glassProminent)
            }
        }
    }

    private var canUsePrimaryRunButton: Bool {
        if workerIsActive { return true }
        return store.canStartTraining
    }

    private var primaryRunLabel: String {
        workerIsActive ? "Stop" : "Start"
    }

    private var primaryRunSymbol: String {
        workerIsActive ? "stop.fill" : "play.fill"
    }

    private var workerIsActive: Bool {
        if store.workerState == .starting { return true }
        if case .running = store.workerState { return true }
        return false
    }
}

private struct TrainerWorkbenchDetail: View {
    @ObservedObject var store: MotionTrainerStore

    var body: some View {
        VStack(spacing: 0) {
            TrainerStatusStrip(store: store)
                .padding(.horizontal, 14)
                .padding(.top, 10)
                .padding(.bottom, 8)

            HStack(spacing: 0) {
                VStack(spacing: 0) {
                    ViewportPanel(store: store)
                        .frame(maxWidth: .infinity, maxHeight: .infinity)

                    Divider()

                    TimelinePanel(store: store)
                        .frame(height: 190)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)

                Divider()

                MetricsPanel(store: store)
                    .frame(minWidth: 320, idealWidth: 360, maxWidth: 420)
            }
        }
    }
}

private struct TrainerStatusStrip: View {
    @ObservedObject var store: MotionTrainerStore

    var body: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 10) { tiles }
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 160), spacing: 10)], spacing: 10) { tiles }
        }
        .padding(10)
        .motionGlassSurface(radius: 14)
        .accessibilityElement(children: .contain)
    }

    @ViewBuilder
    private var tiles: some View {
        TrainerStatusPill(
            title: "Worker",
            value: store.workerState.title,
            systemImage: workerSymbol,
            tint: workerTint
        )
        TrainerStatusPill(
            title: "Hardware",
            value: store.hardwareProfile.title,
            systemImage: "cpu",
            tint: .green
        )
        TrainerStatusPill(
            title: "Frame",
            value: store.performanceSummary.frameIsStale ? "stale" : "live",
            systemImage: "waveform.path.ecg",
            tint: store.performanceSummary.frameIsStale ? .orange : .green
        )
        TrainerStatusPill(
            title: "Run",
            value: store.runSnapshot.state,
            systemImage: "clock.arrow.circlepath",
            tint: .secondary
        )
    }

    private var workerSymbol: String {
        switch store.workerState {
        case .idle: return "pause.circle"
        case .starting: return "play.circle"
        case .running: return "checkmark.seal"
        case .stopped: return "stop.circle"
        case .failed: return "xmark.octagon"
        }
    }

    private var workerTint: Color {
        switch store.workerState {
        case .idle, .stopped: return .secondary
        case .starting: return .blue
        case .running: return .green
        case .failed: return .red
        }
    }
}

private struct TrainerStatusPill: View {
    let title: String
    let value: String
    let systemImage: String
    let tint: Color

    var body: some View {
        HStack(spacing: 8) {
            Image(systemName: systemImage)
                .symbolRenderingMode(.hierarchical)
                .foregroundStyle(tint)
                .frame(width: 22, height: 22)
            VStack(alignment: .leading, spacing: 1) {
                Text(title)
                    .font(.caption2.weight(.semibold))
                    .textCase(.uppercase)
                    .foregroundStyle(.secondary)
                Text(value)
                    .font(.caption.weight(.semibold))
                    .lineLimit(1)
            }
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .motionGlassSurface(radius: 10, tint: tint.opacity(0.08))
    }
}

private struct ControlPanel: View {
    @ObservedObject var store: MotionTrainerStore

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                Text("Neural Biped Trainer")
                    .font(.title2.weight(.semibold))

                CanonicalBipedSection(store: store)

                Picker("Policy", selection: $store.selectedMode) {
                    ForEach(TrainingMode.allCases) { mode in
                        Text(mode.title).tag(mode)
                    }
                }

                Picker("Run", selection: $store.selectedProfile) {
                    ForEach(WorkerRunProfile.allCases) { profile in
                        Text(profile.title).tag(profile)
                    }
                }
                Text(store.selectedProfile.detail)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)

                HardwareProfileSection(store: store)
                BodySection(settings: $store.body)
                PDSection(settings: $store.pd)
                TerrainSection(settings: $store.terrain)
                RewardSection(settings: $store.reward)
                CurriculumSection(settings: $store.curriculum)
                ControlCurriculumSection(settings: $store.curriculum)
                RandomizationSection(settings: $store.randomization)
                HyperparameterSection(settings: $store.hyperparameters)
            }
            .padding(18)
        }
    }
}

private struct HardwareProfileSection: View {
    @ObservedObject var store: MotionTrainerStore

    var body: some View {
        SectionGroup("M5 Runtime") {
            HStack(alignment: .center, spacing: 10) {
                Image(systemName: "cpu")
                    .font(.title3)
                    .foregroundStyle(.green)
                    .frame(width: 24)
                VStack(alignment: .leading, spacing: 3) {
                    Text(store.hardwareProfile.title)
                        .font(.headline)
                    Text("\(store.hardwareProfile.recommendedRolloutSteps) rollout / \(store.hardwareProfile.recommendedMinibatchSize) minibatch / \(store.hardwareProfile.recommendedRolloutEnvInstances) live envs / \(store.hardwareProfile.recommendedRolloutStepWorkers) workers")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
            }

            Picker("Preset", selection: Binding(
                get: { store.hardwareProfile.presetID },
                set: { store.setHardwarePreset($0) }
            )) {
                Text("Throughput").tag("m5_throughput")
                Text("Balanced").tag("m5_balanced")
                Text("Portable").tag("portable")
            }
            .pickerStyle(.segmented)

            Text("\(store.hardwareProfile.rolloutPolicyMode), MPS neural updates, CPU MuJoCo rollout stepping.")
                .font(.caption2)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}

private struct CanonicalBipedSection: View {
    @ObservedObject var store: MotionTrainerStore

    var body: some View {
        SectionGroup("Pre-run Gate") {
            HStack(alignment: .top, spacing: 10) {
                Image(systemName: store.canonicalBipedStatus.isFullHumanoidReady ? "checkmark.seal.fill" : "exclamationmark.triangle.fill")
                    .foregroundStyle(store.canonicalBipedStatus.isFullHumanoidReady ? .green : .orange)
                    .frame(width: 18)
                VStack(alignment: .leading, spacing: 4) {
                    Text(store.canonicalBipedStatus.statusTitle)
                        .font(.headline)
                    Text(store.canonicalBipedStatus.assetURI)
                        .font(.caption2.monospaced())
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                }
            }

            KeyValueRow("Config", store.canonicalBipedStatus.configHash)
            KeyValueRow("Skeleton", store.canonicalBipedStatus.skeletonHash)
            KeyValueRow("Physics", store.canonicalBipedStatus.physicsHash)
            KeyValueRow("Manifest", "\(store.canonicalBipedStatus.jointCount) joints / \(store.canonicalBipedStatus.segmentCount) segments / \(store.canonicalBipedStatus.trainingDOFCount) dof")

            Toggle("Explicitly ready for full humanoid pre-run", isOn: $store.explicitReadyForFullRun)
                .disabled(!store.fullHumanoidReady)
                .toggleStyle(.checkbox)

            Button {
                store.refreshCanonicalBipedStatus()
            } label: {
                Label("Refresh Canonical Biped", systemImage: "arrow.clockwise")
            }
        }
    }
}

private struct KeyValueRow: View {
    let title: String
    let value: String

    init(_ title: String, _ value: String) {
        self.title = title
        self.value = value
    }

    var body: some View {
        HStack(alignment: .firstTextBaseline) {
            Text(title)
                .foregroundStyle(.secondary)
            Spacer(minLength: 8)
            Text(value)
                .font(.caption.monospaced())
                .lineLimit(1)
                .truncationMode(.middle)
        }
        .font(.caption)
    }
}

private struct BodySection: View {
    @Binding var settings: BodyEditorSettings

    var body: some View {
        SectionGroup("Body") {
            LabeledSlider("Height", value: $settings.height, range: 1.45...2.15, suffix: "m")
            LabeledSlider("Mass", value: $settings.mass, range: 45...140, suffix: "kg")
            LabeledSlider("Leg Reach", value: $settings.legReach, range: 0.35...0.75, suffix: "m")
            Toggle("Symmetry", isOn: $settings.enforceSymmetry)
        }
    }
}

private struct PDSection: View {
    @Binding var settings: PDEditorSettings

    var body: some View {
        SectionGroup("PD Gains") {
            LabeledSlider("Hip", value: $settings.hipStiffness, range: 0.1...1.5)
            LabeledSlider("Knee", value: $settings.kneeStiffness, range: 0.1...1.5)
            LabeledSlider("Ankle Damping", value: $settings.ankleDamping, range: 0.05...1.2)
            LabeledSlider("Torque Limit", value: $settings.torqueLimit, range: 0.1...1.0)
        }
    }
}

private struct TerrainSection: View {
    @Binding var settings: TerrainEditorSettings

    var body: some View {
        SectionGroup("Terrain") {
            Picker("Profile", selection: $settings.profile) {
                ForEach(TerrainProfile.allCases) { profile in
                    Text(profile.title).tag(profile)
                }
            }
            LabeledSlider("Slope", value: $settings.slope, range: 0...0.8)
            LabeledSlider("Roughness", value: $settings.roughness, range: 0...1)
            LabeledSlider("Steps", value: $settings.obstacleDensity, range: 0...1)
            LabeledSlider("Compliance", value: $settings.compliance, range: 0...1)
            LabeledSlider("Outdoor Mix", value: $settings.outdoorTerrainWeight, range: 0...1)
        }
    }
}

private struct RewardSection: View {
    @Binding var settings: RewardEditorSettings

    var body: some View {
        SectionGroup("Rewards") {
            LabeledSlider("Velocity", value: $settings.velocityTracking, range: 0...2)
            LabeledSlider("Upright", value: $settings.uprightBalance, range: 0...2)
            LabeledSlider("Foot Slip", value: $settings.footSlipPenalty, range: 0...2)
            LabeledSlider("Energy", value: $settings.energyPenalty, range: 0...1)
            LabeledSlider("Overlay", value: $settings.overlayStability, range: 0...1)
        }
    }
}

private struct CurriculumSection: View {
    @Binding var settings: CurriculumEditorSettings

    var body: some View {
        SectionGroup("Curriculum") {
            LabeledSlider("Stage", value: $settings.level, range: 0...9)
            LabeledSlider("Episode", value: $settings.episodeSeconds, range: 4...30, suffix: "s")
            LabeledSlider("Promote", value: $settings.promotionThreshold, range: 0.2...1)
            Toggle("Auto Promote", isOn: $settings.autoPromote)
        }
    }
}

private struct ControlCurriculumSection: View {
    @Binding var settings: CurriculumEditorSettings

    var body: some View {
        SectionGroup("Control Curriculum") {
            Picker("Speed Tier", selection: $settings.controlSpeed) {
                ForEach(ControlSpeedTier.allCases) { tier in
                    Text(tier.title).tag(tier)
                }
            }
            .onChange(of: settings.controlSpeed) { _, newValue in
                settings.commandedSpeed = newValue.defaultSpeed
            }
            LabeledSlider("Speed", value: $settings.commandedSpeed, range: 0...4.5, suffix: "m/s")
            LabeledSlider("Crouch", value: $settings.crouchAmount, range: 0...1)
            LabeledSlider("Recovery", value: $settings.recoveryBias, range: 0...1)
            Toggle("Get-Up Recovery", isOn: $settings.allowGetUpRecovery)
            Toggle("Lateral", isOn: $settings.allowLateral)
            Toggle("Reverse", isOn: $settings.allowReverse)
        }
    }
}

private struct RandomizationSection: View {
    @Binding var settings: RandomizationEditorSettings

    var body: some View {
        SectionGroup("Randomization") {
            Toggle("Enabled", isOn: $settings.enabled)
            LabeledSlider("Mass", value: $settings.massJitter, range: 0...0.25)
            LabeledSlider("Friction", value: $settings.frictionJitter, range: 0...0.5)
            LabeledSlider("Impulse", value: $settings.impulseInterval, range: 2...20, suffix: "s")
        }
    }
}

private struct HyperparameterSection: View {
    @Binding var settings: HyperparameterEditorSettings

    var body: some View {
        SectionGroup("PPO") {
            LabeledSlider("Rollout", value: $settings.rolloutCount, range: 16...4096)
            LabeledSlider("Batch", value: $settings.batchSize, range: 64...65_536)
            LabeledSlider("LR", value: $settings.learningRate, range: 0.00005...0.001)
            LabeledSlider("Clip", value: $settings.clipEpsilon, range: 0.05...0.4)
            LabeledSlider("Entropy", value: $settings.entropyBonus, range: 0...0.05)
        }
    }
}

private struct SectionGroup<Content: View>: View {
    let title: String
    @ViewBuilder let content: Content

    init(_ title: String, @ViewBuilder content: () -> Content) {
        self.title = title
        self.content = content()
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(title)
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(.secondary)
            content
        }
        .padding(10)
        .motionGlassSurface(radius: 8)
    }
}

private struct LabeledSlider: View {
    let title: String
    @Binding var value: Double
    let range: ClosedRange<Double>
    let suffix: String

    init(_ title: String, value: Binding<Double>, range: ClosedRange<Double>, suffix: String = "") {
        self.title = title
        self._value = value
        self.range = range
        self.suffix = suffix
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack {
                Text(title)
                Spacer()
                Text(formattedValue)
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            Slider(value: $value, in: range)
        }
    }

    private var formattedValue: String {
        if suffix.isEmpty {
            return String(format: "%.3g", value)
        }
        return String(format: "%.3g %@", value, suffix)
    }
}

private struct ViewportPanel: View {
    @ObservedObject var store: MotionTrainerStore

    var body: some View {
        ZStack(alignment: .topLeading) {
            MetalViewport(snapshot: store.visualizerSnapshot)

            GlassEffectContainer(spacing: 10) {
                VStack(alignment: .leading, spacing: 6) {
                    Text(store.selectedMode.title)
                        .font(.headline.weight(.semibold))
                        .lineLimit(1)
                    Text(store.workerState.title)
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                    if let frame = store.liveMotionFrame {
                        Text("\(frame.bodyTransforms.count) bodies / frame \(frame.timestep)")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                        Text(postureSummary(frame))
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(store.performanceSummary.frameIsStale ? .orange : .secondary)
                            .lineLimit(1)
                    }
                    Text(store.frameStreamStatus)
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)
                        .lineLimit(1)

                    PerfStrip(store: store)

                    Picker("Visualizer", selection: Binding(
                        get: { store.performanceSettings.visualizerMode },
                        set: { store.setVisualizerMode($0) }
                    )) {
                        ForEach(VisualizerMode.allCases) { mode in
                            Text(mode.title).tag(mode)
                        }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()

                    HStack(spacing: 8) {
                        Button {
                            store.attachLatestRun()
                        } label: {
                            Label("Attach Live", systemImage: "dot.radiowaves.left.and.right")
                        }

                        Button {
                            store.startFrameStream()
                        } label: {
                            Label("Demo", systemImage: "figure.walk")
                        }
                    }
                    .buttonStyle(.glass)
                    .controlSize(.small)
                }
                .padding(12)
                .frame(width: 330, alignment: .leading)
                .motionGlassSurface(radius: 16)
            }
            .padding(14)
        }
    }

    private func postureSummary(_ frame: LiveMotionFrame) -> String {
        let pelvisZ = frame.bodyTransforms.first(where: { $0.name == "pelvis" })?.position.dropFirst(2).first
        let headZ = frame.bodyTransforms.first(where: { $0.name == "head" })?.position.dropFirst(2).first
        let comZ = frame.centerOfMass.dropFirst(2).first
        let posture = (pelvisZ ?? 0) > 0.55 && (headZ ?? 0) > 1.10 ? "upright" : "fallen/low"
        return String(
            format: "%@ pelvis %.2fm head %.2fm COM %.2fm",
            posture,
            pelvisZ ?? 0,
            headZ ?? 0,
            comZ ?? 0
        )
    }
}

private struct PerfStrip: View {
    @ObservedObject var store: MotionTrainerStore

    var body: some View {
        HStack(spacing: 8) {
            PerfPill("FPS", "\(store.performanceSettings.targetFPS)")
            PerfPill("Status", ageLabel(store.performanceSummary.statusAgeSeconds), isStale: store.performanceSummary.statusIsStale)
            PerfPill("Frame", ageLabel(store.performanceSummary.frameAgeSeconds), isStale: store.performanceSummary.frameIsStale)
            PerfPill("Source", store.performanceSummary.frameSource.title)
        }
        .font(.caption2.monospacedDigit())
    }

    private func ageLabel(_ age: Double?) -> String {
        guard let age else { return "n/a" }
        return String(format: "%.1fs", age)
    }
}

private struct PerfPill: View {
    let title: String
    let value: String
    let isStale: Bool

    init(_ title: String, _ value: String, isStale: Bool = false) {
        self.title = title
        self.value = value
        self.isStale = isStale
    }

    var body: some View {
        HStack(spacing: 3) {
            Text(title)
                .foregroundStyle(.secondary)
            Text(value)
                .foregroundStyle(isStale ? .orange : .primary)
        }
        .padding(.horizontal, 6)
        .padding(.vertical, 3)
        .motionGlassSurface(radius: 6)
    }
}

private struct MetricsPanel: View {
    @ObservedObject var store: MotionTrainerStore

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                Text("Run")
                    .font(.title3.weight(.semibold))

                Text(store.statusLine)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(6)

                ForEach(store.metrics) { metric in
                    HStack(spacing: 10) {
                        Image(systemName: metric.systemImage)
                            .frame(width: 18)
                            .foregroundStyle(.secondary)
                        VStack(alignment: .leading, spacing: 3) {
                            Text(metric.name)
                                .font(.headline)
                            Text(metric.trend)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                    Text(metric.value)
                        .font(.system(.title3, design: .monospaced).weight(.semibold))
                }
                .padding(10)
                .motionGlassSurface(radius: 8)
            }

                ProfilerPanel(store: store)

                SectionGroup("Checkpoints") {
                    Text(store.runSnapshot.bestCheckpointLabel)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Text(store.runSnapshot.exportBundleURL?.path(percentEncoded: false) ?? "No export bundle")
                        .font(.caption2.monospaced())
                        .foregroundStyle(.secondary)
                        .lineLimit(4)
                }

                if let preparedTrainingSummary = store.preparedTrainingSummary {
                    SectionGroup("Prepared Run") {
                        Text(preparedTrainingSummary)
                            .font(.caption2.monospaced())
                            .foregroundStyle(.secondary)
                            .lineLimit(4)
                    }
                }

                ReadinessPanel(store: store)
                ControlStatusPanel(store: store)
                FrameFieldsPanel(store: store)
            }
            .padding(18)
        }
    }
}

private struct ProfilerPanel: View {
    @ObservedObject var store: MotionTrainerStore

    var body: some View {
        SectionGroup("Profiler") {
            HStack(alignment: .center, spacing: 8) {
                Image(systemName: statusIcon)
                    .foregroundStyle(statusTint)
                    .frame(width: 16)
                VStack(alignment: .leading, spacing: 2) {
                    Text(statusTitle)
                        .font(.caption.weight(.semibold))
                    Text(store.profilerStatus)
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                        .lineLimit(3)
                }
                Spacer(minLength: 6)
                Button {
                    store.capturePerformanceProfile()
                } label: {
                    Image(systemName: "speedometer")
                }
                .disabled(store.profilerIsCapturing)
                .help("Capture performance profile")
            }

            if let report = store.profilerReport {
                KeyValueRow("Rollout Gain", gainLabel(report.performanceLock.rolloutGainVsSingleEnv))
                KeyValueRow("Frames/Update", integerLabel(report.performanceLock.rolloutFramesPerUpdate))
                KeyValueRow("Live FPS", decimalLabel(report.liveThroughput.framesPerSecond))
                KeyValueRow("Update/min", decimalLabel(report.liveThroughput.updatesPerMinute))
                KeyValueRow("MPS Update", msLabel(report.benchmark.mpsUpdateProbeMSMedian))
                KeyValueRow("CPU Env Step", msLabel(report.benchmark.cpuEnvStepMSMedian))
                KeyValueRow("Vector Pack", msLabel(report.benchmark.observationRewardVectorPackMSMedian))
                KeyValueRow("Report", report.reportPath ?? "latest_app_profile.json")
            } else {
                KeyValueRow("Rollout Gain", "pending")
                KeyValueRow("Report", "runs/neural_biped/profiles/latest_app_profile.json")
            }
        }
    }

    private var statusTitle: String {
        guard let report = store.profilerReport else {
            return store.profilerIsCapturing ? "Capturing" : "Not Captured"
        }
        return report.performanceLock.passed ? "Perf Lock Pass" : "Perf Lock Open"
    }

    private var statusIcon: String {
        guard let report = store.profilerReport else {
            return store.profilerIsCapturing ? "clock.arrow.circlepath" : "speedometer"
        }
        return report.performanceLock.passed ? "checkmark.seal.fill" : "exclamationmark.triangle.fill"
    }

    private var statusTint: Color {
        guard let report = store.profilerReport else {
            return store.profilerIsCapturing ? .blue : .secondary
        }
        return report.performanceLock.passed ? .green : .orange
    }

    private func gainLabel(_ value: Double?) -> String {
        guard let value else { return "n/a" }
        return String(format: "%.1fx", value)
    }

    private func integerLabel(_ value: Double?) -> String {
        guard let value else { return "n/a" }
        return String(format: "%.0f", value)
    }

    private func decimalLabel(_ value: Double?) -> String {
        guard let value else { return "n/a" }
        return String(format: "%.1f", value)
    }

    private func msLabel(_ value: Double?) -> String {
        guard let value else { return "n/a" }
        return String(format: "%.2f ms", value)
    }
}

private struct ControlStatusPanel: View {
    @ObservedObject var store: MotionTrainerStore

    var body: some View {
        SectionGroup("Control Readiness") {
            ForEach(store.controlCurriculumStatus) { item in
                HStack(alignment: .top, spacing: 8) {
                    Image(systemName: item.systemImage)
                        .frame(width: 16)
                        .foregroundStyle(.secondary)
                    VStack(alignment: .leading, spacing: 2) {
                        HStack {
                            Text(item.title)
                                .font(.caption.weight(.semibold))
                            Spacer()
                            Text(item.value)
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(.secondary)
                        }
                        Text(item.detail)
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                            .lineLimit(2)
                    }
                }
            }
        }
    }
}

private struct ReadinessPanel: View {
    @ObservedObject var store: MotionTrainerStore

    var body: some View {
        SectionGroup("Full Humanoid Readiness") {
            ForEach(store.readinessChecks) { check in
                HStack(alignment: .top, spacing: 8) {
                    Image(systemName: check.passed ? "checkmark.circle.fill" : "xmark.circle.fill")
                        .foregroundStyle(check.passed ? .green : .red)
                        .frame(width: 16)
                    VStack(alignment: .leading, spacing: 2) {
                        HStack {
                            Text(check.title)
                                .font(.caption.weight(.semibold))
                            Spacer()
                            Text(check.value)
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(.secondary)
                        }
                        Text(check.detail)
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                            .lineLimit(2)
                    }
                }
            }
        }
    }
}

private struct FrameFieldsPanel: View {
    @ObservedObject var store: MotionTrainerStore

    var body: some View {
        SectionGroup("Live Frame Fields") {
            ForEach(store.liveFrameFields) { field in
                HStack(alignment: .top, spacing: 8) {
                    Image(systemName: field.systemImage)
                        .frame(width: 16)
                        .foregroundStyle(.secondary)
                    VStack(alignment: .leading, spacing: 2) {
                        HStack {
                            Text(field.name)
                                .font(.caption.monospaced())
                            Spacer()
                            Text(field.value)
                                .font(.caption2.monospacedDigit())
                                .foregroundStyle(.secondary)
                        }
                        Text(field.detail)
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                            .lineLimit(2)
                    }
                }
            }
        }
    }
}

private struct TimelinePanel: View {
    @ObservedObject var store: MotionTrainerStore

    var body: some View {
        ViewThatFits(in: .horizontal) {
            HStack(alignment: .top, spacing: 18) {
                timelineControls
                    .frame(maxWidth: .infinity, alignment: .leading)

                Divider()

                commandGrid
                    .frame(width: 512, alignment: .trailing)
            }

            VStack(alignment: .leading, spacing: 12) {
                timelineControls
                commandGrid
            }
        }
        .padding(.horizontal, 18)
        .padding(.vertical, 12)
        .motionGlassSurface(radius: 0)
    }

    private var timelineControls: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Timeline")
                    .font(.headline)
                Spacer()
                Text("\(Int(store.selectedTimelineProgress * 100))%")
                    .font(.body.monospacedDigit())
                    .foregroundStyle(.secondary)
            }

            Slider(value: $store.selectedTimelineProgress)

            HStack(spacing: 0) {
                ForEach(store.timelineMarkers) { marker in
                    TimelineMarkerView(marker: marker)
                }
            }
        }
    }

    private var commandGrid: some View {
        LazyVGrid(columns: actionColumns, alignment: .trailing, spacing: 8) {
            ActionButton("Start Training", "play.fill", disabled: !store.canStartTraining, store.startWorker)
            ActionButton("Continue", "forward.fill", store.resumeWorker)
            ActionButton("Impulse", "bolt.fill", store.injectImpulse)
            ActionButton("Save", "square.and.arrow.down", store.saveCheckpoint)
            ActionButton("Pause", "pause.fill", store.pauseWorker)
            ActionButton("Stop", "stop.fill", store.stopWorker)
            ActionButton("Reset", "arrow.counterclockwise", store.resetEpisode)
            ActionButton("Promote", "checkmark.seal", store.promoteCheckpoint)
            ActionButton("Export", "square.and.arrow.up", store.exportPolicy)
            ActionButton("Validate", "checkmark.shield", store.validateExportBundle)
            ActionButton("Folder", "folder", store.openBundleFolder)
            ActionButton("CLI Status", "waveform.path.ecg", store.runStatusDiagnostic)
            ActionButton("Rewards", "slider.horizontal.3", store.applyRewardSettings)
            ActionButton("Foot Slip", "shoeprints.fill") { store.labelEpisode("foot_sliding") }
            ActionButton("Twitchy", "waveform.path") { store.labelEpisode("too_twitchy") }
            ActionButton("Bad Getup", "figure.fall") { store.labelEpisode("bad_getup") }
        }
    }

    private var actionColumns: [GridItem] {
        [
            GridItem(.fixed(122), spacing: 8, alignment: .trailing),
            GridItem(.fixed(122), spacing: 8, alignment: .trailing),
            GridItem(.fixed(122), spacing: 8, alignment: .trailing),
            GridItem(.fixed(122), spacing: 8, alignment: .trailing),
        ]
    }
}

private struct ActionButton: View {
    let title: String
    let systemImage: String
    let disabled: Bool
    let action: () -> Void

    init(_ title: String, _ systemImage: String, disabled: Bool = false, _ action: @escaping () -> Void) {
        self.title = title
        self.systemImage = systemImage
        self.disabled = disabled
        self.action = action
    }

    var body: some View {
        Button(action: action) {
            Label(title, systemImage: systemImage)
                .lineLimit(1)
                .frame(width: 122)
        }
        .disabled(disabled)
    }
}

private struct TimelineMarkerView: View {
    let marker: TimelineMarker

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(marker.label)
                .font(.caption.weight(.semibold))
            Text("\(marker.step)")
                .font(.caption2.monospacedDigit())
                .foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

private extension WorkerRunSnapshot {
    var bestCheckpointLabel: String {
        if let checkpoint = checkpoints.first {
            return "\(checkpoint.name) \(checkpoint.detail)"
        }
        return "No checkpoint promoted"
    }
}

private extension View {
    @ViewBuilder
    func motionGlassSurface(radius: CGFloat, tint: Color? = nil) -> some View {
        let shape = RoundedRectangle(cornerRadius: radius, style: .continuous)
        if let tint {
            background {
                Color.clear
                    .glassEffect(.regular.tint(tint).interactive(), in: shape)
            }
            .clipShape(shape)
        } else {
            background {
                Color.clear
                    .glassEffect(.regular.interactive(), in: shape)
            }
            .clipShape(shape)
        }
    }
}
