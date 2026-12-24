import NeuralBipedKit
import SwiftUI

/// Playback over the stage: the live view of a training run, or its recorded evaluation rollouts with a scrubber.
struct TransportBar: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        let live = studio.session?.displayState.isLive ?? false
        GlassEffectContainer(spacing: Theme.Space.small) {
            HStack(spacing: Theme.Space.small) {
                Picker("Source", selection: Binding(get: { studio.stageSource }, set: { studio.setStageSource($0) })) {
                    ForEach(StageSource.allCases) { Text($0.title).tag($0) }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .fixedSize()
                .disabled(!live && studio.stageSource == .recording)
                .padding(.horizontal, Theme.Space.small).padding(.vertical, Theme.Space.tight + Theme.Space.hairline)
                .glassSurface(.capsule)
                .accessibilityLabel(Text("Stage source"))
                .help(live ? String(localized: "Watch training live, or replay the recorded evaluations")
                           : String(localized: "The run is not training; the stage replays its recorded evaluations"))

                if studio.stageSource == .live { LiveControls() } else { RecordingControls(player: studio.player) }
            }
        }
        .frame(maxWidth: 760)
    }
}

/// Live: freeze the view, see that frames are arriving.
private struct LiveControls: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        let paused = studio.stage.isPaused
        Button { studio.stage.isPaused.toggle() } label: {
            Image(systemName: paused ? "play.fill" : "pause.fill")
                .frame(width: Theme.Size.transportButton, height: Theme.Size.transportButton)
        }
        .glassButton()
        .buttonBorderShape(.circle)
        .keyboardShortcut(.space, modifiers: [])
        .accessibilityLabel(paused ? Text("Resume view") : Text("Freeze view"))
        .help(paused ? String(localized: "Follow the live character again (Space)") : String(localized: "Freeze the view; training continues (Space)"))

        if let settings = studio.session?.settings, settings.task.terrain == .mixed {
            let order = BipedEnvironmentConfiguration.Terrain.trainingOrder
            let count = min(settings.budget.environmentCount, order.count)
            Picker("Watch surface", selection: Binding(get: { studio.stage.liveCourseSlot ?? 0 },
                                                        set: { studio.viewTrainingCourse($0) })) {
                ForEach(0..<max(0, count), id: \.self) { slot in
                    let surface = order[slot].flatMap { StudioRunSettings.TaskSettings.Terrain(rawValue: $0.rawValue) }
                    Text((surface ?? .flat).title).tag(slot)
                }
            }
            .labelsHidden()
            .pickerStyle(.menu)
            .fixedSize()
            .disabled(paused || studio.isBusy || studio.stage.liveCourseSlot == nil)
            .help("Watch another environment without changing training")
        }

        HStack(spacing: Theme.Space.small) {
            Image(systemName: statusSymbol).foregroundStyle(statusTint).accessibilityHidden(true)
            Text(statusText).font(.callout)
            Spacer(minLength: Theme.Space.small)
            if studio.viewer.framesReceived > 0 {
                Text("\(studio.viewer.framesReceived.formatted()) frames")
                    .font(.callout.monospacedDigit()).foregroundStyle(.secondary)
            }
        }
        .padding(.horizontal, Theme.Space.regular).padding(.vertical, Theme.Space.small + Theme.Space.hairline)
        .frame(minWidth: 220, maxWidth: .infinity)
        .glassSurface(.capsule)
        .accessibilityElement(children: .combine)
    }

    private var statusText: String {
        if studio.stage.isPaused { return String(localized: "Live view frozen") }
        return switch studio.viewer.status {
        case .connected: String(localized: "Live")
        case .connecting: String(localized: "Connecting to the training helper…")
        case .stopped: String(localized: "Not connected")
        }
    }

    private var statusSymbol: String {
        if studio.stage.isPaused { return "pause.circle" }
        return switch studio.viewer.status {
        case .connected: "dot.radiowaves.left.and.right"
        case .connecting: "antenna.radiowaves.left.and.right.slash"
        case .stopped: "wifi.slash"
        }
    }

    private var statusTint: Color { studio.viewer.status == .connected ? Theme.good : Theme.caution }
}

/// Recorded evaluations: play, scrub, step, speed.
private struct RecordingControls: View {
    @Bindable var player: RecordingPlayer

    var body: some View {
        let count = player.frameCount
        Button { player.togglePlayback() } label: {
            Image(systemName: player.isPlaying ? "pause.fill" : "play.fill")
                .frame(width: Theme.Size.transportButton, height: Theme.Size.transportButton)
        }
        .glassButton()
        .buttonBorderShape(.circle)
        .keyboardShortcut(.space, modifiers: [])
        .disabled(count < 2)
        .accessibilityLabel(player.isPlaying ? Text("Pause") : Text("Play"))
        .help(player.isPlaying ? String(localized: "Pause (Space)") : String(localized: "Play the recorded evaluations (Space)"))

        HStack(spacing: Theme.Space.medium) {
            if player.isLoading {
                ProgressView().controlSize(.small)
                Text("Loading the recording…").font(.callout).foregroundStyle(.secondary)
            } else if count == 0 {
                Text(player.loadError ?? String(localized: "No recorded evaluations yet"))
                    .font(.callout).foregroundStyle(.secondary).lineLimit(1)
            } else {
                VStack(alignment: .leading, spacing: 0) {
                    if let current = player.currentScenario {
                        Menu {
                            ForEach(player.recording.scenarios, id: \.firstPacket) { scenario in
                                Button(Formatting.plainWords(scenario.scenario)) {
                                    player.pause()
                                    player.seek(to: scenario.firstPacket)
                                }
                            }
                        } label: {
                            Text(verbatim: Formatting.plainWords(current.scenario))
                                .font(.caption.weight(.semibold)).lineLimit(1)
                        }
                        .menuStyle(.button).buttonStyle(.borderless)
                        .accessibilityLabel(Text("Evaluation scenario"))
                        .accessibilityValue(Text(verbatim: Formatting.plainWords(current.scenario)))
                        .help("Jump to the start of a recorded evaluation")
                    }
                    Slider(value: Binding(get: { Double(player.position) }, set: { player.pause(); player.seek(to: Int($0.rounded())) }),
                           in: 0...Double(max(count - 1, 1)))
                        .frame(minWidth: 120)
                        .layoutPriority(-1)
                        .accessibilityLabel(Text("Frame"))
                        .accessibilityValue(Text("\(player.position + 1) of \(count)"))
                        .help(String(localized: "Scrub the recording (⌥⌘← and ⌥⌘→ step one frame)"))
                }
                Text(verbatim: player.currentTime.formatted(.number.precision(.fractionLength(2))) + " s")
                    .font(.callout.monospacedDigit()).foregroundStyle(.secondary)
                    .accessibilityHidden(true)
                Menu {
                    Picker("Speed", selection: $player.speed) {
                        ForEach([0.25, 0.5, 1.0, 2.0], id: \.self) { Text(verbatim: "\($0.formatted())×").tag($0) }
                    }
                    .pickerStyle(.inline)
                } label: {
                    Text(verbatim: "\(player.speed.formatted())×").font(.callout.monospacedDigit())
                }
                .menuStyle(.button).buttonStyle(.borderless).fixedSize()
                .accessibilityLabel(Text("Playback speed"))
            }
        }
        .padding(.horizontal, Theme.Space.regular).padding(.vertical, Theme.Space.small + Theme.Space.hairline)
        .frame(minWidth: 220, maxWidth: .infinity)
        .glassSurface(.capsule)
    }
}
