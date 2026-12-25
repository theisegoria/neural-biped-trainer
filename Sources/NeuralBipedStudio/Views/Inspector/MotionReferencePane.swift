import Foundation
import NeuralBipedKit
import SwiftUI

/// Load the local copy, including references imported by the command-line tool.
struct MotionReferencePane: View {
    let replay: URL
    @State private var result: Result<MotionReview, Error>?

    var body: some View {
        Group {
            switch result {
            case nil:
                ProgressView("Reading motion…")
            case .failure(let error):
                ContentUnavailableView("Cannot read reference", systemImage: "exclamationmark.triangle",
                    description: Text(verbatim: error.localizedDescription))
            case .success(let review):
                MotionReviewForm(replay: replay, review: review)
            }
        }
        .task(id: replay) {
            let file = replay.appendingPathComponent("reference.nbref")
            let loaded = await Task.detached(priority: .userInitiated) {
                Result { try MotionReview(source: file) }
            }.value
            if !Task.isCancelled { result = loaded }
        }
    }
}

struct MotionReview: Sendable {
    let character: String
    let summary: ReferencePlayback.Summary
    let bands: [[Range<Int>]]

    init(source: URL) throws {
        let folder = source.deletingLastPathComponent()
        let summary: ReferencePlayback.Summary
        if source.lastPathComponent == "reference.nbref" {
            summary = try MotionLibrary.summary(in: folder)
        } else {
            summary = try ReferencePlayback.Summary(source: source)
        }
        self.summary = summary
        character = RunConfigurationMapping.character(in: folder) ?? CharacterRegistry.defaultName
        bands = [UInt8(1), UInt8(2)].map { bit in
            var runs = [Range<Int>]()
            var i = 0
            for end in summary.cuts {
                while i < end {
                    if summary.contacts[i] & bit == 0 { i += 1; continue }
                    let first = i
                    while i < end && summary.contacts[i] & bit != 0 { i += 1 }
                    runs.append(first..<i)
                }
            }
            return runs
        }
    }
}

struct MotionReviewForm: View {
    @Environment(StudioModel.self) private var studio
    let replay: URL
    let review: MotionReview
    @State private var draftBody: String?

    var body: some View {
        let info = review.summary
        Form {
            Section("Reference replay") {
                Label("Read-only motion", systemImage: "lock.fill")
                Text("The recording follows the imported poses. Training and evaluation use a separate run.")
                    .fixedSize(horizontal: false, vertical: true)
                    .foregroundStyle(.secondary)
                LabeledContent("Replay body", value: SetupForm.characterTitle(review.character))
                LabeledContent("Takes", value: info.cuts.count.formatted())
                LabeledContent("Frames", value: info.contacts.count.formatted())
                LabeledContent("Duration") { Text("\(info.duration, format: .number.precision(.fractionLength(2))) s") }
                LabeledContent("Horizontal travel") {
                    Text("\(info.distanceMetres, format: .number.precision(.fractionLength(2))) m")
                }
            }
            Section("Foot contacts") {
                ReferenceContactStrip(review: review)
            }
            Section("Reference stride") {
                if let stride = info.stride, let frames = info.strideFrames {
                    LabeledContent("Frames") { Text("\(frames.lowerBound + 1)–\(frames.upperBound)") }
                    Button("Show stride start", systemImage: "backward.end") {
                        studio.player.pause()
                        studio.player.seek(to: frames.lowerBound)
                    }
                    .disabled(studio.player.frameCount != info.contacts.count)
                    Text("Use the highlighted cycle to guide hip and knee motion. Review the new draft before training.")
                        .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    Picker("Training body", selection: Binding(
                        get: { draftBody ?? review.character }, set: { draftBody = $0 }
                    )) {
                        ForEach(ReferencePlayback.characters, id: \.self) { name in
                            Text(SetupForm.characterTitle(name)).tag(name)
                        }
                    }
                    .disabled(studio.isBusy)
                    Button("Create stride draft", systemImage: "plus") {
                        Task { await studio.draftMatching(stride, replay: replay, character: draftBody ?? review.character) }
                    }
                    .buttonStyle(.borderedProminent)
                    .disabled(studio.isBusy)
                } else {
                    Label("Replay only", systemImage: "info.circle")
                    Text("In Neural Motion Studio, mark a moving left–right–left step within one take and export again. Check the original contacts if steady feet left gaps.")
                        .fixedSize(horizontal: false, vertical: true)
                    if let issue = info.strideIssue {
                        Text(verbatim: issue).foregroundStyle(.secondary).font(.callout)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
        }
        .formStyle(.grouped)
        .monospacedDigit()
    }
}

/// The marker and slider change during playback. The contact drawing stays fixed.
private struct ReferenceContactStrip: View {
    @Environment(StudioModel.self) private var studio
    let review: MotionReview

    var body: some View {
        let p = studio.player
        let info = review.summary
        let count = info.contacts.count
        let frame = min(max(0, p.position), count - 1)
        let enabled = p.frameCount == count
        VStack(spacing: 6) {
            HStack(spacing: 8) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Left").frame(height: 20)
                    Text("Right").frame(height: 20)
                }
                .font(.callout)
                ContactBands(review: review)
                    .frame(height: 44)
                    .overlay {
                        GeometryReader { geometry in
                            Rectangle().fill(.primary).frame(width: 2)
                                .offset(x: (CGFloat(frame) + 0.5) / CGFloat(count) * geometry.size.width - 1)
                        }
                    }
                    .accessibilityHidden(true)
            }
            Slider(value: Binding(get: { Double(frame) }, set: { value in
                p.pause()
                p.seek(to: Int(value.rounded()))
            }), in: 0...Double(count - 1), step: 1) { Text("Frame") }
                .labelsHidden()
                .accessibilityValue(Text("\(frame + 1) / \(count)"))
                .disabled(!enabled)
            HStack {
                Text("\(frame + 1) / \(count)")
                Spacer()
                if enabled {
                    switch info.contacts[frame] {
                    case 1: Text("Left foot")
                    case 2: Text("Right foot")
                    case 3: Text("Both feet")
                    default: Text("No contact")
                    }
                }
            }
            .font(.caption)
        }
        .padding(.vertical, 4)
    }
}

private struct ContactBands: View {
    let review: MotionReview

    var body: some View {
        Canvas { context, size in
            let info = review.summary
            let unit = size.width / CGFloat(info.contacts.count)
            func rect(_ range: Range<Int>, y: CGFloat, height: CGFloat) -> CGRect {
                CGRect(x: CGFloat(range.lowerBound) * unit, y: y, width: max(1, CGFloat(range.count) * unit), height: height)
            }
            for (i, runs) in review.bands.enumerated() {
                let y = CGFloat(i) * 24
                context.fill(Path(CGRect(x: 0, y: y, width: size.width, height: 20)), with: .color(.secondary.opacity(0.12)))
                var bars = Path()
                for range in runs { bars.addRect(rect(range, y: y + 2, height: 16)) }
                context.fill(bars, with: .color(i == 0 ? .teal : .indigo))
            }
            if let range = info.strideFrames {
                context.stroke(Path(rect(range, y: 1, height: size.height - 2)), with: .color(.orange), lineWidth: 2)
            }
            for cut in info.cuts.dropLast() {
                context.fill(Path(CGRect(x: CGFloat(cut) * unit, y: 0, width: 1, height: size.height)),
                             with: .color(.secondary))
            }
        }
        .clipped()
    }
}
