import SwiftUI

/// The camera menu and overlay toggles, floating at the stage's top trailing corner.
struct StageControls: View {
    @Bindable var options: StageOptions

    var body: some View {
        GlassEffectContainer(spacing: Theme.Space.small) {
            HStack(spacing: Theme.Space.small) {
                Menu {
                    Picker("Camera", selection: $options.camera) {
                        ForEach(StageOptions.Camera.allCases) { camera in
                            Label(camera.title, systemImage: camera.symbol).tag(camera)
                        }
                    }
                    .pickerStyle(.inline)
                    Divider()
                    Button("Reset Camera") { options.resetCamera() }
                } label: {
                    Label(options.camera.title, systemImage: options.camera.symbol)
                        .font(.callout.weight(.medium))
                }
                .menuStyle(.button)
                .buttonStyle(.borderless)
                .fixedSize()
                .padding(.horizontal, Theme.Space.medium)
                .frame(height: Theme.Size.stageControl + 2 * Theme.Space.tight)
                .glassSurface(.capsule, interactive: true)
                .accessibilityLabel(Text("Camera"))
                .accessibilityValue(Text(options.camera.title))
                .help(String(localized: "Choose the camera (⌘1 to ⌘5); ⌘0 resets it"))

                HStack(spacing: Theme.Space.hairline) {
                    ForEach(StageOptions.Overlay.allCases) { overlay in
                        OverlayToggle(overlay: overlay,
                                      isOn: Binding(get: { options.isOn(overlay) }, set: { options.set(overlay, $0) }))
                    }
                }
                .padding(Theme.Space.tight)
                .glassSurface(.capsule)
                .accessibilityElement(children: .contain)
                .accessibilityLabel(Text("Overlays"))
            }
        }
    }
}

/// One overlay's on/off button. On is a filled, tinted disc with a white symbol; off is a quiet outline symbol, so
/// the state reads from shape and weight as well as colour.
private struct OverlayToggle: View {
    let overlay: StageOptions.Overlay
    @Binding var isOn: Bool
    @State private var isHovered = false

    var body: some View {
        Button { isOn.toggle() } label: {
            Image(systemName: overlay.symbol)
                .font(.system(size: 13, weight: isOn ? .semibold : .regular))
                .foregroundStyle(isOn ? AnyShapeStyle(.white) : AnyShapeStyle(.secondary))
                .frame(width: Theme.Size.stageControl, height: Theme.Size.stageControl)
                .background {
                    Circle().fill(isOn ? AnyShapeStyle(Theme.accent.opacity(0.85))
                                       : AnyShapeStyle(Color.white.opacity(isHovered ? 0.12 : 0)))
                }
                .contentShape(Circle())
        }
        .buttonStyle(.plain)
        .onHover { isHovered = $0 }
        .accessibilityLabel(Text(overlay.title))
        .accessibilityValue(Text(isOn ? "On" : "Off"))
        .accessibilityAddTraits(isOn ? [.isButton, .isSelected] : .isButton)
        .help(overlay.help)
    }
}
