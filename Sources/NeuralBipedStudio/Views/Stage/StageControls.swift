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
                }
                .menuStyle(.button)
                .buttonStyle(.borderless)
                .fixedSize()
                .padding(.horizontal, Theme.Space.medium).padding(.vertical, Theme.Space.small)
                .glassSurface(.capsule, interactive: true)
                .accessibilityLabel(Text("Camera"))
                .accessibilityValue(Text(options.camera.title))
                .help(String(localized: "Choose the camera (⌘1 to ⌘5); ⌘0 resets it"))

                HStack(spacing: Theme.Space.tight) {
                    ForEach(StageOptions.Overlay.allCases) { overlay in
                        Toggle(isOn: Binding(get: { options.isOn(overlay) }, set: { options.set(overlay, $0) })) {
                            Image(systemName: overlay.symbol).frame(width: Theme.Size.transportButton, height: Theme.Size.transportButton)
                        }
                        .toggleStyle(.button)
                        .buttonStyle(.borderless)
                        .foregroundStyle(options.isOn(overlay) ? AnyShapeStyle(.tint) : AnyShapeStyle(.secondary))
                        .accessibilityLabel(Text(overlay.title))
                        .help(overlay.title)
                    }
                }
                .padding(.horizontal, Theme.Space.small).padding(.vertical, Theme.Space.tight)
                .glassSurface(.capsule)
                .accessibilityElement(children: .contain)
                .accessibilityLabel(Text("Overlays"))
            }
        }
    }
}
