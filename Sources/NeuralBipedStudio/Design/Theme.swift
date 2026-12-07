import AppKit
import SwiftUI

/// Design tokens: one place for spacing (8 pt grid), corner radii, the palette and motion. Views use these rather than
/// literal numbers or colours. Token names match Neural Cloth Studio's, so the two apps read as one family.
enum Theme {
    /// Spacing on an 8 pt grid (with a 4 pt half step for tight pairs).
    enum Space {
        static let hairline: CGFloat = 2
        static let tight: CGFloat = 4
        static let small: CGFloat = 8
        static let medium: CGFloat = 12
        static let regular: CGFloat = 16
        static let large: CGFloat = 24
        static let extraLarge: CGFloat = 32
        static let huge: CGFloat = 48
    }

    enum Radius {
        static let small: CGFloat = 8
        static let control: CGFloat = 14
        static let card: CGFloat = 22
        static let panel: CGFloat = 26
    }

    /// Fixed sizes that recur. Widths here are ideals or caps, never fixed widths that would truncate text.
    enum Size {
        static let rowIcon: CGFloat = 28
        static let sheetIcon: CGFloat = 30
        static let transportButton: CGFloat = 22
        /// A round control floating on the stage.
        static let stageControl: CGFloat = 28
        static let chartHeight: CGFloat = 150
        static let compactChartHeight: CGFloat = 110
        static let sheetWidth: CGFloat = 560
        static let contentMaxWidth: CGFloat = 860
    }

    /// Deep teal: the app's accent, lifted in dark appearance so it keeps its contrast.
    static let accent = Color(nsColor: NSColor(name: "NBSAccent") { appearance in
        appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
            ? NSColor(srgbRed: 0.33, green: 0.80, blue: 0.82, alpha: 1)
            : NSColor(srgbRed: 0.00, green: 0.47, blue: 0.53, alpha: 1)
    })

    /// The studio backdrop behind the stage and the welcome screen: always dark, because it frames a 3D stage.
    static let backdropCenter = Color(red: 0.15, green: 0.18, blue: 0.21)
    static let backdropEdge = Color(red: 0.04, green: 0.05, blue: 0.06)

    /// Status colours, always paired with a symbol and words so nothing is told by colour alone.
    static let good = Color.green
    static let caution = Color.orange
    static let bad = Color.red
    static let neutral = Color.secondary

    /// Chart series, the same colour everywhere a series is drawn (Training tab, compare view, stage pill).
    enum Chart {
        static let meanReturn = Theme.accent
        static let episodeLength = Color.indigo
        static let policyLoss = Color.purple
        static let valueLoss = Color.orange
        static let kl = Color.pink
        static let learningRate = Color.teal
        static let entropy = Color.mint
        static let samplesPerSecond = Color.blue
        static let evaluation = Color.green
        /// Reward terms take colours in the order they first appear in the run, so a term keeps its colour.
        static let rewardTerms: [Color] = [.teal, .orange, .purple, .green, .pink, .blue, .yellow, .red, .indigo, .mint, .brown, .cyan]
        /// Runs in the compare view, in selection order.
        static let runs: [Color] = [Theme.accent, .orange, .purple, .pink]

        static func rewardTerm(at index: Int) -> Color { rewardTerms[index % rewardTerms.count] }
        static func run(at index: Int) -> Color { runs[index % runs.count] }
    }

    enum Motion {
        static let standard = Animation.smooth(duration: 0.3)
        static let quick = Animation.snappy(duration: 0.2)
    }
}

extension View {
    /// The 3D stage (viewport and welcome backdrop) is always dark, so what floats on it uses the dark appearance in
    /// both system appearances: white text and glass that reads over the stage.
    func onStage() -> some View { environment(\.colorScheme, .dark) }

    /// `animation` unless Reduce Motion is on.
    func themeAnimation<V: Equatable>(_ animation: Animation = Theme.Motion.standard, value: V) -> some View {
        modifier(ReducedMotionAnimation(animation: animation, value: value))
    }
}

private struct ReducedMotionAnimation<V: Equatable>: ViewModifier {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    let animation: Animation, value: V
    func body(content: Content) -> some View { content.animation(reduceMotion ? nil : animation, value: value) }
}

/// `withAnimation` that honours Reduce Motion.
@MainActor func withThemeAnimation<R>(_ animation: Animation = Theme.Motion.standard, _ body: () throws -> R) rethrows -> R {
    if NSWorkspace.shared.accessibilityDisplayShouldReduceMotion { return try body() }
    return try withAnimation(animation, body)
}

// MARK: Liquid Glass, with flat fallbacks

extension EnvironmentValues {
    /// False only for offscreen renders (tests): Liquid Glass draws nothing outside a window, so surfaces and buttons
    /// fall back to flat fills there. The app always draws glass.
    @Entry var drawsGlass = true
}

extension View {
    /// A Liquid Glass control surface for the floating stage controls. Falls back to an opaque fill under Reduce
    /// Transparency and draws a stronger edge under Increase Contrast.
    func glassSurface<S: Shape>(_ shape: S, clear: Bool = false, interactive: Bool = false) -> some View {
        modifier(GlassSurface(shape: shape, clear: clear, interactive: interactive))
    }

    /// `.glass`, or `.glassProminent` for the screen's primary action.
    func glassButton(prominent: Bool = false) -> some View { modifier(GlassButton(prominent: prominent)) }
}

private struct GlassSurface<S: Shape>: ViewModifier {
    @Environment(\.drawsGlass) private var drawsGlass
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency
    @Environment(\.colorSchemeContrast) private var contrast
    let shape: S, clear: Bool, interactive: Bool

    func body(content: Content) -> some View {
        if drawsGlass && !reduceTransparency {
            content
                .glassEffect(clear ? .clear : interactive ? .regular.interactive() : .regular, in: shape)
                .overlay { if contrast == .increased { shape.stroke(Color.primary.opacity(0.5), lineWidth: 1) } }
        } else {
            content
                .background(fill, in: shape)
                .overlay(shape.stroke(Color.primary.opacity(contrast == .increased ? 0.5 : 0.12), lineWidth: 1))
        }
    }

    private var fill: Color {
        if reduceTransparency { return colorScheme == .dark ? Color(white: 0.16) : Color(white: 0.96) }
        return colorScheme == .dark ? Color.white.opacity(clear ? 0.04 : 0.10) : Color.white.opacity(clear ? 0.35 : 0.82)
    }
}

private struct GlassButton: ViewModifier {
    @Environment(\.drawsGlass) private var drawsGlass
    let prominent: Bool

    func body(content: Content) -> some View {
        switch (drawsGlass, prominent) {
        case (true, true): content.buttonStyle(.glassProminent)
        case (true, false): content.buttonStyle(.glass)
        case (false, true): content.buttonStyle(.borderedProminent)
        case (false, false): content.buttonStyle(.bordered)
        }
    }
}

/// The deep studio gradient behind the stage and the welcome screen, extended under the sidebar and inspector.
struct StudioBackdrop: View {
    var body: some View {
        RadialGradient(colors: [Theme.backdropCenter, Theme.backdropEdge], center: .init(x: 0.5, y: 0.42),
                       startRadius: 40, endRadius: 900)
            .ignoresSafeArea()
            .backgroundExtensionEffect()
            .accessibilityHidden(true)
    }
}
