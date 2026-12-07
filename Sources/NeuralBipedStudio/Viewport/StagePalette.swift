import AppKit
import SwiftUI
import simd

/// The stage's colours, all in sRGB. The figure is one restrained family of warm greys: left limbs lean slightly
/// cool, right limbs slightly warm, hands and feet a step darker, so it reads as one character whose sides can still
/// be told apart. Overlays use the Okabe–Ito colour-blind-safe set, each paired with a distinct shape.
enum StagePalette {
    /// Backdrop gradient, matching Neural Cloth Studio's `Theme.backdropTop` / `backdropBottom`.
    static let backdropTop = SIMD3<Float>(0.13, 0.13, 0.22)
    static let backdropBottom = SIMD3<Float>(0.04, 0.04, 0.07)

    /// Ground near the character; it fades out to the backdrop with distance.
    static let ground = SIMD3<Float>(0.105, 0.108, 0.135)
    static let gridMajor = SIMD3<Float>(0.215, 0.222, 0.265)
    static let gridMinor = SIMD3<Float>(0.150, 0.154, 0.188)

    // Overlays (Okabe–Ito).
    static let contact = SIMD3<Float>(0.902, 0.624, 0.0)      // orange: dots and upward force arrows
    static let centerOfMass = SIMD3<Float>(0.80, 0.475, 0.655) // reddish purple: ball, ground ring and plumb line
    static let commanded = SIMD3<Float>(0.337, 0.706, 0.914)  // sky blue: commanded velocity arrow
    static let actual = SIMD3<Float>(0.941, 0.894, 0.259)     // yellow: actual velocity arrow
    static let push = SIMD3<Float>(0.835, 0.369, 0.0)         // vermillion: the push being dragged
    static let trail = SIMD3<Float>(0.92, 0.93, 0.96)         // white dots, fading with age
    static let selection = SIMD3<Float>(1.0, 0.86, 0.55)      // warm glow on the selected body

    /// The body mesh: a warm, light clay, like a sculptor's figure.
    static let skin = SIMD3<Float>(0.90, 0.73, 0.63)

    /// Base colour of a collision shape by side and part.
    static func body(side: StageBodySide, part: StageBodyPart) -> SIMD3<Float> {
        let neutral: SIMD3<Float>
        switch part {
        case .torso: neutral = [0.74, 0.73, 0.71]
        case .head: neutral = [0.80, 0.79, 0.77]
        case .limb: neutral = [0.70, 0.69, 0.68]
        case .hand: neutral = [0.50, 0.50, 0.51]
        case .foot: neutral = [0.40, 0.40, 0.42]
        }
        switch side {
        case .center: return neutral
        case .left: return neutral * SIMD3(0.93, 0.97, 1.05)
        case .right: return neutral * SIMD3(1.05, 0.98, 0.92)
        }
    }

    static func nsColor(_ c: SIMD3<Float>, alpha: CGFloat = 1) -> NSColor {
        NSColor(srgbRed: CGFloat(c.x), green: CGFloat(c.y), blue: CGFloat(c.z), alpha: alpha)
    }

    static func cgColor(_ c: SIMD3<Float>, alpha: CGFloat = 1) -> CGColor {
        CGColor(srgbRed: CGFloat(c.x), green: CGFloat(c.y), blue: CGFloat(c.z), alpha: alpha)
    }

    static func color(_ c: SIMD3<Float>) -> Color {
        Color(.sRGB, red: Double(c.x), green: Double(c.y), blue: Double(c.z))
    }

    /// The overlay's colour.
    static func color(for overlay: StageOverlay) -> SIMD3<Float> {
        switch overlay {
        case .contacts: contact
        case .centerOfMass: centerOfMass
        case .velocity: commanded
        case .trail: trail
        }
    }

    /// The backdrop as a SwiftUI gradient.
    static var backdrop: LinearGradient {
        LinearGradient(colors: [color(backdropTop), color(backdropBottom)], startPoint: .top, endPoint: .bottom)
    }
}
