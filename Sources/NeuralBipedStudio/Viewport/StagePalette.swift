import AppKit
import SwiftUI
import simd

/// The stage's colours, all in sRGB. The figure is one restrained family of warm greys: left limbs lean slightly
/// cool, right limbs slightly warm, hands and feet a step darker, so it reads as one character whose sides can still
/// be told apart. Overlays use the Okabe–Ito colour-blind-safe set, each paired with a distinct shape.
enum StagePalette {
    /// Cool slate studio surround used by both live and recorded views.
    static let backdropTop = SIMD3<Float>(0.067, 0.089, 0.128)
    static let backdropBottom = SIMD3<Float>(0.237, 0.296, 0.359)

    /// Ground near the character; it fades out to the backdrop with distance.
    static let ground = SIMD3<Float>(0.255, 0.317, 0.375)
    static let gridMajor = SIMD3<Float>(0.438, 0.548, 0.625)
    static let gridMinor = SIMD3<Float>(0.237, 0.296, 0.359)

    // Overlays (Okabe–Ito).
    static let contact = SIMD3<Float>(0.902, 0.624, 0.0)      // orange: dots and upward force arrows
    static let centerOfMass = SIMD3<Float>(0.80, 0.475, 0.655) // reddish purple: ball, ground ring and plumb line
    static let commanded = SIMD3<Float>(0.337, 0.706, 0.914)  // sky blue: commanded velocity arrow
    static let actual = SIMD3<Float>(0.941, 0.894, 0.259)     // yellow: actual velocity arrow
    static let push = SIMD3<Float>(0.835, 0.369, 0.0)         // vermillion: the push being dragged
    static let trail = SIMD3<Float>(0.92, 0.93, 0.96)         // white dots, fading with age
    static let selection = SIMD3<Float>(1.0, 0.86, 0.55)      // warm glow on the selected body

    /// Matte gray mannequin under the stage lights.
    static let skin = SIMD3<Float>(0.76, 0.76, 0.76)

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

    /// Where the studio wall is brightest, as fractions of the view from its top left: behind the figure, a little
    /// above the horizon.
    static let backdropGlowCenter = SIMD2<Float>(0.48, 0.43)
    /// How much lighter the wall is there, and how much darker the corners are.
    static let backdropGlow: Float = 0.113, backdropVignette: Float = 0.046

    /// The backdrop's colour at a point of the view (`x` and `y` from 0 at the top left to 1): a wall lit from the
    /// front, lighter behind the figure and falling off into the corners.
    static func backdrop(at p: SIMD2<Float>, aspect: Float) -> SIMD3<Float> {
        let base = backdropTop + (backdropBottom - backdropTop) * min(max(p.y, 0), 1)
        let d = (p - backdropGlowCenter) * SIMD2(max(aspect, 0.1), 1)
        let glow = backdropGlow * exp(-simd_length_squared(d) / 0.21)
        let corner = (p - SIMD2(0.5, 0.5)) * 2
        let vignette = backdropVignette * StageGeometry.smoothstep(0.55, 1.5, simd_length(corner))
        return base + SIMD3(0.72, 0.91, 1.0) * glow - SIMD3(repeating: vignette)
    }

    /// The backdrop as a SwiftUI view; it matches `backdrop(at:aspect:)`.
    static var backdrop: some View {
        Canvas(rendersAsynchronously: false) { context, size in
            let columns = 48, rows = 48
            let aspect = Float(size.width / max(size.height, 1))
            let cell = CGSize(width: size.width / CGFloat(columns), height: size.height / CGFloat(rows))
            for row in 0..<rows {
                for column in 0..<columns {
                    let p = SIMD2((Float(column) + 0.5) / Float(columns), (Float(row) + 0.5) / Float(rows))
                    // Half a point of overlap hides the seams between cells.
                    let rect = CGRect(x: CGFloat(column) * cell.width, y: CGFloat(row) * cell.height,
                                      width: cell.width + 0.5, height: cell.height + 0.5)
                    context.fill(Path(rect), with: .color(color(backdrop(at: p, aspect: aspect))))
                }
            }
        }
        .blur(radius: 12)
        .background(color(backdropBottom))
        .clipped()
    }
}
