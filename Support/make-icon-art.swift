// Renders the placeholder app-icon art (an SF Symbol walker, white on transparent, 1024 px) for the Icon Composer
// document in Resources/NeuralBipedStudio.icon. Draws offscreen; opens no window.
//   swift Support/make-icon-art.swift Resources/NeuralBipedStudio.icon/Assets/Walker.png
import AppKit

let size = 1024
guard CommandLine.arguments.count == 2,
      let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: size, pixelsHigh: size, bitsPerSample: 8,
                                 samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
                                 bytesPerRow: 0, bitsPerPixel: 0),
      let symbol = NSImage(systemSymbolName: "figure.walk", accessibilityDescription: nil)?
          .withSymbolConfiguration(NSImage.SymbolConfiguration(pointSize: 620, weight: .semibold)
              .applying(.init(paletteColors: [.white])))
else {
    FileHandle.standardError.write(Data("usage: make-icon-art.swift <output.png>\n".utf8))
    exit(1)
}
NSGraphicsContext.saveGraphicsState()
NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
let s = symbol.size
symbol.draw(in: NSRect(x: (CGFloat(size) - s.width) / 2, y: (CGFloat(size) - s.height) / 2, width: s.width, height: s.height))
NSGraphicsContext.restoreGraphicsState()
guard let png = rep.representation(using: .png, properties: [:]) else { exit(1) }
try png.write(to: URL(fileURLWithPath: CommandLine.arguments[1]))
