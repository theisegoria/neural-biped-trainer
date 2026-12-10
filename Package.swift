// swift-tools-version: 6.2
// Neural Biped Studio: train physics-based locomotion policies for bipeds on Apple silicon.
// One third-party dependency: MuJoCo's C library (Apache 2.0), vendored as an arm64 XCFramework.
// MetalPerformanceShadersGraph for updates, Accelerate for CPU math, SwiftUI for the app.
import PackageDescription

let package = Package(
    name: "NeuralBipedStudio",
    platforms: [.macOS("27.0")],
    products: [
        .library(name: "NeuralBipedKit", targets: ["NeuralBipedKit"]),
        .executable(name: "neural-biped", targets: ["neural-biped"]),
        .executable(name: "NeuralBipedStudio", targets: ["NeuralBipedStudio"]),
    ],
    targets: [
        .binaryTarget(name: "CMuJoCo", path: "Vendor/MuJoCo/CMuJoCo.xcframework"),
        .target(name: "NeuralBipedKit", dependencies: ["CMuJoCo"],
                resources: [.copy("Resources/canonical_human_biped_v2.json")],
                swiftSettings: [.swiftLanguageMode(.v6)]),
        .executableTarget(name: "neural-biped", dependencies: ["NeuralBipedKit"], swiftSettings: [.swiftLanguageMode(.v6)]),
        .executableTarget(name: "NeuralBipedStudio", dependencies: ["NeuralBipedKit"], exclude: ["Resources"],
                          resources: [.copy("Shaders/StageSkin.metal")],
                          swiftSettings: [.swiftLanguageMode(.v6)]),
        // The app's models and offscreen renders of its screens; no window opens.
        .testTarget(name: "NeuralBipedStudioTests", dependencies: ["NeuralBipedStudio", "NeuralBipedKit"],
                    swiftSettings: [.swiftLanguageMode(.v6)]),
        .testTarget(name: "NeuralBipedKitTests", dependencies: ["NeuralBipedKit", "CMuJoCo"],
                    resources: [.copy("Fixtures")], swiftSettings: [.swiftLanguageMode(.v6)]),
    ]
)
