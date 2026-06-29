// swift-tools-version: 6.2

import PackageDescription

let package = Package(
    name: "EvoMotionTrainer",
    platforms: [
        .macOS(.v26)
    ],
    products: [
        .executable(
            name: "EvoMotionTrainer",
            targets: ["EvoMotionTrainer"]
        )
    ],
    targets: [
        .executableTarget(
            name: "EvoMotionTrainer"
        ),
        .testTarget(
            name: "EvoMotionTrainerTests"
        )
    ]
)
