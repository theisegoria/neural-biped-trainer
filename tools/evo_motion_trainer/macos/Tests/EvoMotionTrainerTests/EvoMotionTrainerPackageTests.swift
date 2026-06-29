import Foundation
import XCTest

final class EvoMotionTrainerPackageTests: XCTestCase {
    func testPackageCarriesNativeTrainerSourcesAndProjectFiles() throws {
        let root = try packageRoot()
        let requiredPaths = [
            "Package.swift",
            "project.yml",
            "EvoMotionTrainer.xcodeproj/project.pbxproj",
            "Sources/EvoMotionTrainer/EvoMotionTrainerApp.swift",
            "Sources/EvoMotionTrainer/Services/MotionTrainerStore.swift",
            "Sources/EvoMotionTrainer/Services/WorkerProcessService.swift",
            "Sources/EvoMotionTrainer/Rendering/MetalViewport.swift",
            "Resources/Assets.xcassets/Contents.json",
            "Support/EvoMotionTrainerInfo.plist",
            "../canonical_biped/canonical_human_biped_v2.json",
            "script/build_and_run.sh",
        ]

        for relativePath in requiredPaths {
            XCTAssertTrue(
                FileManager.default.fileExists(atPath: root.appendingPathComponent(relativePath).path),
                "Missing expected EvoMotionTrainer package file: \(relativePath)"
            )
        }
    }

    func testAppBundleMetadataIsPublishable() throws {
        let root = try packageRoot()
        let projectSpec = try String(contentsOf: root.appendingPathComponent("project.yml"), encoding: .utf8)
        let buildScript = try String(contentsOf: root.appendingPathComponent("script/build_and_run.sh"), encoding: .utf8)
        let appSource = try String(
            contentsOf: root.appendingPathComponent("Sources/EvoMotionTrainer/EvoMotionTrainerApp.swift"),
            encoding: .utf8
        )
        let plistURL = root.appendingPathComponent("Support/EvoMotionTrainerInfo.plist")
        let data = try Data(contentsOf: plistURL)
        let plist = try XCTUnwrap(
            PropertyListSerialization.propertyList(from: data, format: nil) as? [String: Any]
        )

        XCTAssertTrue(projectSpec.contains("PRODUCT_BUNDLE_IDENTIFIER: dev.indietools.NeuralBipedTrainer"))
        XCTAssertTrue(projectSpec.contains("PRODUCT_NAME: Neural Biped Trainer"))
        XCTAssertTrue(buildScript.contains("BUNDLE_ID=\"dev.indietools.NeuralBipedTrainer\""))
        XCTAssertTrue(buildScript.contains("APP_NAME=\"Neural Biped Trainer\""))
        XCTAssertTrue(buildScript.contains("APP_BUNDLE_NAME=\"Neural Biped Trainer\""))
        XCTAssertTrue(buildScript.contains("APP_BUNDLE=\"$REPO_ROOT/dist/$APP_BUNDLE_NAME.app\""))
        let oldBundlePrefix = "com." + "evo" + "ar" + "ena"
        XCTAssertFalse(projectSpec.contains(oldBundlePrefix))
        XCTAssertFalse(buildScript.contains(oldBundlePrefix))
        XCTAssertTrue(appSource.contains("schedulePrimaryWindowRepair()"))
        XCTAssertTrue(appSource.contains("for delay in [0.0, 0.15, 0.5, 1.25]"))
        XCTAssertTrue(appSource.contains("repairPrimaryWindowFrameIfNeeded()"))
        XCTAssertTrue(appSource.contains("NSSize(width: 1180, height: 760)"))
        XCTAssertTrue(appSource.contains("NSSize(width: 1440, height: 920)"))
        XCTAssertTrue(appSource.contains("window.deminiaturize(nil)"))
        XCTAssertTrue(appSource.contains("window.minSize = minimumSize"))
        XCTAssertEqual(plist["CFBundleDisplayName"] as? String, "Neural Biped Trainer")
        XCTAssertEqual(plist["CFBundleName"] as? String, "Neural Biped Trainer")
        XCTAssertEqual(plist["LSApplicationCategoryType"] as? String, "public.app-category.developer-tools")
        XCTAssertEqual(plist["NSPrincipalClass"] as? String, "NSApplication")
    }

    func testRootViewUsesNativeLiquidGlassSurfaces() throws {
        let root = try packageRoot()
        let source = try String(
            contentsOf: root.appendingPathComponent("Sources/EvoMotionTrainer/Views/ContentView.swift"),
            encoding: .utf8
        )

        XCTAssertTrue(source.contains("GlassEffectContainer(spacing: 10)"))
        XCTAssertTrue(source.contains("Text(\"Neural Biped Trainer\")"))
        XCTAssertTrue(source.contains(".navigationTitle(\"Neural Biped Trainer\")"))
        XCTAssertTrue(source.contains(".frame(width: 330, alignment: .leading)"))
        XCTAssertTrue(source.contains("ViewThatFits(in: .horizontal)"))
        XCTAssertTrue(source.contains("commandGrid"))
        XCTAssertTrue(source.contains(".frame(width: 512, alignment: .trailing)"))
        XCTAssertTrue(source.contains("LazyVGrid(columns: actionColumns"))
        XCTAssertTrue(source.contains("GridItem(.fixed(122), spacing: 8, alignment: .trailing)"))
        XCTAssertTrue(source.contains("runs/neural_biped/profiles/latest_app_profile.json"))
        XCTAssertTrue(source.contains("TimelinePanel(store: store)"))
        XCTAssertTrue(source.contains(".glassEffect("))
        XCTAssertTrue(source.contains("ToolbarSpacer(.fixed, placement: .primaryAction)"))
        XCTAssertTrue(source.contains(".buttonStyle(.glassProminent)"))
        XCTAssertFalse(source.contains("tint: Color.black.opacity"))
        XCTAssertFalse(source.contains("Text(\"EvoMotionTrainer\")"))
        XCTAssertFalse(source.contains(".navigationTitle(\"EvoMotion\")"))
        XCTAssertFalse(source.contains(".navigationTitle(\"Motion Trainer\")"))
        XCTAssertFalse(source.contains(["runs", "evo_motion"].joined(separator: "/")))
        XCTAssertFalse(source.contains(".background(.regularMaterial)"))
    }

    func testTrainerRuntimePathsUseNeutralProductNamespace() throws {
        let root = try packageRoot()
        let workerSource = try String(
            contentsOf: root.appendingPathComponent("Sources/EvoMotionTrainer/Services/WorkerProcessService.swift"),
            encoding: .utf8
        )
        let storeSource = try String(
            contentsOf: root.appendingPathComponent("Sources/EvoMotionTrainer/Services/MotionTrainerStore.swift"),
            encoding: .utf8
        )
        let metalSource = try String(
            contentsOf: root.appendingPathComponent("Sources/EvoMotionTrainer/Rendering/MetalViewport.swift"),
            encoding: .utf8
        )

        XCTAssertTrue(workerSource.contains("runs/neural_biped"))
        XCTAssertTrue(storeSource.contains("runs/neural_biped"))
        XCTAssertTrue(metalSource.contains("Neural Biped viewport"))
        XCTAssertFalse(workerSource.contains(["runs", "evo_motion"].joined(separator: "/")))
        XCTAssertFalse(storeSource.contains(["runs", "evo_motion"].joined(separator: "/")))
        XCTAssertFalse(metalSource.contains("EvoMotion viewport"))
    }

    func testCanonicalBipedManifestUsesNeutralIdentity() throws {
        let root = try packageRoot()
        let manifest = try String(
            contentsOf: root.appendingPathComponent("../canonical_biped/canonical_human_biped_v2.json"),
            encoding: .utf8
        )

        XCTAssertTrue(manifest.contains("\"schema_id\":\"neural_biped_training_manifest_v001\""))
        XCTAssertTrue(manifest.contains("procedural://neural-biped/canonical-human-v2"))
        let nonNeutralProceduralFragments = manifest
            .components(separatedBy: "procedural://")
            .dropFirst()
            .filter { !$0.hasPrefix("neural-biped/") }
        XCTAssertTrue(nonNeutralProceduralFragments.isEmpty)
        XCTAssertFalse(manifest.contains("_bridge"))
    }

    func testPackageSourcesDoNotContainConflictCopies() throws {
        let root = try packageRoot()
        let contents = try FileManager.default.contentsOfDirectory(
            at: root,
            includingPropertiesForKeys: [.isRegularFileKey],
            options: [.skipsHiddenFiles]
        )

        let conflictCopyNames = contents
            .map(\.lastPathComponent)
            .filter { $0.contains(" 2.") || $0.contains(" 3.") || $0.contains(" 4.") }

        XCTAssertTrue(conflictCopyNames.isEmpty, "Unexpected conflict-copy files: \(conflictCopyNames)")
    }

    private func packageRoot() throws -> URL {
        var url = URL(fileURLWithPath: #filePath)
        while url.path != "/" {
            if url.lastPathComponent == "EvoMotionTrainerTests" {
                let root = url
                    .deletingLastPathComponent()
                    .deletingLastPathComponent()
                XCTAssertEqual(root.lastPathComponent, "macos")
                return root
            }
            url.deleteLastPathComponent()
        }
        throw XCTSkip("Could not locate EvoMotionTrainer package root from #filePath")
    }
}
