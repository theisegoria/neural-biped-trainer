import Foundation

/// Files that ship inside the kit.
public enum NeuralBipedKitResources {
    /// The canonical humanoid's description (bodies, joints, limits, masses), the first test character.
    public static var canonicalBipedURL: URL? {
        Bundle.module.url(forResource: "canonical_human_biped_v2", withExtension: "json")
    }
}
