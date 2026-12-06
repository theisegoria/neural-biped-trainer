import Testing
@testable import NeuralBipedStudio

@Suite struct PlaceholderTests {
    @Test @MainActor func stageModelStartsEmpty() {
        let stage = StageModel()
        #expect(stage.header == nil && stage.frame == nil)
    }
}
