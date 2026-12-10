import SwiftUI

/// The inspector: Setup, Training, Evaluation and Export for the selected run or project.
struct InspectorView: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        @Bindable var studio = studio
        VStack(spacing: 0) {
            Picker("Inspector", selection: $studio.inspectorTab) {
                ForEach(InspectorTab.allCases) { tab in
                    Label(tab.title, systemImage: tab.symbol).tag(tab)
                }
            }
            .pickerStyle(.segmented)
            .labelStyle(.titleOnly)
            .labelsHidden()
            .padding(.horizontal, Theme.Space.medium)
            .padding(.vertical, Theme.Space.small)
            .accessibilityLabel(Text("Inspector section"))
            Divider()
            content
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    @ViewBuilder private var content: some View {
        if studio.isComparing {
            ContentUnavailableView("Comparing Runs", systemImage: "square.split.2x1",
                                   description: Text("Select a single run to see its details."))
        } else if studio.currentRun == nil && studio.currentProject == nil {
            ContentUnavailableView("Nothing Selected", systemImage: "sidebar.leading",
                                   description: Text("Select a project or a run in the sidebar."))
        } else {
            switch studio.inspectorTab {
            case .setup: SetupTab()
            case .training: TrainingTab()
            case .evaluation: EvaluationTab()
            case .export: ExportTab().id(studio.session?.url)
            }
        }
    }
}

/// Shown in a run tab when only a project is selected.
struct NeedsRunPlaceholder: View {
    let title: LocalizedStringKey
    let symbol: String
    let message: LocalizedStringKey

    var body: some View {
        ContentUnavailableView(title, systemImage: symbol, description: Text(message))
    }
}
