import SwiftUI

/// Projects and their runs. Select one run to open it, a project to set up its next run, or two to four runs to
/// compare them.
struct SidebarView: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        @Bindable var studio = studio
        @Bindable var library = studio.library
        let projects = library.visibleProjects
        let experiments = library.visibleExperiments
        List(selection: $studio.selection) {
            ForEach(projects) { project in
                // The project's own row is its heading: a section header above it would say the name twice.
                Section {
                    ProjectRow(project: project).tag(SidebarItem.project(project.name))
                    ForEach(project.runs) { run in
                        RunRow(run: run)
                            .padding(.leading, Theme.Space.medium)
                            .tag(SidebarItem.run(run.id))
                            .contextMenu { RunContextMenu(run: run) }
                    }
                }
            }
            if !experiments.isEmpty {
                Section("Experiments") {
                    ForEach(experiments) { pair in
                        ExperimentRow(pair: pair)
                            .tag(SidebarItem.experiment(pair.id))
                            .contextMenu {
                                Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([pair.url]) }
                            }
                    }
                }
            }
        }
        .listStyle(.sidebar)
        .searchable(text: $library.searchText, placement: .sidebar, prompt: Text("Search Runs"))
        .overlay { emptyState(projects, experiments) }
        .toolbar {
            ToolbarItem {
                Menu {
                    Picker("Sort By", selection: Binding(get: { library.sortOrder }, set: { library.sortOrder = $0; studio.settings.sortOrder = $0 })) {
                        ForEach(RunSortOrder.allCases) { Text($0.title).tag($0) }
                    }
                    .pickerStyle(.inline)
                } label: { Label("Sort", systemImage: "arrow.up.arrow.down") }
                .help(String(localized: "Sort runs"))
            }
        }
        .safeAreaInset(edge: .bottom) {
            HStack(spacing: Theme.Space.small) {
                Button { studio.showNewProject = true } label: {
                    Label("New Project", systemImage: "plus").frame(maxWidth: .infinity)
                }
                .help(String(localized: "Create a project to hold related runs (⇧⌘N)"))
                if studio.selectedRuns.count > 4 {
                    Text("Compare up to four runs").font(.caption).foregroundStyle(.secondary)
                }
            }
            .controlSize(.large)
            .buttonStyle(.bordered)
            .padding(Theme.Space.medium)
        }
    }

    @ViewBuilder private func emptyState(_ projects: [ProjectGroup], _ experiments: [ExperimentPair]) -> some View {
        if !studio.library.hasScanned {
            ProgressView().controlSize(.small)
        } else if projects.isEmpty && experiments.isEmpty {
            if studio.library.searchText.isEmpty {
                ContentUnavailableView {
                    Label("No Projects", systemImage: "figure.walk")
                } description: {
                    Text("Create a project, set it up, and train its first run.")
                }
            } else {
                ContentUnavailableView.search(text: studio.library.searchText)
            }
        }
    }
}

/// A project's row: its name and how many runs it holds.
struct ProjectRow: View {
    let project: ProjectGroup

    var body: some View {
        Label {
            VStack(alignment: .leading, spacing: Theme.Space.hairline) {
                Text(verbatim: project.name).font(.body.weight(.semibold)).lineLimit(1)
                Text(project.runs.count == 1 ? String(localized: "1 run") : String(localized: "\(project.runs.count) runs"))
                    .font(.caption).foregroundStyle(.secondary)
            }
        } icon: {
            Image(systemName: "folder.fill")
        }
        .padding(.vertical, Theme.Space.hairline)
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("project-row.\(project.name)")
        .accessibilityHint(Text("Select to set up the project's next run."))
    }
}

/// Actions for a run in the sidebar.
struct RunContextMenu: View {
    @Environment(StudioModel.self) private var studio
    let run: RunSummary

    var body: some View {
        Button("Show in Finder") { studio.revealInFinder(run) }
        Button("Duplicate Settings") { studio.duplicateSettings(of: run) }
        Divider()
        Button("Move to Trash…", role: .destructive) { studio.requestDeletion(run) }
            .disabled(run.state.isLive)
    }
}
