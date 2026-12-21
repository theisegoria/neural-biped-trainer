# Neural Biped Studio — project instructions

## Hard rules: the code graph (owner, 2026-12-21)

Owner, 2026-12-21: "codebase memory and serena should be hard rules"; "they should be global and per-project rules,
also. they're universal". Later that day the owner dropped Serena and Context7: "change global and per project
Claude.md to just use codebase memory, and we can remove Serena from the system"; "No Serena or context 7". These repeat
the global `~/.claude/CLAUDE.md` rules and bind every session and agent here.

1. **Find code with the codebase memory graph first** (`search_graph`, `search_code`, `trace_path`,
   `get_architecture`). Never `grep`, `rg`, `find` or Glob over source files to locate a symbol, its definition, its
   callers or its readers.
2. **Read code with the graph's `get_code_snippet`.** Never `cat`, `sed -n`, `head`, `tail` or a whole-file Read of a
   source file to read a function.
3. **Before changing a symbol,** list its users with the graph (`trace_path` for callers, `search_code` for readers).
   The indexer skips files it crashed on (skip report under `~/.cache/codebase-memory-mcp/logs/`), so when it finds no
   users and a miss would matter, confirm with a text search under exception 3.
4. **Start each coding session** with a check that this project's graph exists and is current (`index_status`;
   `index_repository` if it is missing or stale), and after any re-index query a known symbol to confirm it is not empty.
5. **The only exceptions,** each stated in one line when used: text that is not code (docs, logs, build output,
   configuration); a ranged Read of lines the graph already located, in order to edit them; a question the graph was
   asked and could not answer, or a check after it found nothing where a miss would matter (say what it returned, then
   fall back). A shell hook enforces rules 1 and 2; its escape is a comment `# graph: <what it returned>`.
6. **Every subagent and workflow brief carries these rules in full.** If the graph is down, say so and fix or report
   it; do not fall back silently. Serena and Context7 are not used; do not name them in briefs.

## Subagents (owner, 2026-12-07; models revised 2026-12-14)

- **Subagents use Anthropic's defaults: no `model` and no `effort` on any Agent call or workflow agent, so each one
  inherits the session's model and reasoning level** (owner, 2026-12-14: "yes please, change that"). This matches the
  global `~/.claude/CLAUDE.md` "Subagent models" rule and retires the 7 December Opus 5.5 medium rule for this project.
- **The main session (Fable 5.2) does orchestration, planning and the difficult problems itself** (owner, 2026-12-07:
  "you (fable 5.2) for orchestration, planning, and difficult challenges").
  Delegate well-specified implementation, audits and searches; keep design decisions, integration, review of agent
  code before it lands, and anything hard in the main session.
- **The main session does UI/UX refactoring and redesign, and all 3D rendering work, itself** (owner, 2026-12-07:
  "if you need to refactor/redesign the UI/UX, do that yourself. and any 3D rendering work, do yourself"). Changes to
  views, layout, theme and interaction in `Sources/NeuralBipedStudio`, and to the stage in
  `Sources/NeuralBipedStudio/Viewport` (scene, materials, lighting, camera, overlays, capture), are not delegated.
  Agents may still write the non-visual code behind the app: models, clients, parsing and tests.
- Every agent prompt carries the usage rules: use the codebase-memory-mcp tools (`search_graph`, `get_code_snippet`,
  `trace_path`) for code discovery before grep/Read; read only targeted ranges; be economical.
- Only the agent named as the GPU user may run tests gated by `NBS_GPU_TESTS=1`, offscreen rendering included. Say
  so in every agent prompt.

## Product direction (owner, 2026-12-07)

- **macOS 27 native app with a redesigned UI**: "refactor the UI into a beautiful, native macOS 27 UI". Design
  language follows Neural Cloth Studio and Neural Texture Studio.
- **Native Swift training core, no Python in the product** (owner chose "Go native Swift" over keeping the Python
  worker). MuJoCo's C library is the one third-party dependency. The Python worker is reference only.
- **Optimise around Apple silicon**: "the ANE, plus the neural cores in the M5/M6 chips". The ANE runs inference only
  (no public training API), so device choices are made by benchmark, not assumed.
- **Fast, robust, self-correcting training** (owner: "as fast as possible, and quickly catch errors and adjust so it
  gets finished training results faster"; also robustness of the finished result). The metric is time to a policy
  that passes evaluation. Training changes are judged against it, with fault-injection tests for recovery paths.
- **More complex bipeds too** (owner: "on more complex bipeds, too"): nothing in the core may assume the canonical
  humanoid's joint count or layouts; speed and self-correction are tested on a zoo of harder characters.
- **Interface sounds come from ElevenLabs** (owner: "we can also use eleven labs for in-app audio effects"), through
  the connected ElevenLabs tools. Generations spend the owner's credits: generate once the cue list is final, never
  re-run a generation to retry, and record prompts and settings in `Resources/Sounds/PROVENANCE.md`.
- The plan is `docs/ROADMAP.md`; keep it current when a decision changes.

## Agents write the code (owner, 2026-12-07)

- "for max velocity, you can orchestrate ... agents to write all the code". Implementation goes to agents (session
  defaults since 2026-12-14, see Subagents above), each in its own git worktree with explicit file ownership. The main session writes the shared
  contracts (`Sources/NeuralBipedKit/Core`), reviews every diff, runs the GPU tests, merges into `main`, then deletes
  the branch and removes the worktree in the same turn.
- Agents build and run CPU tests. Tests that use the GPU (MPSGraph, Metal) are gated behind the environment variable
  `NBS_GPU_TESTS=1`. The main session runs them, or designates exactly one agent at a time to run small ones (networks
  up to 256 wide, a whole run under ~90 seconds); never two GPU users at once. Tests that touch the Neural Engine are
  gated behind `NBS_ANE_TESTS=1` and are run by the main session.
- Agents never change `Package.swift`, `Sources/NeuralBipedKit/Core`, `CLAUDE.md` or `docs/ROADMAP.md`; they report
  what they need changed.

## Code discovery

- Index the repository root as project **`neural-biped-studio`** (`index_repository`, mode `fast`). Re-index after
  merges. The Python reference is under `Reference/tools/evo_motion_trainer`; the indexer skips a folder named
  `tools`, so index that folder separately as **`neural-biped-reference`** when reading the reference.

## Layout and setup

- Origin: `https://github.com/theisegoria/neural-biped-trainer` (public, `main`). **Commit locally and push to GitHub
  as work lands** (owner, 2026-12-07: "as you go, commit locally and push publicly to github"). The repository is
  public: before each push, check the diff for secrets, personal details and machine-specific paths.
- **Release notes go with the pushes** (owner, 2026-12-07: "keep committing locally and pushing with release notes
  to GitHub"). `CHANGELOG.md` holds them, newest first. When a batch of work is pushed, add an entry (new, fixed,
  measured, known limits; plain statements, with what is unverified said so), tag it `v<version>` and publish the
  same text as a GitHub release (`gh release create`, `--prerelease` until a run passes evaluation). Small pushes
  between releases need no tag; they are folded into the next entry.
- `Sources/NeuralBipedKit` (library: `Core` contracts, `Character`, `Physics`, `Environment`, `Learning`, `Formats`,
  `Training`, `Evaluation`), `Sources/NeuralBipedStudio` (the app; `Viewport/StageView.swift` is the seam to the 3D stage),
  `Sources/neural-biped` (CLI and training helper), `Tests/NeuralBipedKitTests` (Swift Testing; fixtures in
  `Fixtures/`), `Vendor/MuJoCo/CMuJoCo.xcframework` (MuJoCo 3.17.0, arm64, from the official Python wheel;
  `import CMuJoCo`). Build with `swift build`; test with `swift test`. Deployment target macOS 27, Swift 6 mode.
- `Reference/tools/evo_motion_trainer`: the original Python worker and SwiftUI app, kept as the behaviour to match
  for mechanics (model, layouts, export contract), not for learning quality. Run its tests from `Reference/` with
  the main checkout's environment: `<repo>/.venv/evo_motion_py311/bin/python -m pytest tools/evo_motion_trainer/tests`.
  The environment is created by `Reference/tools/evo_motion_trainer/scripts/bootstrap_worker_env.sh` (its `ROOT_DIR`
  now resolves to `Reference/`; the existing `.venv` is at the repository root).
- `runs/`, `.venv/`, `.build/` and `dist/` are regenerable and are not backed up.
