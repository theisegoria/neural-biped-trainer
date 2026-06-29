#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-run}"
APP_NAME="Neural Biped Trainer"
APP_BUNDLE_NAME="Neural Biped Trainer"
BUNDLE_ID="dev.indietools.NeuralBipedTrainer"
CONFIGURATION="${EVO_MOTION_TRAINER_CONFIGURATION:-Release}"
if [[ "$MODE" == "--debug" || "$MODE" == "debug" ]]; then
  CONFIGURATION="${EVO_MOTION_TRAINER_CONFIGURATION:-Debug}"
fi
ARCH="${EVO_MOTION_TRAINER_ARCH:-arm64}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "$ROOT_DIR/../../.." && pwd)"
DERIVED_DATA="${EVO_MOTION_TRAINER_DERIVED_DATA:-/private/tmp/evo_motion_trainer_build_and_run}"
PROJECT="$ROOT_DIR/EvoMotionTrainer.xcodeproj"
SCHEME="EvoMotionTrainer"
BUILT_APP_BUNDLE="$DERIVED_DATA/Build/Products/$CONFIGURATION/$APP_NAME.app"
APP_BUNDLE="$REPO_ROOT/dist/$APP_BUNDLE_NAME.app"

usage() {
  echo "usage: $0 [run|--build-only|--debug|--logs|--telemetry|--verify]" >&2
}

stop_existing() {
  local pid
  while IFS= read -r pid; do
    [[ -n "$pid" ]] || continue
    kill "$pid" >/dev/null 2>&1 || true
  done < <(pgrep -x "$APP_NAME" 2>/dev/null || true)
  for _ in {1..50}; do
    if ! pgrep -x "$APP_NAME" >/dev/null 2>&1; then
      return
    fi
    sleep 0.1
  done
}

build_app() {
  xcodebuild \
    -project "$PROJECT" \
    -scheme "$SCHEME" \
    -configuration "$CONFIGURATION" \
    -derivedDataPath "$DERIVED_DATA" \
    ARCHS="$ARCH" \
    ONLY_ACTIVE_ARCH=YES \
    build
  test -d "$BUILT_APP_BUNDLE"
  find "$BUILT_APP_BUNDLE/Contents/MacOS" -type f ! -name "$APP_NAME" -delete
  rm -rf "$BUILT_APP_BUNDLE/Contents/Resources/tools"
  mkdir -p "$BUILT_APP_BUNDLE/Contents/Resources/tools"
  ditto "$ROOT_DIR/.." "$BUILT_APP_BUNDLE/Contents/Resources/tools/evo_motion_trainer"
  find "$BUILT_APP_BUNDLE/Contents/Resources/tools/evo_motion_trainer" -type d -name "__pycache__" -prune -exec rm -rf {} +
  codesign --force --sign - "$BUILT_APP_BUNDLE"
  mkdir -p "$(dirname "$APP_BUNDLE")"
  rm -rf "$APP_BUNDLE"
  ditto "$BUILT_APP_BUNDLE" "$APP_BUNDLE"
  xattr -cr "$APP_BUNDLE" 2>/dev/null || true
  codesign --force --sign - "$APP_BUNDLE"
}

open_app() {
  /usr/bin/open -n "$APP_BUNDLE" --args \
    --repo-root "$REPO_ROOT" \
    --hardware-profile "${EVO_MOTION_HARDWARE_PROFILE:-m5_mbp}" \
    --hardware-preset "${EVO_MOTION_HARDWARE_PRESET:-m5_throughput}"
}

case "$MODE" in
  --build-only|build-only)
    build_app
    printf 'Built %s (%s %s)\n' "$APP_BUNDLE" "$CONFIGURATION" "$ARCH"
    ;;
  run)
    stop_existing
    build_app
    open_app
    ;;
  --debug|debug)
    stop_existing
    build_app
    lldb -- "$APP_BUNDLE/Contents/MacOS/$APP_NAME"
    ;;
  --logs|logs)
    stop_existing
    build_app
    open_app
    /usr/bin/log stream --info --style compact --predicate "process == \"$APP_NAME\""
    ;;
  --telemetry|telemetry)
    stop_existing
    build_app
    open_app
    /usr/bin/log stream --info --style compact --predicate "subsystem == \"$BUNDLE_ID\""
    ;;
  --verify|verify)
    stop_existing
    build_app
    open_app
    sleep 1
    pgrep -x "$APP_NAME" >/dev/null
    printf 'Verified %s is running from %s (%s %s)\n' "$APP_NAME" "$APP_BUNDLE" "$CONFIGURATION" "$ARCH"
    ;;
  *)
    usage
    exit 2
    ;;
esac
