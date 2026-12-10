#!/bin/bash
# Native Xcode build and app launch. Existing app/helper processes are preserved.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
MODE="${1:-run}"
case "$MODE" in
  run|--build-only|--debug|--logs|--telemetry|--verify) ;;
  *) echo "usage: $0 [--build-only|--debug|--logs|--telemetry|--verify]" >&2; exit 2 ;;
esac
APP_NAME="Neural Biped Studio"
if [[ "$MODE" != --build-only ]] && pgrep -x "$APP_NAME" >/dev/null; then
  echo "$APP_NAME is already running. Quit it when its work is safe before launching a rebuilt app." >&2
  exit 1
fi
# Regenerate from the established spec when XcodeGen is installed. The checked-in
# project also builds directly in Xcode without requiring XcodeGen.
if command -v xcodegen >/dev/null; then
  xcodegen generate
elif [[ ! -d "$APP_NAME.xcodeproj" ]]; then
  echo "Install XcodeGen to generate the Xcode project." >&2
  exit 1
fi
xcodebuild -project "$APP_NAME.xcodeproj" -scheme "$APP_NAME" \
  -configuration Debug -destination 'platform=macOS,arch=arm64' \
  -derivedDataPath "$ROOT_DIR/build/xcode" build
APP_BUNDLE="$ROOT_DIR/build/xcode/Build/Products/Debug/$APP_NAME.app"
case "$MODE" in
  --build-only) echo "Built $APP_BUNDLE" ;;
  --debug) lldb -- "$APP_BUNDLE/Contents/MacOS/$APP_NAME" ;;
  --logs)
    /usr/bin/open -n "$APP_BUNDLE"
    /usr/bin/log stream --info --style compact --predicate 'process == "Neural Biped Studio"'
    ;;
  --telemetry)
    /usr/bin/open -n "$APP_BUNDLE"
    /usr/bin/log stream --info --style compact --predicate 'subsystem == "io.github.theisegoria.neuralbipedstudio"'
    ;;
  --verify)
    /usr/bin/open -n "$APP_BUNDLE"
    for attempt in {1..20}; do
      pgrep -x "$APP_NAME" >/dev/null && exit 0
      sleep 0.25
    done
    echo "The app did not remain running after launch." >&2
    exit 1
    ;;
  run) /usr/bin/open -n "$APP_BUNDLE" ;;
esac
