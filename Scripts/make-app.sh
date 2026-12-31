#!/bin/zsh
# Builds Neural Biped Studio.app (release) into ./build/ from the SwiftPM products, ad hoc signed:
#   Contents/MacOS/Neural Biped Studio   the app
#   Contents/MacOS/neural-biped          the training helper (HelperLocator looks next to the app executable first)
#   Contents/Frameworks/libmujoco.dylib  MuJoCo, found by both through @executable_path/../Frameworks
# Local builds are ad hoc signed without hardened runtime. HARDENED=1 requires
# SIGN_IDENTITY="Developer ID Application: Name (TEAMID)" for every nested binary.
set -euo pipefail
cd "${0:A:h}/.."
SIGN_IDENTITY="${SIGN_IDENTITY:--}"
if [[ "${HARDENED:-0}" == 1 && "$SIGN_IDENTITY" != "Developer ID Application: "* ]]; then
  echo 'HARDENED=1 requires SIGN_IDENTITY="Developer ID Application: Name (TEAMID)".' >&2
  echo 'Ad hoc signatures have no Team ID and cannot satisfy hardened library validation for MuJoCo.' >&2
  exit 2
fi
swift build -c release ${JOBS:+--jobs=$JOBS} --product NeuralBipedStudio
swift build -c release ${JOBS:+--jobs=$JOBS} --product neural-biped
BIN=$(swift build -c release --show-bin-path)
APP=build/"Neural Biped Studio.app"
MUJOCO=Vendor/MuJoCo/CMuJoCo.xcframework/macos-arm64/libmujoco.dylib

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Frameworks" "$APP/Contents/Resources/Sounds" "$APP/Contents/Resources/Bodies"
cp "$BIN/NeuralBipedStudio" "$APP/Contents/MacOS/Neural Biped Studio"
cp "$BIN/neural-biped" "$APP/Contents/MacOS/neural-biped"
cp "$MUJOCO" "$APP/Contents/Frameworks/libmujoco.dylib"
cp LICENSE NOTICE Vendor/MuJoCo/LICENSES_THIRD_PARTY.md "$APP/Contents/Resources/"
xcrun xcstringstool compile Sources/NeuralBipedStudio/Resources/Localizable.xcstrings \
  --output-directory "$APP/Contents/Resources" --serialization-format binary

# Run paths: drop the build machine's absolute paths SwiftPM adds, keep @loader_path, add the bundle's Frameworks.
for exe in "$APP/Contents/MacOS/Neural Biped Studio" "$APP/Contents/MacOS/neural-biped"; do
  for rpath in ${(f)"$(otool -l "$exe" | awk '/LC_RPATH/{getline; getline; sub(/^ *path /, ""); sub(/ \(offset [0-9]+\)$/, ""); print}')"}; do
    [[ "$rpath" == /* ]] && install_name_tool -delete_rpath "$rpath" "$exe"
  done
  otool -l "$exe" | grep -q '@executable_path/../Frameworks' || install_name_tool -add_rpath @executable_path/../Frameworks "$exe"
done

# Interface sound cues (Resources/Sounds/<cue>.caf or .wav); none yet is fine, the cues are then silent.
sounds=(Resources/Sounds/*.(caf|wav)(N))
(( ${#sounds} )) && cp $sounds "$APP/Contents/Resources/Sounds/"

# Modelled human bodies for the stage (Resources/Bodies/*.nbsbody) and their stored shading (*.nbsshade); without
# the bodies the stage generates every body, and without the shading it measures each body when first shown.
bodies=(Resources/Bodies/*.nbsbody(N) Resources/Bodies/*.nbsshade(N))
(( ${#bodies} )) && cp $bodies "$APP/Contents/Resources/Bodies/"

# Swift package resource bundles are needed by both the app and its embedded helper.
for resource_bundle in "$BIN"/*.bundle(N); do
  cp -R "$resource_bundle" "$APP/Contents/Resources/"
done

# Liquid Glass app icon: Icon Composer document -> asset catalog (layered icon) + Finder .icns.
xcrun actool Resources/NeuralBipedStudio.icon --compile "$APP/Contents/Resources" --platform macosx \
  --minimum-deployment-target 27.0 --app-icon NeuralBipedStudio --target-device mac \
  --output-partial-info-plist build/icon-partial.plist >/dev/null

# Info.plist from the project's template, with the build settings filled in.
sed -e 's/$(EXECUTABLE_NAME)/Neural Biped Studio/' \
    -e 's/$(PRODUCT_BUNDLE_IDENTIFIER)/io.github.theisegoria.neuralbipedstudio/' \
    -e 's/$(MARKETING_VERSION)/0.1.0/' -e 's/$(CURRENT_PROJECT_VERSION)/1/' \
    -e 's/$(MACOSX_DEPLOYMENT_TARGET)/27.0/' Support/Info.plist > "$APP/Contents/Info.plist"
plutil -lint "$APP/Contents/Info.plist" >/dev/null

# Sign inside out: the dylib, the helper, then the app.
signflags=()
[[ "${HARDENED:-0}" == 1 ]] && signflags=(--options runtime)
codesign --force --sign "$SIGN_IDENTITY" $signflags "$APP/Contents/Frameworks/libmujoco.dylib" >/dev/null
codesign --force --sign "$SIGN_IDENTITY" $signflags --identifier io.github.theisegoria.neural-biped "$APP/Contents/MacOS/neural-biped" >/dev/null
codesign --force --sign "$SIGN_IDENTITY" $signflags "$APP" >/dev/null
echo "built $APP"
