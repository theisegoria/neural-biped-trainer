#!/bin/bash
# Check a Developer ID export before submission and again after installation.
# No training, GUI, or uploads. Only execute a build from your own archive.
set -euo pipefail
fail() { printf 'check-distribution: %s\n' "$*" >&2; exit 1; }
usage='Scripts/check-distribution.sh [--notarized] "/path/to/Neural Biped Studio.app"'
notarized=false
if [[ ${1:-} == --notarized ]]; then notarized=true; shift; fi
[[ $# == 1 && -d $1 && ! -L $1 ]] || fail "$usage"
root="$(cd "$(dirname "$0")/.." && pwd -P)"
app="$(cd "$1" && pwd -P)"
res="$app/Contents/Resources"
cli="$app/Contents/MacOS/neural-biped"
dylib="$app/Contents/Frameworks/libmujoco.dylib"
value() { plutil -extract "$1" raw "$app/Contents/Info.plist"; }
[[ $(value CFBundleIdentifier) == io.github.theisegoria.neuralbipedstudio ]] || fail "Unexpected app identifier"
[[ $(value CFBundleExecutable) == 'Neural Biped Studio' ]] || fail "Unexpected app executable"
version="$(value CFBundleShortVersionString)"
codesign --verify --strict --deep "$app"
team=
for binary in "$app" "$cli" "$dylib"; do
    codesign --verify --strict "$binary"
    signature="$(codesign -d --verbose=4 "$binary" 2>&1)"
    [[ $signature == *'Authority=Developer ID Application:'* && $signature == *'Timestamp='* ]] ||
        fail "Expected a timestamped Developer ID signature on $binary"
    current="$(sed -n 's/^TeamIdentifier=//p' <<< "$signature")"
    [[ $current =~ ^[A-Z0-9]{10}$ && $current == "${team:-$current}" ]] || fail "Mismatched signing team"
    team="$current"
    if [[ $binary != "$dylib" ]]; then
        grep -Eq 'flags=0x[[:xdigit:]]+\(([^,]*,)*runtime[,)]' <<< "$signature" ||
            fail "Missing hardened runtime on $binary"
    fi
done
for binary in "$app/Contents/MacOS/Neural Biped Studio" "$cli" "$dylib"; do
    lipo -verify_arch arm64 "$binary"
    # The first line names the inspected file, often beneath the developer's home.
    # Only load commands describe locations needed at runtime.
    dependencies="$(otool -L "$binary" | sed '1d')"
    paths="$(otool -l "$binary" | awk '/cmd LC_RPATH/{getline; getline; sub(/^ *path /, ""); print}')"
    if grep -Eq '^[[:space:]]*/(Users|private|tmp|opt|usr/local)/' <<< "$dependencies"$'\n'"$paths"; then
        fail "Local runtime path in $binary"
    fi
done
for source in LICENSE NOTICE Vendor/MuJoCo/LICENSES_THIRD_PARTY.md; do
    cmp "$root/$source" "$res/${source##*/}"
done
for resource in Assets.car default.metallib ja.lproj/Localizable.strings \
    Bodies/{mannequin,male,female}.{nbsbody,nbsshade} \
    NeuralBipedStudio_NeuralBipedKit.bundle/Contents/Resources/canonical_human_biped_v2.json; do
    [[ -s "$res/$resource" && ! -L "$res/$resource" ]] || fail "Missing resource $resource"
done
ja="$res/ja.lproj/Localizable.strings"
for key in 'New Project' 'Training' 'Reference replay' 'Evaluation' 'Export'; do
    translation="$(plutil -extract "$key" raw "$ja")"
    [[ -n "$translation" && "$translation" != "$key" ]] || fail "Missing Japanese translation for $key"
done
if $notarized; then
    xcrun stapler validate "$app"
    spctl --assess --type execute --verbose=2 "$app"
fi
# Exercise the installed binary away from the source tree and its build products.
scratch="$(mktemp -d "${TMPDIR:-/tmp}/nbs-check.XXXXXXXX")"
cleanup() {
    if [[ $scratch == */nbs-check.???????? && -d $scratch && ! -L $scratch ]]; then
        rm -rf -- "$scratch"
    fi
}
trap cleanup EXIT
(
    cd "$scratch"
    [[ $("$cli" --version) == "neural-biped $version" ]] || fail "Helper version differs from the app"
    help="$("$cli" --help)"
    [[ $help == *reference-metrics* && $help == *demo* && $help == "$("$cli" -h)" && $help == "$("$cli" help)" ]] ||
        fail "Incomplete command list"
    if "$cli" unknown-command >/dev/null 2>&1; then fail "Accepted unknown command"; fi
    "$cli" inspect humanoid --json > body.json
    [[ $(plutil -extract kind raw body.json) == character ]] || fail "Cannot load the humanoid"
    "$cli" demo --out "Demo run" --scenario paused >/dev/null
    "$cli" inspect "Demo run" --json > run.json
    [[ $(plutil -extract kind raw run.json) == 'run folder' ]] || fail "Cannot inspect a demo run"
)
printf 'Verified Neural Biped Studio %s and its installed helper.\n' "$version"
