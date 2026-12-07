#!/usr/bin/env python3
"""XcodeGen does not yet infer Icon Composer's file type; mark the .icon reference (run after `xcodegen generate`)."""
from pathlib import Path
import re

project = Path(__file__).resolve().parent.parent / "Neural Biped Studio.xcodeproj/project.pbxproj"
source = project.read_text()
pattern = r'(isa = PBXFileReference; )(?:lastKnownFileType = [^;]+; )?(path = NeuralBipedStudio\.icon;)'
updated, count = re.subn(pattern, r'\1lastKnownFileType = folder.iconcomposer.icon; \2', source)
if count != 1:
    raise SystemExit(f"Expected one Icon Composer reference; found {count}")
project.write_text(updated)
