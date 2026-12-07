# Modelled bodies: provenance

`male.nbsbody` and `female.nbsbody` are the realistic male and female bodies of **Human Base Meshes: Asset Bundle,
version 1.4.1**, by the Blender Studio and the Blender community.

- Source: `https://download.blender.org/demo/asset-bundles/human-base-meshes/human-base-meshes-bundle-v1.4.1.zip`
  (downloaded 2026-12-07, 50,643,039 bytes, SHA-256
  `811f43accbb31a88266d932f8f5563b2d13586fca0ba2693aad1f5fe582b3515`).
- Objects: `GEO-body_male_realistic` and `GEO-body_female_realistic`, each with its two eyes
  (`GEO-body_<sex>_realistic.eye.L` and `.eye.R`).
- Licence: the bundle's README says "All provided assets are public domain under the CC0 license." The `.blend` file
  also holds a leftover text block named `License` that describes a different asset (the Rain Rig) as CC BY 4.0,
  © Blender Foundation; it does not name these meshes. Blender Studio is credited here and in `NOTICE` either way.

## What was done to them

`Scripts/export-bodies.py`, run headless in Blender 5.2 with scripts in the file disabled:

```text
Blender -b --disable-autoexec --factory-startup human_base_meshes_bundle.blend --python Scripts/export-bodies.py -- <output folder>
```

- The multiresolution modifier at level 1 of 3 (43,434 vertices and 86,856 triangles a body, eyes included).
- Joints placed from the bundle's face sets (where the regions of the body meet), except the hips and shoulders,
  which are placed at 0.525 and 0.818 of stature because the face sets meet at the buttock fold and the armpit.
- Skin weights from Blender's automatic weights (bone heat) for an 18-bone rig: pelvis, abdomen, chest, head, and
  each side's upper arm, forearm, hand, thigh, shank, foot and toes. The three largest weights of each vertex are
  kept. The eyes go with the head.
- Converted to the stage's axes (x forward, y up, the figure's left at -z), soles at y = 0, metres.

The file layout is described in `Sources/NeuralBipedStudio/Viewport/StageBodyMesh.swift` (`StageBodyAsset`).

| File | SHA-256 |
|---|---|
| `male.nbsbody` | `0dee9da7075d679a6db3b6eb34a8220e9d4ef54a405fbd26f3d43ec1ef9b8840` |
| `female.nbsbody` | `81cfc73808afea1e91090865b9146093f43d557a7e7559e99148d19edd8a473e` |
