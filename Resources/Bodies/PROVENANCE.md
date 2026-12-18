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

## What the stage does to them when it loads them

The `.nbsbody` files are unchanged. `StageBodyAsset.prepareShading` (`Sources/NeuralBipedStudio/Viewport/StageSkinShading.swift`)
then, in memory:

- rounds each eyeball to the sphere that fits it (the modelled cornea and iris read as noise at the stage's scale; the
  iris and pupil are painted by the material instead);
- smooths the front of the pelvis into a plain mannequin form;
- reads how open each vertex is to its surroundings (its ambient occlusion within 12 cm) from `male.nbsshade` and
  `female.nbsshade`: `NBSSHADE`, the vertex count (UInt32), one byte a vertex.

The `.nbsshade` files are measured from the meshes after the two steps above, by
`NBS_GPU_TESTS=1 NBS_BAKE_BODY_SHADING=1 swift test -c release --filter bakesTheBodyShading`. Run it again after
changing a body, the eye or pelvis steps, or `StageOcclusion`; a test compares the stored values with the loaded ones.

The file layout is described in `Sources/NeuralBipedStudio/Viewport/StageBodyMesh.swift` (`StageBodyAsset`).

| File | SHA-256 |
|---|---|
| `male.nbsbody` | `0dee9da7075d679a6db3b6eb34a8220e9d4ef54a405fbd26f3d43ec1ef9b8840` |
| `female.nbsbody` | `81cfc73808afea1e91090865b9146093f43d557a7e7559e99148d19edd8a473e` |

## Articulated studio mannequin

`Scripts/build-mannequin.py` reads the joint endpoints from the CC0 male rig above. It builds
the shell, visor, collars, pivots, hands and boots from scratch. The 17,370 vertices form
34,232 triangles on 18 rigid links. The generator checks for open edges, inconsistent winding,
degenerate triangles and faces crossing link or material boundaries. These meshes affect the
viewport only. Training and contact tests use the original physics bodies.

Run `python3 Scripts/build-mannequin.py Resources/Bodies` from the repository root to regenerate
both files. The native app ships with them and requires no Python. The mannequin's
`NBSCOAT1` file contains a 32-bit little-endian vertex count after the eight-byte magic, followed
by two bytes per vertex for finish and shading. The human shading bake above does not produce it.

| File | SHA-256 |
|---|---|
| `mannequin.nbsbody` | `44a8325d6f379cbe3739179077271f0a44182487b7281aadb2d7463013635d42` |
| `mannequin.nbsshade` | `3cc047fd90870c8c37039b4d13ca5f5f03e620af4ff3648e124f1ad5946b0e76` |
