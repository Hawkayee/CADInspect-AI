# Geometric inspection: proposed architecture

This is a design only; the current application does not implement physical dimensional checks. See `architecture.md` for the data flow and 3D diagram.

- **Position:** establish CAD, fixture and camera frames from calibrated datums. Transform component centres into a common frame; compare displacement vectors with per-feature tolerances and registration uncertainty. Detect misplaced parts by assigning observed instances to expected instances one-to-one.
- **Orientation:** derive pose from identifiable edges or 3D features. Compare rotations modulo component symmetries (for example, periodic hexagonal orientation); report ambiguous symmetric poses for review.
- **Dimensions:** calibrate intrinsics and distortion, measure extrinsics, and use a known scale or planar homography only on the calibrated plane. Report physical units, calibration uncertainty, repeatability and tolerance decision rules. An uncalibrated single image does not supply reliable millimetres.
- **3D:** ingest STEP/STL/OBJ through a vetted geometry service, render calibrated views, fuse depth or multi-view point clouds, register to datums with robust ICP and evaluate surface distances and 6DoF pose. Validate coverage, reflectance, occlusion and outliers before tolerancing.

```mermaid
flowchart LR
  CAD[STEP STL OBJ] --> G[CAD features and tolerance model]
  Cameras[Calibrated cameras or depth] --> C[Distortion correction and reconstruction]
  G --> R[Datum based 2D or 3D registration]
  C --> R
  R --> M[Position orientation dimension estimates]
  M --> U[Uncertainty and tolerance comparison]
  U --> D[Pass fail or human review]
```
