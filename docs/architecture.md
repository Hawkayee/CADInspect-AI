# Location, orientation and dimension verification

## Implemented prototype boundary

```mermaid
flowchart LR
  Inputs[CAD, mask, mapping and reference] --> Adapter[Validate and hash inputs]
  Adapter --> Calibration[Landmarks and per-region review]
  Calibration --> Profile[Session settings or saved local profile]
  Target[Target photographs] --> Registration[Reference-to-target feature registration]
  Profile --> Registration
  Registration --> Gate[Geometry, visibility and coverage checks]
  Gate --> Evidence[Local appearance, gradient and edge evidence]
  Evidence --> Result[Present, absent appearance, uncertain or not observable]
  Result --> Exports[CSV, JSON and PNG overlays]
```

The dashboard keeps uploads and results in the active Streamlit session; an explicit profile save writes local input copies and review assertions to disk. The separate legacy workflow can also save profiles. Missing requires a reviewed empty exemplar and target visibility assertion; neither the heuristic decision rules nor the current supplied profiles have been validated as an industrial detector. The following sections are proposed future architecture, not functionality delivered by the prototype.

The current application is a 2D component-presence prototype, not a dimensional metrology system. A calibrated deployment needs camera intrinsics and lens distortion, fixed or tracked camera pose, a defined CAD coordinate system and verified physical references. Calibration must be repeated after camera or fixture movement and checked against traceable artefacts.

```mermaid
flowchart LR
  CAD[CAD geometry and tolerances] --> MODEL[Features and coordinate frames]
  CAM[Calibrated camera] --> IMG[Undistort and assess image quality]
  IMG --> REG[Register to datum features]
  MODEL --> REG
  REG --> MEASURE[Measure location and orientation]
  MODEL --> MEASURE
  MEASURE --> TOL[Apply tolerances and uncertainty budget]
  TOL --> REPORT[Pass / fail / review with evidence]
  REPORT --> STORE[Versioned audit and human review]
```

Use calibrated fiducials or stable machined datums and robust pose estimation. For planar features, a calibrated homography maps image pixels to the datum plane; compare detected feature centres and angles in that plane against CAD nominal values. Use shape fits for holes and edges, and calculate residuals with explicit units and tolerances. Require sufficient inliers, spatial coverage, reprojection error and uncertainty margins; otherwise request a new view or manual inspection. A part can be out of tolerance only when uncertainty and specification are accounted for; uncertainty crossing the limit requires review.

For a fixed camera, calibrate intrinsics and lens distortion with a traceable calibration target, then determine the camera-to-datum pose. On a flat datum plane, fit a homography from undistorted image coordinates to measured plane coordinates in millimetres. If perspective is negligible and the sensor is rectified, a measured scale `s = known_length_mm / measured_length_pixels` converts a pixel separation on that plane to millimetres. This scale is local to the calibrated setup and plane; use the full homography when perspective is significant. Compare each detected centre `(x, y)` and orientation with the matching CAD nominal in the same frame. Compute position deviation as the vector difference and its magnitude; compare dimensions and deviations with the specified limits, including the measurement uncertainty. Ambiguous detections, inadequate visibility or uncertainty overlapping a tolerance boundary require review rather than pass or fail.

```mermaid
flowchart LR
  MULTI[Multiple calibrated views / depth] --> RECON[3D reconstruction or depth filtering]
  CAD[3D CAD] --> ALIGN[Robust 3D registration to datums]
  RECON --> ALIGN
  ALIGN --> DEVIATION[Surface and feature deviations]
  DEVIATION --> GATE[Tolerance plus uncertainty decision]
```

For nonplanar surfaces use stereo, structured light, depth sensors or multiple calibrated views, with occlusion detection, 3D registration and coverage checks. Reflective fasteners and low texture can invalidate depth. A single uncalibrated photo cannot determine absolute dimensions, depth or full 3D orientation reliably: scale, lens distortion, perspective, occlusion and unknown viewpoint are confounded. Registration does not establish metrological accuracy. Deployment needs labelled measurements, camera and fixture validation, gauge repeatability studies, tolerance definitions, security and human review.
