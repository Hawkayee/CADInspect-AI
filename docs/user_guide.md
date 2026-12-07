# Inspection and calibration guide

Start the dashboard with `.\.venv\Scripts\python.exe -m streamlit run app.py` on Windows. The default dataset is a generated synthetic example, clearly marked in the interface.

1. In **Inspection workspace**, select a local dataset or **Upload assembly**. For an uploaded assembly provide a CAD image, stencil mask, mapping JSON, reference photograph and target photograph. The reference must be manually checked; selecting a photograph does not make it known-good.
2. Open **Calibration and diagnostics**. Identify at least five widely spaced corresponding CAD/reference landmarks on the same physical plane and enter them in the first table. Enter at least three different, well-spread held-out pairs in the second table. Coordinates use original-image pixels after EXIF orientation. A previously prepared calibration JSON may also be loaded; if it contains source hashes, they must match the selected files.
3. Have a separate reviewer check the landmarks and the projected boundaries. Enter their name and check the independent-review box only after that review. Inspect the component boundary preview and adjust individual region translations if necessary. Mark each reviewed region and its reference presence in the table, then select **Apply calibration to this session**. If the global quality checks fail, the component-local path can still issue provisional appearance results where local and alternate-proposal checks agree; these require review.
4. If a separately reviewed empty-location photograph is available, select the corresponding component, upload the empty example, confirm its review and apply it. The program must be able to register that image and it must differ from the target. Do not use a visually altered target as proof of a physically empty location.
5. Return to the workspace. Select only components whose target locations you have personally confirmed visible in the selected target, then run inspection. Visibility is scoped to that photograph. Missing evidence requires both this assertion and a suitable reviewed empty exemplar.
6. Review warnings, statuses and overlays. Use the view, opacity, label, zoom and pan controls. **Component analysis** provides search, sorting, filtering, numeric evidence and a detail crop. Download the full-image annotated PNGs, CSV or JSON from the workspace; the display crop does not affect downloads.

Uploaded files, review assertions and results are kept in the current Streamlit session; use **Reset session** to clear them. The generated demo's reviewed geometry and empty location are known by construction and do not validate the real assessment data. See `limitations.md` for important qualifications.

The optional legacy workflow is available through `legacy_app.py`. The main dashboard also saves assisted profiles under `profiles/` when explicitly requested; that directory contains private inputs.

# Assisted component mapping

1. Start `python -m streamlit run app.py`, select the local dataset in **Inspection workspace**, and select its reference photograph and a target.
2. Open **Calibration and diagnostics**. Under **Assisted component mapping**, inspect the component ID, name, CAD crop and proposed reference region. Drag the corners of a new rectangle on the reference image when the proposal is wrong or absent. The keyboard-accessible percentage sliders provide another way to position a rectangle.
3. **Approve region** only if the selected reference region actually contains that component and it is visibly present. Use **Reject proposal** or **Skip component** when it cannot be identified. The buttons record an explicit operator decision; drawing alone does not approve it. Editing a previously approved rectangle requires a new approval. Components without CAD stencil pixels cannot be approved and are reported as not observable.
4. Use **Previous component** and **Next component** until the progress bar shows every component has a decision. Save the assembly profile. Profiles are local immutable snapshots in `profiles/` and contain the input imagery; the load button requires the active CAD, stencil, mapping and reference to match. Repeating the process for another dataset requires a separate profile.
5. After all components are decided and at least one is approved, use **Run all supplied photographs**. The app writes annotated CAD and target PNGs, component CSV/JSON reports and a batch CSV to a new `outputs/assisted_*` folder. **Run inspection on selected photograph** is available earlier, but unreviewed, skipped and rejected components remain uncertain.

These mappings are human assertions, not ground truth automatically established by the software. Photo registration and appearance decisions remain provisional; absent appearance does not prove physical absence. A manually selected rectangle is a comparison window. Where the CAD stencil is fragmented, the window is not a reconstructed component silhouette.

