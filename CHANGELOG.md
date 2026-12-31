# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- **Live mineral and organic maps apply the batch band rules.** The map
  checks fit R², sharpness and storage thresholds, including the minimum
  width for each organic band. The job log names the failed rule. Long
  entries wrap when expanded and no longer push the map off screen.
  Class and domain layers no longer mark a below-threshold band as measured.
  The fits and stored bands are unchanged.
- **Hydration fits exclude channels struck in either exposure.** A hit
  with the laser off can leave a hole that distorts the fitted line.
  Screened O-H fits also require three fitted channels within half a
  band's width and a height of at least four standard errors. A channel
  shortage is reported as "O-H not measured." The Workbench lists each
  fitted band with its batch decision. The live map uses the batch fit,
  distinguishes measurement gaps and lists weak bands. Averages and
  Compare fits remain unscreened. Existing stored peaks do not change
  until a new fit is stored.
- **A failed O-H optimization is no longer reported as "no band."** The batch summary, the live map
  and the Workbench say that the point was not assessed, with or without screening.

- **The Scan Browser's "HDR" filter finds HDR scans.** The page asked for `hdr`, but the stored scan type
  is `HDR`, so the list was always empty. Links saved with the old value work too.
- **Opening a scan no longer writes to the database.** `GET /api/scans/{scan_id}/points`,
  `GET /api/map/layers/{scan_id}` and `POST /api/map/fit` stored the image coordinates they computed.
  They failed with a 500 on a read-only database, while another program held the write lock, and for
  one of two requests that opened the same scan for the first time at once. The coordinates are now
  computed on every request and never stored, and rows stored earlier are no longer read (the
  `map_display_coordinates` table stays). The web server keeps the workspace files it reads from object storage in
  memory (the 256 most recently used).
- **An `n_peaks` limit applies to its own fit only.** It was written into the shared configuration, so
  later automatic Raman fits in the same Python process kept the limit.
- **An override flag applies to its own command only.** `--model-selection`, `--trim-pct`, `--despike-method`
  and `--allow-missing-background` were written into the shared configuration, so later or overlapping
  commands and fits in the same Python process ran with them.

### Security

- **Locked dependencies updated to versions without the known vulnerabilities reported for the old
  ones.** In `requirements-lock.txt`: anyio 4.14.2, certifi 2026.11.20, cryptography 51.0.1, idna 3.22,
  mako 1.4.3, pillow 13.0.0, pyjwt 2.15.1, python-multipart 0.0.37, starlette 1.11.2, urllib3 2.8.1.
  The version ranges in `pyproject.toml` are unchanged.

## [7.1.5] - 2026-12-16

### Changed

- **Workbench stored-bands display hidden.** The "Stored bands at point N" panel and the dashed
  stored-bands trace on the spectrum (added in 7.1.4) are hidden: the trace was not drawn on the
  spectrum it was fitted to, and nothing in the interface related the stored bands to an
  interactive fit of the same point (issue #277). A link's `domain=` still starts the fit step in
  that domain but no longer draws stored bands. The `stored-bands` API route is unchanged.
- **Workbench batch-rules box hidden.** The "Batch rules at this point" box under a hydration fit
  (added in 7.1.4) is hidden until the Workbench can relate fit results to the batch more clearly
  (issue #277). The API still returns `hydration_batch_check`.
- **Workbench hydration fit refused at a flagged point.** As in the batch, a point that the
  rising-baseline rule flags is not assessed for hydration: the Workbench applies no fit there and
  shows "Rising baseline: hydration not assessed." The fit step sends `unbaselined_intensity` so
  the server can apply the rule.
- **Workbench hydration fit drawn as fitted.** The hydration fit models Gaussians plus a straight
  line over the fit range and subtracts nothing. The Workbench now draws the spectrum as posted,
  the fitted line as the baseline over the fit range, and the line plus the kept bands as the fit;
  each band's Gaussian is drawn on the line between the first and last fitted channels. The
  residual is drawn over the fit range only, in every domain.
- **Hydration fit response describes the curve drawn.** The model, the residual, `r_squared`, and
  each band's `fit_quality` and `quality` badge in a hydration fit response now come from the kept
  bands only: components the fit drops (below the minimum amplitude or display signal-to-noise, or
  merged into a neighbor) are not drawn. With no band kept, the fit drawn is the line and `r_squared` is null,
  so no R² is shown. The fit's own R² (all components, the value the batch's hydration gates use)
  is still returned in `hydration_batch_check.r2`. Batch fits and stored rows are unchanged.

### Fixed

- **Workbench plot title follows the selected point.** After opening a link to one point and then
  selecting another, the title kept the first point's number. It now names the selected point.
- **Workbench fluorescence fit drawn on its wavelength range.** A fluorescence fit's range is in nm,
  but the Workbench compared it with the Raman-shift values, so the fit curve was not drawn. The fit
  curve and the residual are now limited to the fit range on the axis the fit was made on, and on
  the wavelength axis the residual subplot shares the spectrum's x range.

### Upgrade notes
- **No schema change.** The database head stays `dba3f925e841`.
- **No change to the batch.** `services/`, `core/`, `models/` and `config.yaml` are unchanged,
  so batch fits, stored rows and `config_digest` are unchanged.

## [7.1.4] - 2026-12-13

### Added

- **Workbench hydration fit reports the batch's rules.** A hydration fit in the Workbench now also
  runs the rising-baseline rule, the pre-fit signal-to-noise gate, the fit R² gate and the storage
  gates of each band, and shows what the batch would have done: not assessed, not fitted, no band,
  or which bands it would store and why the others would not be. The fit itself is unchanged and
  still shows every band. The rule reads the row before the Workbench baseline step, which the
  client now sends as `unbaselined_intensity`. Response field `hydration_batch_check`.
- **Stored bands at a point.** `GET /api/scans/{scan_id}/points/{idx}/stored-bands` serves the
  stored Raman bands at one point with `kept_by`, `aicc_gain`, `step_p`, `fwhm_at_cap` and
  `cr_mask_review`. The Workbench lists them on a single-point view and can draw one domain's
  stored bands on the spectrum without refitting. The panel states that the database does not
  record whether a domain was assessed at a point.
  On a database held at a revision before those five fields were added (the public tier's may
  be at `b7e4f3a9c1d2`), the route selects only the columns the table has and lists the missing
  fields in `unavailable_fields`, and the Workbench names them.
- **Domain in Workbench links.** A `#/open` or Workbench link may carry
  `domain=minerals|organics|hydration`: the fit step starts in that domain and its stored bands
  are drawn.

### Upgrade notes
- **No schema change.** The database head stays `dba3f925e841`.
- **No change to the batch.** `services/`, `core/`, `models/` and `config.yaml` are unchanged,
  so batch fits, stored rows and `config_digest` are unchanged.

## [7.1.3] - 2026-12-07

### Upgrade notes
- **No schema change.** The database head stays `dba3f925e841`.
- **Stored rows.** With the detector on (the default), a refit writes no hydration rows, peak CSV
  or overlay for a point the rising-baseline rule flags; such a point is stored as not assessed
  (`oh_assessed` false) rather than as a point with no O-H band. Unflagged points are unchanged.
- **Outputs.** `R1_hydration_summary.csv` gains six columns and the fit's metadata adds
  `points_not_assessed`. The shipped configuration changes, so `config_digest` changes.
- **Restoring 7.1.2's fit.** Set `fitting.hydration_rising_baseline.enabled: false`.

### Added

- **Rising-baseline detector in the hydration fit, on by default (a two-part rule).** For each
  point the fit refits preprocessing's asPLS baseline B (the `preprocessing.baseline` settings) on
  its input before baseline subtraction. The rise is mean B over 2600-2800 cm⁻¹ minus mean B over
  750-950 cm⁻¹. A point is not assessed when both parts hold: the relative rise, rise / median B
  over 750-2800 cm⁻¹, is above 0.923, and the rise is above 2 × the channel noise of the spectrum
  above 750 cm⁻¹ (1.4826 × MAD of the channel differences / √2). Such a point keeps no hydration
  rows, peak CSV or overlay. The rule catches a baseline that rises steeply below the hydration
  window relative to its own level, including the low flank of a peak that reaches below
  2800 cm⁻¹; a hump confined above 2800 cm⁻¹, with no rise below it, is not caught. A gentle rise
  is not flagged however clean the spectrum, and a rise within twice the noise is not flagged
  however steep.
  `R1_hydration_summary.csv` gains `oh_assessed`, `b_lowA`, `rise_rel`, `rise_noise`,
  `rising_baseline_flagged` and `rising_baseline_note` for every point. `b_lowA`, the
  least-squares slope of B over 750-2800 cm⁻¹ per 1000 cm⁻¹ in noise units, is reported only; it
  does not decide the flag. A point that is not assessed has `oh_assessed` false, empty
  `oh_detected`, `oh_r2` and `oh_n_accepted`, and the note `skipped_rising_baseline`; it does not
  read as a point with no O-H band. The fit's metadata adds `points_not_assessed`.
  When a value is missing the note names why: the median of B is not positive
  (`baseline_level_not_positive`: no `rise_rel`), the noise is not positive
  (`noise_not_positive`), the spectrum has non-finite values (`non_finite_spectrum`), a window
  holds no channels or the range fewer than two (`range_too_few_channels`), or the fit read the
  baseline-subtracted file (`input_baselined`); such a point is not flagged and is assessed.
  Settings: `fitting.hydration_rising_baseline` (`enabled`, `rr_cut`, `rise_noise_min`,
  `range_cm1`, `start_window_cm1`, `end_window_cm1`, `noise_from_cm1`); `enabled: false` restores
  the previous fit, summary and metadata. A configuration without the block runs with the
  detector on. The shipped configuration changes, so `config_digest` changes.

## [7.1.2] - 2026-12-06

### Upgrade notes
- **No schema change.** The database head stays `dba3f925e841`.
- **Stored rows.** For a multishot reduction workspace, `n_points` is now counted from the spectra
  files rather than taken from `loupe.csv` `n_spectra`. Scans of those workspaces that failed to
  preprocess in 7.1.1 now preprocess, so a refit fits them and adds their rows. At ingest, a scan
  whose spectra files differ from `n_spectra` is stored with the file count and a note; a malformed
  spectra layout keeps `n_points` from `n_spectra`, is noted at ingest, and is refused in
  preprocessing. Other workspaces are unchanged.
- **Container startup.** With `PHASE_TIER` set, `SHERLOC_AUTH_MODE=dev` is refused at startup.

### Changed

- **The container's startup check refuses `SHERLOC_AUTH_MODE=dev` when `PHASE_TIER` is set.**
  Every deployment sets `PHASE_TIER`; local runs, the tests and the `contract-smoke` workflow
  leave it unset. The container does not start, and the check reports
  `config_check: SHERLOC_AUTH_MODE=dev is for local use and is refused when PHASE_TIER is set`.
- The dev-mode startup warning says that authentication is bypassed, without naming an
  authentication mode.
- The README's Docker example publishes the port on `127.0.0.1` only. SECURITY.md describes
  `SHERLOC_AUTH_MODE=dev` as local mode.

### Fixed

- **A multishot reduction workspace whose `loupe.csv` `n_spectra` disagrees with the number of
  spectra per region in its spectra files now preprocesses.** Some reductions
  (`*_median_all`, `*_sum_active_median_dark`, `*_sum_active_sum_dark`) keep `n_spectra` of the
  acquisition they reduce, for example 100, while each region of `activeSpectra.csv`,
  `darkSpectra.csv` and `darkSubSpectra.csv` holds two or three spectra. Preprocessing sliced the
  regions with `n_spectra` and failed (`Shape of passed values is (523, 11), indices imply
  (523, 100)`). The count is now read from the files' own region headers
  (`models/region_count.py`) by the raw and normalized restructuring (R1, fluorescence, R123), the
  raw active/dark plane loader, laser normalization, `validate_scan_data` and the Loupe ingest's
  `Scan.n_points`. When the files and `n_spectra` agree, which is every other workspace, nothing
  changes. When they differ, the file count is used, a `REGION COUNT MISMATCH` warning naming
  both numbers and the workspace is logged, and the same note is added to the preprocessing
  result's warnings (recorded in the run's preprocessing stage) and to the Loupe ingest's
  warnings. A spectra file whose regions hold different numbers of spectra, a file without three
  region headers, or spectra files that disagree with each other are refused. At ingest, which
  did not read the spectra layout before, such a file keeps `n_points` from `n_spectra` and is
  noted instead.

## [7.1.1] - 2026-12-01

### Upgrade notes
- **No schema change.** The database head stays `dba3f925e841`.
- **Stored rows.** A scan whose only Loupe workspace is in a two-sol folder failed to preprocess
  in 7.1.0 and is now fitted, so a refit adds its rows. Without `--skip-multishot-reductions`,
  `refit` selects the same scans as in 7.1.0; with it, the multishot reductions are not run and
  their stored rows are kept as they are.

### Added

- **`sherloc refit --skip-multishot-reductions`.** Leaves out the multishot reductions, the scans
  whose `product_role` is `canonical` or `alternate` (`*_sum_active_median_dark`,
  `*_sum_active_sum_dark`, `*_median_all`), which are processing variants of one multishot
  acquisition. The raw scan they reduce is still fitted, and union composites (`product_role`
  NULL, e.g. `cross`, `asterisk`) are not affected. The scans left out are listed in the `--json`
  result as `multishot_reductions_left_out` (sol, target, scan, scan id) and in the text summary;
  they are not run, and the rows they already hold are not changed. The option is part of the
  batch identity, so `--resume` requires it when the batch started with it. It combines with
  `--skip-sub-scans` and `--target`.

### Fixed

- **A Loupe workspace saved in a folder that spans two sols now resolves.** A workspace built
  from scans taken on two sols, such as the sol 1798 Pafuri Gate `lines` union of the sol 1798
  and sol 1800 line scans, is saved under `sol_1798_1800_colorized/`, not under either sol's own
  folder, so its scan could not be preprocessed or refit. The working-directory lookup now
  searches the sol's own folder first and, only when nothing there matches, every
  `sol_<a>_<b>[_*]` folder whose range includes the sol, with the same matching (including the
  verified Loupe typo aliases). A copy of a single-sol scan kept in a two-sol folder therefore
  never takes the place of the scan's own folder, and a scan that matches in more than one
  folder is refused rather than guessed.

## [7.1.0] - 2026-11-27

### Upgrade notes
- **Stored rows change at the next fit or re-store.** A `refit`, `persist-peaks` or any run that
  persists now stores Raman components with SNR from 2.0 to 3.0, and the batch hydration fit now
  fits points whose pre-fit statistic is from 2.0 to 3.0. Rows already in a database do not
  change until then. The web views, the accepted-peaks files and `pass_snr` still use 3.0. A
  reader of `fitted_peaks` that does not apply the display rule sees the new rows; filter on
  `snr >= 3.0` for Raman modalities to count as before.
- **No schema change.** The database head stays `dba3f925e841`.
- **Settings.** To store and fit as in 7.0.0, set `fitting.store_min_snr: 3.0` and
  `fitting.hydration_prefit_min_snr: 3.0`.

### Added

- `fitting.store_min_snr` sets the SNR a Raman component (minerals, organics, hydration) needs to
  be stored in `fitted_peaks`, apart from `fitting.min_snr`, which keeps setting the `pass_snr`
  flag, the accepted-peaks files and what the web views count as a shown peak. The bundled
  values are under Changed.
- `sherloc persist-peaks --store-min-snr <value>` re-stores a domain's components from the existing
  per-point peak tables at another floor, without refitting. The tables hold components down to
  `fitting.min_display_snr` (2.0). The FWHM gate is unchanged.

### Changed

- `fitting.store_min_snr` is 2.0 in the bundled configuration, equal to `fitting.min_display_snr`,
  the fit's own floor: every Raman component the fit reports (minerals, organics, hydration) that
  passes the other persistence gates is stored, including those with SNR from 2.0 to 3.0, by
  `refit`, `persist-peaks` and any run that persists. They keep their measured SNR. `fitting.min_snr` stays 3.0, so the `pass_snr` flag,
  the accepted-peaks files and what the web views count are unchanged. The FWHM gate, the
  hydration R² gate (`hydration_r2_min` 0.25), the rule that a hydration point needs one accepted
  component and the fluorescence `snr_threshold` are unchanged. The bundled configuration hash
  changes.
- The batch hydration pre-fit gate has its own setting, `fitting.hydration_prefit_min_snr`, 2.0 in
  the bundled configuration: a point is fitted when the maximum of its line-subtracted O-H window
  is at least 2.0 times its noise (before: `hydration_min_snr`, 3.0). Without the key the gate uses
  `hydration_min_snr`, as before. `hydration_min_snr` stays 3.0 and keeps setting the `pass_snr`
  flag of hydration components and the map's hydration fit.
- The scan list's `has_fitted_peaks`, the map's layers and the Raman side of
  `FittingService.query_co_occurrences` count a stored Raman component only when its SNR is at
  least `fitting.min_snr`; `query_co_occurrences` takes `min_snr` to set another value. Rows of other modalities and rows without an SNR count as
  before. With the bundled settings, stored Raman components with SNR from 2.0 to 3.0 are not counted.

## [7.0.0] - 2026-11-27

### Upgrade notes
- **Breaking changes for command-line, web API and Python callers.** The
  `sherloc extract-training` and `sherloc identify point` commands and the
  `POST /api/identify` endpoint have been removed. Fit responses and hydration
  result rows no longer carry the cosmic-ray veto fields. The removed Python
  functions and types are listed under Removed. Code that used them must keep
  its own copy or pin 6.0.1. Older configurations still load: the settings for
  the removed features are ignored.
- **Existing databases need one migration before data commands run.** This
  release adds Alembic revision `dba3f925e841` (one nullable column,
  `fitted_peaks.fwhm_at_cap`). Data commands on an older database stop with the
  schema message and print the fix: back up the database, then
  `PHASE_DATABASE_PATH=/path/to/your/phase.db alembic upgrade head`. Existing
  peaks keep a NULL mark until their scans are refit. Container operators
  deploy the image before upgrading the database, as for `a4d795f0a25e`.
- **Reprocessing changes hydration rows.** Hydration fits use a new baseline,
  component-count selection and noise estimate (see Changed). The bundled
  configuration hash changes.

### Changed

- Batch hydration now measures noise at each point from 2000–2100 cm⁻¹ after subtracting a
  straight line fitted in that interval. It uses the previous 2800–3000 cm⁻¹ estimate when
  fewer than three channels are available. More marginal hydration peaks pass the threshold
  for storage on reprocessing. The bundled configuration hash changes.

- Map and Workbench hydration fits now measure noise the same way as batch hydration, subtracting a least-squares line over 2000–2100 cm⁻¹. Despiking, baseline correction and mask settings are unchanged.

- Hydration fits now fit a straight baseline together with the Gaussian components and choose the
  component count by AICc. Batch hydration writes the same per-point size log and selection marks
  as minerals and organics G. The new `fwhm_at_cap` field records whether a hydration width lies
  within 1 cm⁻¹ of its upper bound (300 cm⁻¹ by default). Reprocessing changes hydration rows.
  Fits in other domains are unchanged. A change in the hydration row count can renumber later
  entries in the combined review table.

### Removed
- Fluorescence fitting now always uses the agnostic Gaussian fit. Detecting a
  group 1a band no longer adds a candidate 1a/1b doublet with a prescribed
  amplitude ratio. The default fit gives the same peaks, group assignments,
  and output fields. The bundled configuration has a new hash.
  Older configurations that select `fluorescence_fitting.strategy: hypothesis`
  still load and now produce agnostic fits. The fit API ignores a supplied
  `strategy` field. Python callers of `fit_fluorescence_spectrum` should omit
  `strategy`, `agnostic_r2_threshold`, and `doublet_ratio_range`.
- Fluorescence fits no longer score group assignments against Raman peaks at
  the same point. Newly fitted peaks have NULL `assignment_confidence` in the
  database and an empty `cooccurrence_confidence` field in the accepted-peaks
  CSV. The Python functions `score_cooccurrences` and `aggregate_co_occurrences`
  have been removed. Fluorescence groups and fitted peak parameters are unchanged.
- Removed `sherloc extract-training` and `FittingService.extract_training_jsonl`,
  which wrote fitted peaks and generated phase labels to JSONL. The export's
  `detect_doublets` helper and `DoubletRecord` type were also removed.
  Peak fits and backfill results are unchanged. Older configurations still load
  with `doublet_snr_threshold`, `doublet_separation_range`, or `doublet_ratio_range`
  under `fluorescence_fitting`. Removing these unused defaults changes the configuration hash.
- The Workbench Evidence Desk and Evidence Rail, including pinned trace comparisons,
  experimental candidate rankings, abstention results and identification exports.
  The `POST /api/identify` endpoint and `sherloc identify point` command have been
  removed. The reference list no longer returns a candidate method binding.
  The server ignores `evidence_desk`, `identification` and `references.template_ids`
  in older feature policies. To retain custom native
  reference download limits, move `max_concurrency` and `timeout_seconds` into
  `references`. Spectrum fits are unchanged.
- The hydration cosmic-ray veto, off by default, has been removed. The shipped
  configuration produces the same fits and has a new configuration hash.
  The fitter ignores `fitting.hydration_cr_veto` in older configurations.
  The fit response and hydration result rows no longer include `cr_vetoed`, `cr_veto_flags`,
  `cr_mask_hit`, `cr_amplitude_drop_ratio`, or `fwhm_floor_pinned`.
  The report script `scripts/hydration_cr_veto_report.py` has also been removed.

### Fixed

- ACI image downloads from the PDS archive now keep a response only if it is an image file. The
  body must start with a VICAR or PDS3 label, must not declare a text or HTML content type, and
  must match its declared length. Before, any HTTP 200 response was saved under the `.IMG` name,
  including an archive error page, and was never fetched again. A cached ACI file that is not an
  image file is now deleted and fetched again.

- **The downgrade of `4f638701cf7c` keeps both `fit_modality` triggers.**

## [6.0.1] - 2026-11-25

### Changed

- The Workbench no longer shows the anomalous-pixels overlay control. The overlay code and the `GET /api/spectra/anomalous-pixels` route remain.
- The Workbench References box text has been replaced.
- The Model Selection dropdowns now start on AICc. F-test remains available.

## [6.0.0] - 2026-11-24

### Upgrade notes
- **Breaking changes for web API and Python callers.** The anomalous-pixel
  route is now `GET /api/spectra/anomalous-pixels` (the old
  `/api/spectra/badpix` path is not served), with schema version `2.0.0`,
  the list field `anomalous_pixels` and items `{position, channel, table}`.
  The CSV export column is `anomalous_pixel` and its header line
  `# anomalous_pixel_source:`. The removed Python modules and functions are
  listed under Removed; code that imported them must keep its own copy or pin
  5.7.8. `sherloc` commands and the documented Python API
  (`sherloc_pipeline.api`) are unchanged.
- **Existing databases need one migration before data commands run.** This
  change adds Alembic revision `a4d795f0a25e` (three nullable columns on
  `fitted_peaks`). Data commands on an older database stop with the schema
  message and print the fix: back up the database, then
  `PHASE_DATABASE_PATH=/path/to/your/phase.db alembic upgrade head`. Existing
  peaks keep NULL marks until their scans are refit. Container operators
  deploy the image before upgrading the database, as for `4f638701cf7c`.

### Added
- **`sherloc refit --skip-sub-scans`: fit primary and composite scans.**
  A sub-scan is a downlink part of a scan; its parent scan holds the same
  spectra. Without the option, a refit runs every selected scan as before,
  so a sub-scan gets fits of its own that repeat its parent's. With it, a
  sub-scan whose parent scan is stored is not run. A sub-scan whose parent
  is not stored is still run, so no stored spectra go unfitted: its journal
  line carries `"sub_scan_without_parent": true` and the `--json` result
  lists it under `sub_scans_without_parent`. The option is part of the batch
  identity: a journal started with it resumes only with it. Scans it leaves
  out keep the rows they already hold.
- **Selection marks on fitted peaks (records only; nothing kept changes).**
  The mineral fitter's AICc size search now fits and keeps every model size
  from 1 (each size's parameters, RSS, AICc, seed ranks, merge-skip flag, and
  whether it may compete for AICc, false below `aicc_min_peaks`) and
  writes it per point to a sidecar beside the peak table,
  `..._point<N>_fit_sizes.json` (organics G: `..._organics_g_sizes.json`),
  never to a database. The F-test pick is derived from the same fits, at no
  extra fit. Each persisted component gets three new `fitted_peaks` columns:
  `aicc_gain` (AICc(k-1) - AICc(k) at its seed height rank k), `step_p` (that
  step's F-test p-value), both also in the point peak tables, and `kept_by`
  (`aicc`, or `both` when the F-test pick persists a component within
  2 cm-1 through the same persist gates), decided at the persist read. Fits
  with no size search (the hydration F-test rule, the organics D+G fit with
  fixed seeds, `--model-selection ftest`) leave the marks NULL. The
  persisted set and every existing column are unchanged.
- **`sherloc refit --target NAME`** re-fits the scans of one target,
  combined with `--science` / `--no-engineering`. A target with no
  selected scan refuses before a journal is created. The target joins the
  journal's scan selection, so a resume must name the same target;
  journals written without `--target` resume unchanged. The `--json`
  result adds `selected` and `completed` lists (sol, target, scan, and the
  id of the scan row the run writes); `completed` includes scans skipped
  because the journal lists them.

### Changed
- The Workbench overlay and its table went from 524 channels to the 36 anomalous pixels
  (Jakubek et al. 2025, Supplemental Tables S3 and S4). The other 488 came from this
  pipeline's own dark-frame test and are withdrawn. The response now uses schema version `2.0.0`
  (previously `1.0.0`). Items are `{position, channel, table}`, with `tier` and `source` removed.
  The route is now `/api/spectra/anomalous-pixels` (was `/api/spectra/badpix`, no alias),
  the response list is `anomalous_pixels` (was `badpix`), the CSV column is `anomalous_pixel`
  (was `badpix`), the CSV citation header is `# anomalous_pixel_source:` (was `# badpix_source:`),
  and JSON provenance records the list under `annotations.anomalous_pixels`.
- The Workbench quality badge and the `quality` column in `peaks.csv` now
  compare each Raman peak's FWHM with the bounds used for that fit.
  Calibration and engineering scans can receive `pass` on the same criteria
  as other scans.
- The map classification editor now opens with the fitter's class windows
  for minerals, organics, hydration, and fluorescence. It assigns shared
  endpoints as the fitter does and labels and orders layers by their applied
  window centers.
- **The batch hydration fit carries no slit-width preference** (`slit_pref_weight` 0, as the map fit does), so its centers and widths do not depend on the scale of the spectrum.
- **The web point fit for hydration carries no slit-width preference** (`slit_pref_weight` 0 on `/api/process/fit` with domain `hydration`), as the batch and map hydration fits do.
- **The web point fit for organics carries no slit-width preference** (`slit_pref_weight` 0 on `/api/process/fit` with domain `organics`), as the batch and map organics fits do.
- **`scans.processing_pipeline_version` records the git commit.** When the
  package runs from a git checkout, every full-pipeline run (`full-pipeline`,
  `process-new`, `refit`) writes the full commit of that checkout, with
  `-dirty` appended when tracked files are modified; an installed package
  writes its version as before. Package versions alone cannot tell apart
  commits between releases. The column keeps its declared `VARCHAR(20)`
  and no migration: SQLite does not enforce the width, so existing and new
  databases hold the longer value as they are.

### Removed
- **The "laser" background scaling method is removed.** Background
  subtraction on averages scales the background by pulses per point, the
  method every command and web route already used. Gone: the
  `bkg_scale_method` and `bkg_laser_roi` arguments of
  `PreprocessingService.process_scan` and the
  `preprocessing.background_subtraction.laser_scale` config block (`enabled`,
  `roi`, `clip`), which only that method read. Results are unchanged.
- **Grain segmentation, grain morphometry and spectrum clustering code is
  removed from the package.** No `sherloc` command and no web route used it.
  Gone: `sherloc_pipeline.vision.segmentation` (SAM grain masks),
  `sherloc_pipeline.vision.morphometry` (grain shape statistics and
  grain-to-spectrum links), `sherloc_pipeline.services.segmentation` (the
  service that ran them), and the whole `sherloc_pipeline.ml` package
  (clustering, spectral distance and similarity, feature extraction and their
  base classes), with their tests. `sherloc_pipeline.vision` now exports only
  the ACI image reader (`read_aci_image`, `scan_img_files`,
  `get_raw_vicar_label`, `ACIImageMetadata`); `segment_grains`,
  `GrainSegmenter`, `GrainMorphometryAnalyzer`, `analyze_morphometry`,
  `compute_grain_spectrum_linkage` and the grain types are gone. The `[ml]`
  install extra (torch and segment-anything) is removed; `[ml-despike]`, the
  cosmic-ray detector, is unchanged. Code that imported any of these must
  keep its own copy or pin an earlier release. Commands, web routes, fits and
  the documented Python API (`sherloc_pipeline.api`) are unchanged.
- **The findings summary, silicate hump detector, and detail-scan spectrogram
  plots are removed.** This removes `summarize_findings` and
  `detect_silicate_hump` from `sherloc_pipeline.services.pipeline`, and the
  `sherloc_pipeline.visualization.spectrograms` module with its
  `SpectrogramVisualizationConfig`, `SpectrogramVisualizationPipeline`, and
  `SpatialSpectralData` classes. No `sherloc` command, web route, or batch run
  used them. Commands, web routes, fits, and stored data are unchanged.

### Fixed
- **The downgrade of `a4d795f0a25e` keeps both `fit_modality` triggers.**
- **One PDS cache directory.** `pds-download` and `pds-ingest` read
  `pds.cache_dir` from the config (override `SHERLOC_PDS_CACHE_DIR`) when no
  `--output-dir` / `--pds-dir` is given, the same directory the web app and
  image lookups read. The shipped config and the code default are both
  `./pds`, where the two commands already wrote and read; the image lookups
  looked in `./data/pds` before.
- **`filter_fwhm_min_cm1` falls back to the shipped value.** A fitting config
  without the key now applies 25 cm-1, the value in the shipped config, in
  every fit and review path; the code fallback was 30 cm-1. The shipped
  config sets the key, so its results are unchanged.
- **The spectrum plot no longer raises when it closes before Plotly loads.**
  A plot removed before its Plotly import settled tried to bind events on the
  removed element, or left a rejected import unhandled, which could make the
  frontend test run fail. The frontend tests now run in CI.
- **The local web UI opens scans that have a context image.** Run locally
  without object storage (no `PHASE_TIER` set), the scan detail and scan
  points requests failed with an error for any Loupe scan with an ACI, and the
  ACI Viewer showed no image. Those requests now answer normally: the image
  is read from `paths.data_root` (Loupe) or `pds.cache_dir` (PDS). A file
  that is missing, or that a symbolic link places outside that directory,
  answers 404. Locally the base image is shown; the Colorized control stays
  off.
- **Map RGB presets fill all three channels.** The "Sulfate Mineralogy" and
  "Organics + Hydration" presets named class ids the map has no layer for
  (`sulfate_v1`, `hi_carb`, `oh_stretch`): "Sulfate Mineralogy" showed only
  its blue channel and "Organics + Hydration" showed no blue channel. They now use the map's class ids
  (`sulf1_v1`, `hi-carb`, `OH_stretch`), which the presets and the map share
  from one table; a test checks every preset against it.
- **The web background step reads the background's pulses per point from
  the config.** Auto scale divides the scan's pulses per point by
  `preprocessing.background_subtraction.pulses_per_point` instead of a fixed
  900. The shipped config sets 900, so results are unchanged.
- **Organics keep their own R2 minimum.** The organics fit config is copied
  from the mineral one, so the 5.7.7 mineral `r_squared_min` of 0.0 reached
  the organics G gate by inheritance.
  New `fitting.organics_r2_min` (0.25) sets it for the batch organics fit;
  the mineral setting stays 0.0. The map refit's organics config takes it
  too, but the map path applies no R2 gate in any domain, so map output is
  unchanged. The sol 921
  Amherst Point detail_1 golden sets (modz and ml) are regenerated under
  the 5.7.7 mineral fit rules: nine mineral peaks added, none removed; hydration and
  organics unchanged.
- **PDS ingest reports curated target keys that never match, and names
  targetless science scans (#176).** Curated mapping keys
  (`{sol}_{sclk}`) use the label `sclk_start`, which can differ by 1-2 s
  from the SCLK in the product filename; a key written from the filename
  silently never matched. After each sol, a key for that sol that matched
  no observation is now listed in the ingestion warnings, with the nearest
  label `sclk_start` within ±5 s. Matching stays exact. A detail, survey,
  line or HDR scan with no resolved target is named in the warnings too:
  it is stored as `target_type="engineering"`, so `science_only` skips it.
  Already-ingested scans that a re-run skips are named as well. Keys
  with zero-padded, signed or space-padded parts never match and are
  warned about when the mapping loads.
  Classification is unchanged. The PDS ingestion guide documents the key
  format and shows both SCLKs for the Sol 921 example.
- **Scans stored without a target are reachable by `fit-fluor`,
  `persist-peaks` and `backfill` (#175).** PDS ingest stores a NULL target
  when no target name resolves; the `--all` loops looked every scan up by
  name with an empty target, which never matched NULL, so each such scan
  failed with "Scan not found". The loops now look scans up by row id. In
  single-scan mode `--target` may be left out when `--sol` and `--scan`
  name exactly one scan. Results for a scan without a target go under
  `<results>/<sol>_<scan>/` (no target folder). Fits of such scans still
  need their inputs: `persist-peaks` reports a missing fit directory, since
  `full-pipeline` does not run scans without a target (#170).
  In the `--all` loops and `backfill`, scans that would share one output
  location (same sol, target and scan name, e.g. two scans without a
  target) are refused and listed as errors, so neither overwrites the
  other's results.

### Documentation
- **Docs corrected to the code.** README, QUICKSTART, CONTRIBUTING,
  `docs/architecture.md`, `docs/API.md`, the PDS ingestion guide and the
  schema docs now give the pipeline steps, output folders, config defaults,
  command, route, table and migration counts, API signatures and data
  sources as the code has them, and no longer describe features the package
  does not have. QUICKSTART builds the web UI, which the source tree does not
  ship built.
- **Help text.** `sherloc plot --fwhm-min` no longer names a default of 30
  (the config sets 25). The reference text kept in the web background and
  baseline steps (not displayed by the current UI) now describes the
  pulses-per-point scaling and says the web baseline fit has no protected
  windows.
- **Mineral fit input** stated in `docs/METHODS.md`: the original
  dark-subtracted spectrum, not despiked.
- **Upgrade notes: migrations and downstream schema checks.** A tool that
  reads a SHERLOC database directly and checks its tables and columns
  against a list it keeps refuses the database after any migration that
  changes what it checks, additive ones included, until its list is
  updated. 5.7.8's `4f638701cf7c` (with `a13c4e5f6071` when coming from
  `17db1a1940d6`) is such a change: four new, empty `reference_*` tables
  (with indexes and triggers, for a consumer that inventories those) and
  the nullable `fitted_peaks.cr_mask_review` column. Update the consumer
  together with the migration, for each database. Added to `DEPLOYMENT_CONTRACT.md` §7.

## [5.7.8] - 2026-11-12

### Upgrade notes
- **Existing databases need one migration before data commands run.** This
  release adds Alembic revision `4f638701cf7c`. On a database created by an
  earlier version, `sherloc` data commands stop with `schema is at <revision>;
  this code expects 4f638701cf7c. Nothing was changed.` and print the fix. Back
  up the database, then run from your sherloc-pipeline checkout:
  `PHASE_DATABASE_PATH=/path/to/your/phase.db alembic upgrade head`. The new
  column is added in place (no table rebuild); existing peaks keep a NULL
  flag until their scans are refit. New databases from `sherloc init` are
  created at the new head. If another tool reads this database directly
  and checks its columns, update that tool at the same time (see
  `DEPLOYMENT_CONTRACT.md` §7, "Downstream schema checks").
- **Deploy the image before the database (container operators).** A container
  image older than this release cannot start on a database upgraded to
  `4f638701cf7c`: its boot migration step fails with `Can't locate revision
  identified by '4f638701cf7c'`. Roll out this image first, with
  `SHERLOC_ALEMBIC_TARGET` pinned to the database's current exact revision:
  the boot step is then a no-op and the database is served unchanged. If
  `SHERLOC_ALEMBIC_TARGET` is unset, the entrypoint defaults it to `head`, so
  the first boot of this image upgrades the database to `4f638701cf7c` and any
  remaining or rolled-back older container can no longer start on it. Back up
  the database first, and set the pin before rollout if you need image-first
  order. Only after every container runs this image, upgrade or replace the
  database it serves (and move the pin to `4f638701cf7c` if you upgrade in
  place).

### Added
- **Cosmic-ray review flag reaches `fitted_peaks`.** Pipeline mineral fits
  now pass this run's ML despike R1 masks to `fit_spectrum(cr_mask_cm1=...)`
  (same channel-to-row mapping as the R1 despike frame), and peak
  persistence stores the per-peak flag in the new nullable
  `fitted_peaks.cr_mask_review` column (True / False when masks were
  checked, NULL when none were). Review flag only: no peak is filtered,
  added or changed. Masks come from this run, not from the
  `cosmic_ray_masks` table, which is written after mineral fitting.
- **Migration `4f638701cf7c` (new head).** Adds `fitted_peaks.cr_mask_review`
  (single `ADD COLUMN`, existing rows NULL); `SCHEMA_HEADS` and
  `VALID_ALEMBIC_TARGETS` include it. Data commands refuse a database not yet
  upgraded to it.

## [5.7.7] - 2026-11-12

### Changed
- **Mineral fit rules.** `filter_fwhm_min_cm1` 30 -> 25 (the
  persistence gate) and `r_squared_min` 0.25 -> 0.0 (the R2 > 0 persistence
  gate stays). `parsimony.aicc_improve_threshold` is now read by the AICc
  loop (default 0 = unchanged selection). Mineral fits give zero weight to
  ROI channels below `-minerals_negative_spike_sigma` (10) x noise_std;
  input stays not despiked. `fit_spectrum(cr_mask_cm1=...)` sets a per-peak
  `cr_mask_review` flag (peak-table column; never a filter).
  `parsimony.reject_merged_candidates` (default on) skips AICc candidates
  the merge step would shrink. Exported summary AICc counts only the
  channels the fit used; a fully masked ROI is a no-peaks result. The config
  hash changes, so a refit re-fits minerals (#190).
- **Runtime default roots come from `paths.data_root` / `paths.results_root`
  (#173).** `RuntimeContext.bootstrap()` and scan-path resolution, when no
  directory is given, now use the configured roots (`./data`, `./results`,
  or `SHERLOC_DATA_DIR` / `SHERLOC_RESULTS_DIR`) instead of the hard-coded
  `../data/loupe` and `../results`. The old `paths.data_dir` /
  `paths.results_dir` keys are still read if a config uses them.
- **Data commands no longer create or upgrade schema on an existing
  database (#135).** `ingest`, `process-new` and PDS ingestion (`pds-ingest`
  and the web PDS route) open a database with tables only when it is
  stamped at the code's Alembic head; otherwise they stop with
  `SchemaNotCurrentError`, naming both revisions and the operator command
  (`PHASE_DATABASE_PATH=<db> alembic upgrade <head>`), and change nothing.
  Before, `create_all` added any missing tables without an Alembic stamp
  (a later `alembic upgrade` then failed) and the PDS path ran `alembic
  upgrade head` on open. The check reads the database through a read-only
  connection, so a refused open does not even switch the journal mode. A
  missing or empty database still gets the full schema, now stamped at the
  head the code expects (`SCHEMA_HEADS`, so a wheel install needs no
  migration scripts); the ORM now also creates the two `fit_modality`
  triggers that only the migration created, so the created schema matches
  `alembic upgrade head` (tested). PDS ingestion refuses an existing
  database that lacks its unique index instead of adding it.
  Data paths also no longer create a missing or empty database:
  `IngestionService`, `PDSIngestionService`, `open_database` and
  `init_pds_database` stop with `DatabaseNotInitializedError` naming
  `sherloc init --database <db>` (`--mode pds` for PDS) unless the caller
  passes `create_missing=True` (test and programmatic setup). This covers
  `ingest`, `process-new` (every mode, `--skip-ingest` and `--dry-run`
  included: the database is checked before any branch), `pds-ingest` and
  the web PDS ingestion route; `refit` checks the database the same way
  before it starts. `sherloc init --mode pds` now defaults to
  `./phase_pds.db` (or `$SHERLOC_PDS_DB`) and creates the PDS unique index.
  `db-stats` opens the database read-only and
  no longer creates a missing file. `sherloc init` still migrates (it is
  the explicit command), but a failed upgrade is now an error instead of a
  silent `create_all` fallback.
- QUICKSTART's migration commands use `PHASE_DATABASE_PATH`, the variable
  `alembic/env.py` reads (`SHERLOC_DB` was ignored by Alembic).

### Added
- **Per-scan processing fields are written.** Every full-pipeline run that
  reaches a database (`full-pipeline`, `process-new`, `refit`) records on
  the scan row: `processing_status` (`completed` when the run is complete
  by the refit rule, including a run that accepted zero peaks; else
  `failed`), `processed_at` (UTC), `processing_config_hash` (the
  path-free effective-config digest a refit journal records),
  `processing_pipeline_version` and `processing_error` (the failure
  reasons; cleared on completion). A run that raises is recorded as failed.
  A complete run whose fields cannot be written fails, so `refit` does not
  journal it. Existing columns; no migration. The web keeps the read-time
  `has_fitted_peaks` status for now.
- **`process-new --database` now reaches the pipeline's writers.** Peak
  persistence (and now the processing fields) wrote to `SHERLOC_DB_PATH`,
  else `./phase.db`, even when `--database` named another database. An
  explicit `--database` is now set as `SHERLOC_DB_PATH` for the pipeline
  runs and restored afterwards. Without `--database` nothing changes.
- **`sherloc refit`: run `full-pipeline` over the database's scans with a resumable journal.**
  Each scan that completes (every stage ran, Raman persistence ran for all
  three domains and matched every peak CSV to a stored spectrum,
  fluorescence had R1-R3 inputs for at least one point, no stage error) is
  appended to a JSON Lines journal. `--resume <journal>` skips the recorded
  scans and refuses if the database, data or results directory, scan
  selection, effective-config digest, code digest, dependency versions or
  output-affecting environment variables have changed. Serial. The run
  writes to `--database`.
- Raman persistence metadata reports `csvs_without_spectrum`; fluorescence
  fitting metadata reports `points_missing_regions`.
- **Scan fit status derived from fitted peaks.** The scan list and scan
  detail responses carry `has_fitted_peaks` (true when the scan has at
  least one `fitted_peaks` row), computed in the list query itself, and
  `GET /api/scans` takes a `has_fitted_peaks` filter. The Scan Browser and
  Processing Workbench show it as "peaks fitted" / "no fitted peaks", and
  the Scan Browser Status filter offers those two choices. They previously
  showed the `processing_status` column, which nothing writes, so every
  scan read "unprocessed". `processing_status` and its filter are
  unchanged in the API. No database write, no migration.

### Security
- **`/api/health` never counts the spectra table, for any caller (#154).**
  5.7.6 removed the counts for anonymous calls only; a signed-in call still
  scanned the whole spectra table, any signed-up account can sign in on the
  public tier, and the web app polls health every 30 s per open tab. Every
  call now pings the database with `SELECT 1`. The response shape is
  unchanged, but `checks.database.n_spectra` is now always `null`. Signed-in
  calls on the team tier still report `n_scans` (a small table); on the public tier `n_scans` is `null` too.

### Fixed
- **`sherloc refit` skips scans with no target and runs each scan key once** (#170).
  A scan with no target failed on every pass, was never recorded and ran
  again on every `--resume`; it is now listed as not run (`unrunnable`)
  and does not count as a failure. Scans sharing a (sol, target, scan) key
  ran twice in one pass; the extra rows are now listed as `duplicates`.
- **`fit-fluor` keeps stored peaks for points with no R1-R3 inputs** (#174).
  A point skipped as `missing_regions` was still in the delete scope, so
  the fluorescence peaks an earlier run stored for it were deleted and
  nothing replaced them. Only points that had inputs this run are now
  replaced, as unreadable spectra already were.
- **Laser normalization no longer modifies the input Loupe workspace** (#131).
  `darkSubSpectraN.csv` is written to the scan's results folder
  (`<results>/<target>/<sol>_<scan>/`) instead of the workspace, and
  `loupe.csv` is no longer rewritten. The rewrite round-tripped the file
  through pandas, turning `specProcessingApplied,None` into `nanN`,
  blanking values such as `N/A`, and raising `TypeError` when every value
  parsed as a number. Readers prefer the results-folder file for the scan
  and fall back to a `darkSubSpectraN.csv` written by Loupe in the
  workspace. `process_laser_normalization` now takes a required
  `output_dir` keyword and returns the path it wrote;
  `update_loupe_csv_processing_flag` is removed.
- **`backfill-fluor-inputs --in-place` refuses while `sherloc refit` runs** (#169).
  `refit` writes the database but was missing from the running-writer check.
- **`sherloc refit --resume` no longer refuses after a frontend install or build** (#171).
  The code digest left out only bytecode, so files under `web/frontend`
  (`node_modules`, build output) changed it. That tree is now excluded;
  Python, config and package data still count.
- **`fit-fluor` on PDS scans fits the measured `laser_normalized` rows (#166).**
  It no longer looks for Loupe `dark_subtracted` rows, fits on the wavelength
  table stored with the rows instead of the Loupe polynomial (a scan without one
  fails), applies no second laser normalization, and reports
  `input_spectrum_type` as `laser_normalized` with no fallback points.
- **Fluorescence confidence is scored against the same run's Raman peaks (#164).**
  `full-pipeline` fitted fluorescence (Step 3) before it persisted the Raman
  peaks (Step 4), so each fluorescence peak's `assignment_confidence` came
  from the Raman rows already in the database: none on a scan's first run,
  the previous run's on a rerun. Raman persistence is now Step 3 and
  fluorescence Step 4. `backfill --domains` now runs domains in the fixed
  order (minerals, organics, hydration, fluorescence) regardless of the
  order given. Rows written by earlier runs are not changed; rerun
  `fit-fluor` for a scan to rescore it.
- **`full-pipeline` no longer stops at Step 4 on points with no peaks (#161).**
  A point whose fit found no peaks got a peak CSV holding a single newline
  and no header, which `pd.read_csv` cannot parse. Since unreadable peak CSVs
  fail loudly (5.7.5), Raman persistence raised on almost every scan and
  Steps 5–7 never ran. `save_peak_table` now writes a header-only table for
  a zero-peak point. Persistence reads the one-newline peak CSV that earlier
  runs left as zero peaks, so that point's rows are cleared as before 5.7.5.
  Any other unreadable peak CSV, including a zero-byte file from an
  interrupted write, still fails loudly.

## [5.7.6] - 2026-10-27

### Security
- **Anonymous `/api/health` no longer counts the scans and spectra tables.**
  An unauthenticated call (container healthchecks, load balancers,
  deployment checks) now answers from a one-row `SELECT 1`
  ping: `status` still reports a dead database as `error`, and the body is
  status and version only, as before. The full spectra count on every
  anonymous call took 9–16 s on full-size databases, kept the public container
  marked unhealthy (5 s healthcheck timeout) and let any visitor load the
  public host cheaply. Authenticated health keeps its counts. No index, no
  migration (#153).

### Removed
- **The `/api/user/*` routes are retired** on both the team and public apps:
  preferences, classification profiles (including export and import) and
  `/api/user/classification/defaults`. No UI called them, and every
  authenticated preference or profile call created a `users` row. Every
  method on `/api/user` and below (OPTIONS and CORS preflight included) now
  returns 404, never a 405 or the SPA shell. The `users`,
  `user_preferences` and `classification_profiles` tables, their ORM models
  and their migrations are unchanged; no migration is needed. The unused
  `services/classification.py` is removed with them (#150).

### Added
- The Map mode Classification Rules editor says that edits apply to the
  current page only and are lost on reload (#150).

### Fixed
- **An unreadable stored fluorescence spectrum no longer deletes that
  point's persisted fluorescence peaks.** The point's existing rows are kept,
  readable points are still committed, and the run then fails with exit 1,
  as #139 does for Raman (#141).

## [5.7.5] - 2026-10-26

### Fixed
- Public Workbench processing allows 60 requests per minute per client, with an
  accurate `Retry-After` delay and one automatic retry shown as a temporary
  "Server busy" notice. Reverse-proxy deployments must set uvicorn's
  `FORWARDED_ALLOW_IPS` to the trusted proxy peer or bridge network so visitors
  receive separate buckets; internal mode is unchanged (#137).
- **Map mode works on PDS scans.** Map fitting reads a PDS scan's own
  laser-normalized spectra instead of looking only for dark-subtracted ones, so
  points no longer come back "missing" (fluorescence) or fail the whole job for
  lack of photodiode readings (Raman). PDS input is not re-normalized, and both
  map-fit paths use the product's embedded wavelength axis and the scan's
  excitation, as the point view does. Loupe scans are unchanged. In public mode,
  map jobs go straight to status polling (#138).
- **An unreadable peak CSV no longer deletes persisted peaks.** When a
  per-point Raman peak CSV cannot be read, `persist-peaks` (and `process-new`)
  keep that point's previously persisted peaks, still replace the other points'
  peaks, and then fail with exit 1 naming the unreadable files instead of
  reporting success. Bulk `persist-peaks --all` and `backfill` totals include
  the peaks committed before the error (#139, fixes #61).

### Also in this release
Recorded after the v5.7.5 tag; the tag itself is unchanged. These merged
between v5.7.4 and v5.7.5 but were missing from the entry above.

- Serving policy: a fail-closed tier and feature-policy boundary (#110); the
  policy models and serving checks move below `web` (#112).
- Reference release catalog and offline importer (#111). It adds migration
  `a13c4e5f6071`, the new head; a deployment creates the catalog only when
  `SHERLOC_ALEMBIC_TARGET` selects that revision (DEPLOYMENT_CONTRACT §7).
  Each reference trace records its source processing state from the
  manifest (#121).
- Identification, all disabled by default: a frozen provisional Pearson
  engine (#113), an optional provisional mixture method (#116), and spawned
  workers moved out of the services package (#117), with deadline tests
  measured from worker readiness (#118).
- Evidence desk, disabled by default: pinned pipeline comparisons (#114), the
  reference and identification API (#115), and the primary trace's
  processing chain applied to every desk trace (#122). Processing-chain input
  routing and step records move into `lib/processingChainRun` (#120).
- Processing fixes: repeated section headers are skipped when splitting
  laser-normalized regions (#126); a missing background or missing
  photodiode data now stops processing (#127); background is subtracted from
  this run's trimmed mean (#128); map mode honors the configured
  `mineral_rules` (#129).
- Fitting: hydration fits on the despiked branch while minerals stay
  non-despiked in map mode (#130); fluorescence fits on the persisted
  ML-despiked, laser-normalized R1-R3 (#133). The PDS laser-normalization
  formula is documented as max(pd)/pd_i (#134).

## [5.7.4] - 2026-10-18

### Security
- **The public access gate is an allowlist.** In public mode, direct scan access and scan lists now admit only
  `data_source` `pds4` (`PUBLIC_DATA_SOURCES`). A null, missing, `loupe`, differently cased or unknown value is
  denied: 403 on direct access with the same detail text, and the row is excluded from lists. Before, the gate was
  a denylist that failed open. Internal mode is unchanged. A public database built from PDS products holds only
  `pds4` scans, so none of its scans is hidden (#107, fixes #106).
- **Public responses expose less.** In public mode, a point-spectrum request for a spectrum type other than the
  scan's resolved representation gets 403, and scan detail leaves out linked scan IDs (which can be team-tier) and
  raw processing-error text (#105, #99).

### Fixed
- **Exports carry the real provenance of each trace.** CSV and provenance JSON exports describe the committed
  trace instead of fixed Loupe origin, calibration, excitation and version values. The record includes:
  - the source product's identity, version and hash, when known;
  - the native contributors and their hashes;
  - the selection actually made, with omissions;
  - the axis source and hash, and the scan excitation with its basis;
  - the server-side processing and the real package version;
  - a deterministic digest of the inputs and the served values.
  Unknown evidence stays null. Public responses and exports never include private source fields. Pending,
  failed or stale selections cannot relabel a committed trace, and undo/reset restores the trace's provenance
  together with its processing (#105, #99).
- **Export and processing details (#105, #99).**
  - CSV exports add wavelength and detector-channel columns plus unit metadata, with the same provenance object
    as the JSON.
  - Duplicate subset indices are rejected with 422.
  - Normalization reports unavailable or partial evidence, and treats non-finite photodiode values as missing.
  - Fit provenance records the resolved defaults, the baseline/configuration branch actually used, and the
    fluorescence AICc behavior.

## [5.7.3] - 2026-10-18

### Security
- **Map-fit requests are bounded.** `domains` takes 1 to 4 unique values from `minerals`, `organics`,
  `hydration` and `fluorescence`, and the baseline `max_iter` must be 1 to 50; anything else is a 422 before any
  work starts. The fitting service also fits each domain once for direct callers (#100; October 2026 security
  audit items 01 and 16).
- **Plots check scan access.** `GET /api/plots/{scan_id}` runs the same scan-access check as the map and image
  routes, so in public mode a Loupe-sourced scan gets a 403 before any spectrum is read (#101; audit item 17).
- **Access mode and storage tier must agree.** At startup, `SHERLOC_ACCESS_MODE=internal` requires
  `PHASE_TIER=team` and `public` requires `public` whenever `PHASE_TIER` is set. `create_app()` also rejects any
  access mode other than `internal` or `public` (an env typo or an explicit argument), which previously ran
  unrestricted (#101; audit item 15).
- **The image installs offline from the reviewed lock.** Runtime dependencies come from `requirements-lock.txt`
  as prebuilt wheels and install with no network; the auth package is pinned to one full commit in all three
  build inputs (checked in CI), build tools are pinned in `requirements-build.txt`, and both base images are
  pinned by digest (#102; audit item 10).

### Fixed
- **Spectrum routes use the stored PDS wavelength axis.** Web spectrum routes use each spectrum's stored PDS
  wavelength axis instead of always recomputing the Loupe grid, and responses carry the axis source and hash, the
  excitation basis and the detector channel map. PDS requests to the legacy plot endpoint are rejected, and Loupe
  R2/R3 plot x values are wavelength in nm (#98, #104).

## [5.7.2] - 2026-10-17

### Fixed
- **A refused sign-in says why.** When Auth0 refuses a sign-in (for example a public account on the team host),
  the app shows a "Team membership required" page instead of the empty Scan Browser with a raw HTTP 401. The
  page links to the public SHERLOC site and offers "Sign in with a different account" (Auth0 shows its login
  screen even with a live session), using the same wording as the PHASE Worker's page. Unverified-email and
  team-request-under-review refusals get the Worker's wording for those cases, and any other `access_denied` gets
  the Worker's "Access denied" page; any other callback error gets a plain message with a sign-in retry. The callback URL is replaced by the page the visitor started from, so a
  reload does not replay it, and a retry returns there.

## [5.7.1] - 2026-10-16

### Security
- **Sign in before anything is served.** In Auth0 mode a signed-out visitor goes straight to the sign-in page
  (sign-up is offered there on the public host) and comes back to the same link after signing in. Signed out,
  the API now answers only `/api/config/bootstrap` (the auth and feature blocks the SPA needs to start sign-in),
  `/api/config/access-mode` and `/api/health` with status and version only. `/api/config`, `/docs`,
  `/openapi.json` and `/api/user/*` need a token, as the data routes already did. `/api/health` no longer
  returns the database path, and its per-check detail needs a token. Dev mode is unchanged.
- **WebSockets need sign-in too.** `/api/ws/jobs/{id}` and `/ws/map/{id}` now authenticate the handshake
  like an HTTP request, before the job is looked up: the SPA offers the access token as the `bearer`
  subprotocol (cf-access reads the edge header). Refused handshakes close with 4401 (no or invalid token) or
  4403 (missing role), and the client does not retry them.
- **Retired docs variants.** `/redoc`, `/docs/...` (including the Swagger OAuth2 redirect) and
  `/openapi.json/` return 404 instead of the SPA shell. In Auth0 mode `/docs` and `/openapi.json` are for API
  clients that send the bearer token; a browser cannot attach it to a page load.

### Fixed
- If the sign-in redirect cannot start, the app mounts with its Log in button instead of a blank page.

## [5.7.0] - 2026-10-15

### Added
- **`#/open` resolver route for Viewer hand-off (#54, #93).** `/#/open?scan_name=&sol=&point=` looks up
  the scan by name and sol in the current tier and opens it with that point selected, so the PHASE Viewer's
  "Open in SHERLOC Pipeline" link lands on the right spectrum. When several scans match, it lists them to
  choose from; an unknown scan or point shows an error instead of opening anything. The link survives the
  Auth0 sign-in redirect.

### Fixed
- `--json process-new` now writes one result or error document to stdout on
  validation, ingestion failure, empty selection, dry-run, and pipeline exits.
  Progress goes to stderr, including option overrides and service output.
  Empty selections include counts and a reason in metadata so callers can
  distinguish non-science scans, targetless scans, and an empty ingest. Error
  consumers must read stdout; other commands' output contracts are unchanged.

### Added
- **Cosmic-ray veto for hydration fitting, feature-flagged and default OFF (#38).**
  A cosmic ray inside the 2800-3900 cm-1 OH-stretch window clears the R2 and
  F-test gates and is reported as a hydration feature with its FWHM pinned at
  the 50 cm-1 floor. `core/hydration_veto.py` adds two independent signals: a
  despike-mask veto (the fit still runs on the non-despiked spectrum for
  published-method fidelity; the existing despiker runs alongside purely to
  harvest the spike mask that call sites previously discarded) and
  bound-pinning detection (a fit converged within epsilon of the FWHM floor is
  flagged as suspect, never rejected on that basis alone).
  Both apply consistently to all three hydration paths --
  `services/fitting.py`, `services/map_fitting.py`, and the web point-fit
  endpoint. New config block `fitting.hydration_cr_veto` with
  `enabled: false`: with the flag off, behaviour is unchanged and peak records
  carry no veto fields. The thresholds are starting values, not validated defaults --
  see `docs/METHODS.md` §3.4 and the read-only sweep
  utility `scripts/hydration_cr_veto_report.py`. Turning the flag on is a
  science decision. When a veto removes a component the model curve, residual,
  R2 and the fit overlay are all rebuilt from the surviving peaks, so a vetoed
  cosmic ray is never still plotted or exported alongside a zero-peak verdict.
  Every despiker caller — pipeline, map mode, web point fit, web modz preview
  and the evidence sweep — resolves its parameters through the single
  `core/preprocessing.despike_params_from_config()`, so a supported
  `preprocessing.despike` override cannot produce different veto verdicts on
  different paths. Re-fitting into a populated results directory now removes
  the per-point CSV, overlay PNG and accepted-peaks summary that a run no
  longer produces, and `persist_raman_peaks()` treats a fit that accepted
  nothing as a zero result that clears the domain's existing rows rather than
  an error; turning the veto on for an already-fitted scan therefore removes
  the rejected peak from the database instead of resurrecting it from a stale
  artifact. The organics fitter's D+G and G-only per-point exports are
  mutually exclusive and DG is preferred at discovery, so a rerun that changes
  the outcome now removes the export it did not write. Per-point cleanup cannot
  see a point that has left the input entirely, so before writing its completed
  marker each fit also sweeps the domain directory for artifacts belonging to
  point indices absent from this run: a re-fit over a reduced or partially
  re-exported point set can no longer certify a directory that still holds the
  dropped points' peak CSVs for `persist-peaks` to rediscover. Because persistence
  replaces every row for a domain, each fit now records a run marker
  (`*_<domain>_fit_run.json`) written as `running` when it starts and rewritten
  atomically as `completed` when it finishes; `persist-peaks` refuses a marker
  still recording an in-progress run (leftover CSVs from an interrupted rerun
  are not evidence that the run completed) and refuses one reporting zero
  fitted points, and fitting itself now fails on a scan with no point columns,
  so an empty run can never license clearing valid rows. **Backward
  compatible:** a fit directory with no marker at all predates this change and
  keeps its previous behaviour exactly — its peak CSVs are persisted, and only
  a directory with no CSVs is an error, as before.

### Fixed
- **Plain sol retries pick up later and repaired Loupe workspaces (#59).**
  An existing sol no longer bypasses workspace discovery. Previously ingested
  scan identities are skipped, preserving their rows and associated data;
  new or previously unparsed workspaces are ingested without `--force`.
  Failed workspace writes roll back independently so their partial scan rows
  cannot block a plain retry; successful sibling workspaces remain committed.
  `process-new` reuses a zip's existing extraction only when its complete file
  inventory and contents match. A mismatch exits nonzero before ingestion or
  fitting, including in dry-run mode, and leaves existing files untouched.
- **Single-sol ingestion reports partial failures (#58).** Workspace parsing
  and scan finalization errors now set `success: false`, retain the collected
  errors, and produce an incomplete summary. `process-new` exits 1 before scan
  processing; `sherloc --json process-new ...` reports an `IngestionError` on
  stderr with `context.sol` and `context.errors`. Partial data remains in the
  database; this change corrects error reporting rather than transaction scope.
- **Targetless Loupe science scans are detected and safely auditable (#43).**
  Direct workspace ingestion now resolves the sol-level `.lpe` target just as
  whole-sol ingestion does, and any detail/survey scan still lacking a target
  is emitted as both an error log and a service warning. A read-only planning
  utility (`scripts/plan_missing_scan_targets.py`) lists existing residue and
  prints guarded, primary-keyed SQL for operator review without offering an
  apply mode. Ambiguous multi-target `.lpe` context is left unresolved.
- **Map Mode fitting no longer looks frozen on slow or queued scans (#6).**
  Map fitting runs on a single-threaded executor, so a job started while
  another scan is still fitting waited its turn while the UI sat on an empty
  progress panel; the WebSocket's only liveness signal was a contentless
  `{"type": "heartbeat"}` the client ignored. The heartbeat frame now carries
  the server-side job snapshot (`status`, `fitted`/`total`, `queue_position`,
  `elapsed_s`, `since_last_message_s`, `stalled`) and is also sent once
  immediately on connect, and a `job_started` frame is emitted when the job
  actually leaves the executor queue. Map Mode surfaces both as progress-panel
  status and log lines ("Queued behind N active fit jobs", "No new results for
  Ns"). `queue_position` is recomputed on every frame from the jobs still
  active ahead of this one, so a client waiting behind two fits watches its
  position fall as they finish instead of being told forever that a completed
  job is still ahead. A job's place in that order is stamped as it is handed
  to the executor, in the same critical section, because two fit requests run
  concurrently in the API thread pool and can reach the single executor in the
  opposite order to the one they were registered in — which had both clients
  watching a queue the executor was not running. The client-message read is now a single long-lived
  receive instead of a re-armed 10 ms `wait_for`, which could drop the frame it
  had just picked up — including a user's `cancel`. `GET /api/map/jobs/{job_id}`
  reports fitted points from an authoritative counter rather than counting
  messages in the reconnect ring buffer, which undercounted once the buffer
  wrapped (>2000 messages). Each `point_fitted` frame now carries that
  counter too, and Map Mode counts progress by point identity, so a client
  connecting mid-job — handed a status frame plus the per-point backlog behind
  it — no longer reports twice the real progress. Terminal jobs are reaped when
  a new fit starts, retained for an hour after they *finish* rather than after
  they were created, so a fit that ran longer than the retention window is
  still readable over REST and reconnect once it completes.
- **Map Mode recovers a fit whose WebSocket drops mid-job (#6).**
  The socket can close mid-job (proxy idle timeout, the handler's own
  30-minute cap, a flaky link), and Map Mode previously did nothing at all in
  response — the progress panel simply froze, which is the same symptom from a
  different cause. The client now resumes the stream instead of treating every
  close as final: it reconnects with the `last_seq` the handler already
  replays from, up to five attempts with exponential backoff, so fitting
  results keep arriving (and cancel keeps working) across a brief outage.
  When the socket cannot be re-established it falls back to polling
  `GET /api/map/jobs/{job_id}` until the job terminates. To make that fallback
  equivalent, the endpoint no longer collapses `queued` into `running` and now
  returns `queue_position`, `stalled`, `since_last_message_s` and `elapsed_s`
  alongside the existing fields, so a client without a socket can still tell
  "waiting behind another scan" from "frozen". Response fields are additive;
  `status` gains the `queued` value for map fit jobs. Polling gives up after
  five consecutive failures and says so, rather than keeping a panel spinning
  on a job the server no longer knows about. A cancel that cannot reach the
  server — no socket — is now reported instead of leaving the button silently
  inert.
- **Map fit results missed during a disconnect are no longer lost (#6).**
  Map fitting streams its per-point results and never writes them to
  `fitted_peaks`, so every result produced while a client's socket was down
  used to be discarded: the fallback reloaded the map from `/api/map/layers`,
  which returns whatever peaks an *earlier* pipeline run had written — and
  overwrote the live results the client had already received with them. A job
  now retains its own per-point results, keyed by point index (so the store is
  bounded by the scan and dropped with the job an hour after it finishes), and
  a new `GET /api/map/jobs/{job_id}/results` serves them. Map Mode fetches
  them on every terminal status, whether it is observed on the socket or by a
  poll — on completion when a resumed socket delivered fewer points than the
  server fitted (the reconnect replay buffer is bounded and can wrap on a long
  scan), and always on failure or cancellation, where the socket closes on the
  terminal frame and anything not forwarded by then never arrives. Recovered
  points are merged by point
  identity, so nothing is ingested or coloured twice, and the partial results
  of a cancelled or failed job — measurements that were finished before the
  job stopped — reach the map instead of leaving points that look unmeasured.
  If the results are genuinely
  gone (the job was reaped, or outgrew the retention ceiling), Map Mode says so
  rather than showing a different run's peaks as if they were this fit's. The
  endpoint carries the same access gate as the fit that produced it.
- **Cancelling a map fit no longer loses the point it was working on (#6).**
  `run_map_fit` only tests the cancel flag between points, so a cancel that
  arrives mid-point is noticed after that point has been fitted and retained.
  The WebSocket handler used to acknowledge the cancel and close the socket
  the moment it read the request, and Map Mode fetches the server's retained
  results as soon as it is acknowledged — so a point still in flight landed in
  the retention store *after* the client had already read it, and with no
  terminal frame left to announce it, that finished measurement was gone for
  good. The terminal `cancelled` frame is now emitted by the fitting thread
  itself, alongside `complete` and `error`, which places it behind the last
  point that thread retained; the handler holds the acknowledgement until it
  arrives (or up to 30 seconds) and forwards the remaining point frames in the
  meantime. Two cases short-circuit that wait: a job cancelled while still
  queued never started, so its results are already final and it is
  acknowledged at once rather than waiting on an executor that may be minutes
  away; and a cancel that races the end of a job leaves the real
  `complete`/`error` frame to close the stream instead of masking it. The
  acknowledgement carries `results_final`, false only when the drain window
  expired, and Map Mode says the map may be a point short rather than
  presenting it as the whole measurement. `GET /api/map/jobs/{job_id}`
  reports the same `results_final` flag (additive; `true` for any job that
  has no fitting thread left to wait on), so the REST fallback waits for the
  same barrier instead of recovering results the moment a status turns
  terminal — bounded to three extra polls, after which it recovers anyway
  and says the same thing. However the fitting thread stops, it now emits the
  terminal frame matching the status that actually won, because terminal
  statuses are first-writer-wins and a user cancel can settle the job from
  another thread at any point: it used to send `error` regardless when it
  unwound through an exception after a cancel, and `complete` regardless when
  a cancel landed in the gap between its cancel check and its status write.
  Either way the socket reported a terminal state — failed, or finished — that
  `GET /api/map/jobs/{job_id}` called cancelled, and Map Mode treats them
  differently.
- **A reconnecting Map Mode client no longer competes with its own dead
  socket (#6).** A client that drops and resumes overlaps with its
  predecessor — the server only learns the old socket is gone when it next
  touches it — and both handlers were draining one shared job queue. Every
  frame went to whichever of them won the race, so the resumed client saw a
  fraction of the stream, and a terminal frame taken by the dying handler was
  gone outright: the surviving client then waited forever on a job that had
  already finished, which is the same frozen panel from a third cause. Frames
  are now broadcast to one stream per connection, so overlapping sockets each
  see the whole stream. Reconnect replay is taken as a snapshot under the
  lock the fitting thread appends under, instead of iterating the live ring
  buffer — a frame landing mid-replay raised `RuntimeError: deque mutated
  during iteration` and dropped the client at exactly the moment it was
  trying to catch up. A socket that attaches after the job ended is now
  closed on the replayed terminal frame rather than heartbeating a finished
  job until the handler's 30-minute cap. Client input is read by its own
  task that posts to the same per-connection stream, so the handler has a
  single thing to read and a published frame can no longer sit unread behind a
  client message (or the reverse) until the next heartbeat. The fitting thread
  appends to that stream directly and only then nudges the event loop, and the
  handler bounds how long it goes without re-reading, so a frame is delivered
  whether or not the cross-thread wake-up lands while the handler happens to be
  parked — previously the frame and the wake-up were the same event, and a
  terminal frame stranded by that timing was the frozen panel again.
- **A cancelled map fit job can no longer be restarted (#6).** Cancelling a
  job that was still waiting its turn on the single-threaded executor only set
  a flag: when the executor eventually reached it, the fitting thread marked
  it `running` again, announced `job_started` to a client that had already
  stopped it, and paid for the whole-scan spectrum load to produce results
  nobody was listening for — while every job behind it kept counting the
  zombie as still ahead. Terminal statuses are now sticky, the fitting thread
  checks for cancellation before it starts, and `run_map_fit` checks again
  before the eager per-scan load rather than only inside the per-point loop.

### Changed
- **Map Mode fitting is faster on large scans (#6).** Despiking and the asPLS
  baseline depend only on a point's R1 spectrum, but were recomputed inside
  every requested Raman domain — three times per point for the default
  minerals+organics+hydration selection. They now run once per point and are
  shared across domains (fit results are unchanged; pinned by test).
  Fluorescence fitting batch-loads R1/R2/R3 for the whole scan instead of
  issuing three queries per point; on that path alone, a stored spectrum that
  will not decode is skipped for its own point (reported as a missing domain,
  as an absent row already was) rather than failing the run it is now loaded
  ahead of — which is exactly what it cost before batching, when those regions
  were read inside the per-point error handling. The R1 load feeding the Raman
  domains is unchanged: an undecodable spectrum still fails the job, because
  reporting it as a missing point would present damaged data as an ordinary
  gap in the map. Runs also log their scale up front
  (`Fitting N points x M domain(s)`, flagged when N > 200, where the sequential
  design stops being comfortable).

### Added
- **Zoomed mineral-region companion plot for average fits (#30).** Every
  average-spectrum fit overlay `fit-averages` (and so `process-new`) emits now
  has a companion `<stem>_fit_<lo>-<hi>.png` beside the full-range 500–4000
  cm⁻¹ plot, for both average kinds. The window is the configured
  `fitting.r1_fit_range` (default `[700, 1200]`, reproducing the historical
  `_700-1200` naming) and the filename tokens derive from it, so a non-default
  range self-describes. Render-only: same peaks, same model array, no refit —
  only R² is rescoped to the displayed window. No new flags.
### Fixed
- **Scan-context resolution now tolerates raw Loupe dir/manifest typos
  (#16).** `process-new`/`full-pipeline` preprocessing could fail to
  resolve a scan's working directory when the raw Loupe directory name
  (and its `loupe.csv` `human_readable_workspace` field) is misspelled
  relative to the DB-corrected `scan_name` — e.g. sol 1521's composite
  reductions live under `meteroite_sum_active_median_dark` on disk while
  the DB scan is `meteorite_sum_active_median_dark`. Manifest-based
  resolution now falls back to a typo-tolerant (edit-distance) match when
  no exact match is found, resolving only when a single candidate is
  unambiguously closest — ambiguous or too-distant cases still fail with
  the existing clear error rather than guessing.

## [5.6.0] - 2026-07-29

### Added
- **Optional atomic delivery handoff.** A successful `full-pipeline` run now
  records an explicit `not_configured` skip by default. When
  `SHERLOC_HANDOFF_DIR` is set, it inventories the completed scan's raw ACI
  PNGs, any mirrored colorized workspace PNGs, and required `spatial.csv` /
  `loupe.csv` companions, then atomically publishes a versioned
  `<run_id>.ready` manifest with portable locators and byte evidence. Invalid
  sources or an unwritable destination fail the run; no existing serving,
  ingestion, or database behavior is changed when the variable is absent.

## [5.5.0] - 2026-07-10

Closes #7: the transitional `context_images.file_path` column is
dropped. Ingestion, the web serve path, and the processing-side disk
resolver now use `r2_rel_key` exclusively — `file_path` carried no
information `r2_rel_key` lacked (every row of both serving databases had
been backfilled, the `pds:` sentinel rows included). Deploying this release requires running the new Alembic
migration (`17db1a1940d6`, `DROP COLUMN` via SQLite batch mode) against
both the team and public databases; no separate data re-sync is needed
since the locator was already the live read path before the drop.

### Removed
- **`context_images.file_path` column** (migration `17db1a1940d6`,
  down-revision `931df60632cb`). `downgrade()` re-adds it as nullable
  Text — the absolute paths cannot be reconstructed from `r2_rel_key`
  alone, so a downgrade cannot restore the original data.
- **`ImageInfo.file_path`** (`services/image_query.py`) — not part of
  the frozen `--json` CLI contract (verified via
  `tests/contract/test_cli_schema_contract.py` and a repo-wide grep of
  `tests/contract/`), so dropped outright rather than kept as a
  compatibility shim.

Processing-side half of #7 (prior entry, still accurate): the
disk-read sites derive their path from the stored relative locator
(`context_images.r2_rel_key`) via `<root> + locator`, exactly as the
serve path derives R2 keys.

### Added
- **`core.r2_keys.resolve_disk_path(rel_locator, *, data_root,
  pds_cache_dir)`** — the disk-edge inverse of `derive_rel_locator`:
  `loupe/…` locators resolve under `data_root`, `sol_NNNN/data_aci/…`
  under `pds_cache_dir`. Returns `None` (caller raises its own
  missing-file-equivalent error) for a missing / `pds:`-schemed /
  unrecognized locator, a failed traversal guard (mirrors
  `derive_r2_key`), or an unmounted (`None`) root. The `sol_NNNN` anchor
  accepts the `_colorized` variant.

### Changed
- **Processing-side disk reads use the locator, not `file_path`:**
  - `services/image_query.py` — `ImageInfo` gains `r2_rel_key` (populated
    from the ORM; `to_dict()` output unchanged for API compat); the
    service takes `data_root` / `pds_cache_dir` (config-derived defaults)
    and resolves every disk read (`load_image`, export, VICAR-label
    fallback) through `resolve_disk_path`. A `None` resolution raises the
    site's existing error type naming the locator — no silent fallback.
  - `services/segmentation.py` — the batch/single image queries select
    `r2_rel_key` (no longer `file_path`); reads resolve through
    `resolve_disk_path`. Service takes `data_root` / `pds_cache_dir`.
  - `core/coordinates.py` — the legacy local-FS fallback derives the
    Loupe workspace dir from `r2_rel_key` (colorized variant via
    `colorize_sol_segment` on the locator) + `data_root`/`pds_cache_dir`
    (threaded params, config-derived when unset). The R2 path is
    untouched.

## [5.4.0] - 2026-07-10

Context images are now identified by a stored **relative locator**
(`context_images.r2_rel_key`) — the string after `sherloc-aci/` in the
object's R2 key — instead of translating a machine-specific absolute
`file_path` at serve time. Part of #7 (the serve-path transition; the
processing-side `data_root + locator` conversion and the `file_path`
column drop remain tracked there).

### Added
- **`context_images.r2_rel_key` column + backfill** (migration
  `931df60632cb`): idempotent one-time translation of existing
  `file_path` rows using exactly the strip logic the serve path ran
  through v5.3.x (canonical per-tier roots + the known legacy team
  alias + any env-var overrides). `pds:<lidvid>` sentinel rows
  round-trip; rows matching no known layout stay NULL (they were not
  servable before either) and are logged.
- **`core.r2_keys.derive_rel_locator`** — structural locator derivation
  (anchored on the `sol_NNNN` segment) used by all ingestion writers
  going forward; no deployment paths in source.

### Changed
- **R2 key derivation is a single concatenation** (`sherloc-aci/` +
  locator). The per-tier strip-prefix table, `PHASE_*_STRIP_PREFIX`
  env fallbacks, legacy-ingestion aliases, and tier inference are
  deleted from `core/r2_keys.py`; `derive_workspace_key` is now a pure
  locator transform (no `PHASE_TIER` lookup). Tier isolation remains
  credential-side (bucket-scoped tokens) + per-tier databases.
- **Ingestion dual-writes** `file_path` (absolute, kept transitionally
  for processing-side disk reads and old-code rollback) and
  `r2_rel_key`. The PDS download step records the locator relative to
  the cache root when it resolves a `pds:` reference.
- **Env vars retired** (§5.5): `PHASE_TEAM_STRIP_PREFIX`,
  `PHASE_PUBLIC_STRIP_PREFIX`, `PHASE_TEAM_LEGACY_STRIP_ALIASES`,
  `PHASE_PUBLIC_LEGACY_STRIP_ALIASES` — no effect on a migrated
  database (the backfill migration alone consults them for parity).

### Notes
- **Schema + migration change**: deploys must run `alembic upgrade
  head` (the boot sequence does this) and then **re-copy each tier's
  database** to where it is served. Web ACI
  serving and Map Mode read `r2_rel_key` exclusively. A database whose
  schema was never migrated (column absent) fails at ORM query time —
  the boot-sequence `alembic upgrade head` is the guard for that case;
  a *migrated* row whose locator is NULL (matched no known layout)
  fails with the controlled `misconfigured_path` 500.
- `file_path` semantics are unchanged for processing-side disk reads;
  dropping the column (and converting those readers to
  `data_root + locator`) is deferred until the locator is proven on
  both tiers.

## [5.3.0] - 2026-06-27

Widens the name-authoritative `scan_type` resolver's calibration vocabulary so
the full mission corpus classifies without spuriously quarantining
calibration-target and engineering acquisitions. A follow-up to 5.2.0, applied
before the corpus was ever reclassified: validating the 5.2.0 resolver against
the full corpus (not just the golden fixture) showed it would have left ~half of
all scans with a `NULL` `scan_type` — the calibration-target, instrument-
diagnostic, and `detailed_*` naming families never appear in the golden fixture.

### Changed
- **`classify_scan_type` recognizes the calibration / engineering scan-name
  families** as `calibration` (regardless of spectrum count), in addition to
  the SRLC sequence code and AlGaN name: the AlGaN internal-cal lamp (now a
  substring match, so `SRLC*_AlGaN_*` / `passive_AlGaN_*` are caught, not only
  `AlGaN_*` prefixes); laser-off darks (`*laser_disabled*` / `*no_laser*`);
  cal-target materials (Teflon, Vectran, Orthofabric, Polycarbonate, Diffusil,
  nGimat); the external-cal meteorite; the maze focus/intensity target; laser
  power-state housekeeping (`power_on` / `power_off`); passive observations; and
  bare PPP intensity/SNR tests (`^\d+ppp`, anchored so science `detail_*ppp` /
  `survey_*ppp` acquisitions keep their geometry).
- **`detailed_*` now resolves to `detail` and `lines` to `line`** — variant
  spellings that the token-boundaried prefix rule did not match (and which the
  5.2.0 resolver would have quarantined).

### Notes
- `scan_type` (acquisition geometry) and `target_type` (mars/cal/engineering
  purpose) remain **orthogonal**: a real `survey`/`detail`/`line`/`HDR` geometry
  performed at a calibration or engineering target keeps its geometry. The
  widened vocabulary was verified value-blind against the full corpus to never
  assign `scan_type=calibration` to a `target_type=mars_target` scan; a
  cross-consistency test locks this so the two vocabularies cannot drift apart.
- Behavior-only change to the resolver (no CLI surface, schema, or migration
  change). Re-run `reclassify-scan-types` (dry-run first) to apply the corrected
  classification to an existing corpus.

## [5.2.0] - 2026-06-27

Name-authoritative scan classification at the source: the three classification
axes (`scan_type`, `scan_class`, `product_role`) are now derived from the scan
name rather than a spectrum-count heuristic, and a new analytical product-role
axis represents multishot acquisitions. All changes are additive and
backward-compatible; values for the existing corpus are corrected in place with
the new `reclassify-*` commands.

### Added
- **`ScanType` gains `line` and `HDR`.** These observation kinds were
  previously unrepresentable, so every `line`/`HDR` scan was mislabeled
  `detail`/`survey` by the count rule.
- **`classify_scan_type(scan_name, sequence_code, n_spectra)`** — a
  name-authoritative resolver (`models.spectra`). Calibration is keyed on the
  sequence code first (unshadowable); the kind is then matched from the name by
  a case-normalized, token-boundaried, ordered map (`survey` > `detail` >
  `line` > `HDR`; `cross`/`asterisk` inherit `line`). The spectrum-count rule
  is a fallback for explicitly-uninformative names only (empty / synthetic
  `pds_*` names); an informative-but-unrecognized name is **quarantined**
  (no guessed type written), guarding against silently mis-typing a future
  acquisition kind.
- **`product_role` axis** (`raw` / `canonical` / `alternate`; `NULL` for every
  non-multishot scan) on `ScanORM` and the `Scan` model, with a DB CHECK
  (Alembic revision `9b2e7c4a1f08`) enforcing enum membership and the role ⇒
  class/parent/sources couplings. For a multishot acquisition the
  `*_sum_active_median_dark` reduction is the counted `canonical` product; the
  raw is retained but not counted.
- **`classify_product_role` + multishot helpers** that distinguish the
  `*_median_all` / `*_sum_active_median_dark` reductions from the bare `*_all`
  spatial union (the `_all` naming collision).
- **`reclassify-scan-types`, `reclassify-scan-classes`, `reclassify-product-roles`
  CLI commands.** Each re-derives one axis in place with a dry-run default
  (`--apply` to write), a value-blind transition-count diff, a single
  transaction, a `--snapshot`/`--i-have-a-backup` gate before applying, a
  schema/migration preflight, a measurement-table no-mutation assertion
  (`spectra` / `fitted_peaks` content hash), and idempotence.

### Changed
- **`scan_class` now classifies bare trailing-underscore unions** (e.g.
  `detail_`, `line_`) as `composite` (previously stored `primary`).
- **Loupe ingestion sets `scan_type` name-authoritatively** at write time
  (`to_scan()`), so new ingests are classified correctly going forward.
- The PDS observation classifier (`PDSObservationGrouper.classify`) now routes
  through the shared resolver; PDS observations carry synthetic, kind-blind
  names, so they continue to fall back to sequence-code + spectrum count, with
  the historical "missing count ⇒ unclassified" contract preserved.

## [5.1.0] - 2026-06-25

### Fixed
- **Scan-point overlay stays registered when toggling the colorized ACI.** In
  Map Mode and the Workbench ACI viewer, switching to the colorized image
  previously left every overlay point offset by a near-constant ~28 px (the
  colorized ACI is a pure crop of the grayscale image, but the overlay kept
  using grayscale-frame coordinates). The coordinate resolver now reads the
  colorized workspace's own `spatial.csv` / `loupe.csv` so each variant's
  points are drawn in its own image frame.

### Added
- `GET /api/map/layers/{scan_id}` returns a `point_set_colorized` field (same
  shape as `point_set`, with its own Voronoi geometry) when a colorized ACI
  variant exists; otherwise `null`.
- `GET /api/scans/{scan_id}/points` returns `x_aci_pixel_colorized` /
  `y_aci_pixel_colorized` on each point when a colorized ACI variant exists.
- `resolve_display_coordinates(..., colorized=True)` resolves coordinates
  against the `sol_NNNN_colorized/` Loupe workspace. All of the above are
  additive and backward-compatible.

### Changed
- The `map_display_coordinates` cache is now keyed by
  `(scan_point_id, colorized)` so grayscale and colorized coordinates are
  cached independently (Alembic revision `0c0107a1bed5`). The table is a
  recomputable cache; the migration recreates it and existing entries
  repopulate on first access.

## [5.0.1] - 2026-06-23

### Fixed
- **`pds-ingest` no longer exits non-zero on a fully successful ingest.** A sol
  containing a zpz-only observation (a calibration intermediate with no RRS/RCS
  spectral product — e.g. Sol 921) previously recorded that expected skip as an
  error, so the command exited `1` despite ingesting all real data. Such
  observations are now classified as a non-fatal skip: reported as a warning,
  counted under a new `observations_no_spectral` field (CLI summary, `--json`,
  and `--report-json`), and excluded from the failure exit code. Genuine
  failures still exit non-zero.

## [5.0.0] - 2026-06-21

### Removed (BREAKING — CLI contract change)
- **`detect-confidence` command withdrawn.** The experimental false-alarm-probability
  (FAP) CLI command (shipped in v4.5.0) is removed. Per the CLI stability invariant
  (`docs/INVARIANTS.md` §1), removing a published command is breaking and triggers
  this **major-version bump**. The command's intended applications fell outside the
  validated scope of the underlying method, so it carried no supported user surface.

### Changed
- Documentation updated to reflect the removed command (README,
  `docs/architecture.md`, `docs/METHODS.md`, `docs/INVARIANTS.md`). The despike/ML
  cosmic-ray path and all other commands are unaffected — this is a
  CLI-surface-only change.

## [4.5.0] - 2026-06-18

### Changed
- **ML cosmic-ray despike model promoted to v1.3 ("v13c").** The v1.3 retrain uses
  the same recipe as v1.1 with cleaned training labels: it lifts blind-spot
  generalization recall while preserving protection (no regression) and removes
  cosmic rays v1.1 missed. The frozen in-code model identity
  (`sherloc_pipeline.ml_despike.manifest.ModelManifest`) changes:
  - name / artifact: `v1_stageB_v11` → `v1_stageB_v13c`
  - provenance label: `ml_v1.1_tau_matched` → `ml_v1.3_tau_matched`
  - ONNX sha256: `3bff18ec…f0f9` → `9668a0b2ca257ce333d57e3f76598dda8cb5c1839e2fde6bd955086d959be0ba`
  - source checkpoint sha256: `002970cd…ce28` → `a77cd435d65631a8728c9d39c01c31dd30805ac37062b8c48937be6fb3594881`
  - tau R1: `0.29101562500044187` → `0.29882812500038747`; fluorescence
    (R2/R3): `0.273437499999351` → `0.2656250000008831`
  - download URL: `model-cr-despike-1.3/v1_stageB_v13c.onnx`

  Region windows, `n_channels` (2148), `opset` (18), and the runtime
  (onnxruntime 1.26.0, CPUExecutionProvider, fp32) are **unchanged**. The
  integration parity gate (`scripts/verify_ml_despike_parity.py`) passes at zero
  symmetric difference on the golden batch at the v1.3 operating point.
- **`cosmic_ray_masks` regenerated at v1.3** across all science scans; the
  superseded `ml_v1.1_tau_matched` rows were removed. The display despike and ML
  spike markers now serve v1.3 masks. This is **masks-only**: fitted peaks, mineral
  IDs, fluorescence groups, and manual review decisions are unchanged — a full ML
  re-fit on v1.3 is a separate, gated effort. The public tier is unchanged (ML
  disabled until PDS EDR availability).
- Golden `ml` regression anchor (`tests/golden/sol_921_detail_1_ml/`) regenerated
  at v1.3. Fitted peaks, review decisions, and calibration arrays are
  **byte-identical** to the v1.1 anchor; the v1.3 difference is additional
  cosmic-ray removal that does not disturb any fitted band.

### Fixed
- `sherloc_pipeline.__version__` corrected from a stale `2.0.0` to track the
  package version (`pyproject.toml`).

## [4.4.2] - 2026-06-17

### Fixed
- The channel overlay marks tier 1 channels flagged by this pipeline's
  dark-frame test. Of the 36 anomalous pixels (Jakubek et al. 2025, Supplemental
  Tables S3 and S4), the test flagged 25 (`both`). The paper lists the other 11
  (`jb25`, tier 2) and the dark-frame test did not flag them. The remaining
  channels come from the dark-frame test alone (`dark_veto`).

## [4.4.1] - 2026-06-12

### Fixed
- ML despike spike markers now render only on single-point views, where "this
  displayed trace was repaired at these positions" is literally true. Multi-point
  views (average/subset) previously rendered the union of per-point masked channels
  as on-trace markers (e.g. 247 markers on a 100-point trim-mean), overstating the
  effect on the displayed trace; they now show a one-line provenance note with the
  union count. The CSV `spike_mask` column follows the same rule. Marker eligibility
  is bound to the committed spectrum's selection context (not live UI state), so
  selection transitions and failed refetches cannot render a stale aggregate mask as
  a point mask. modz markers (computed on the displayed trace) and the detector-channel
  overlay are unchanged; the `masked_positions` API field is unchanged. (#12)

## [4.4.0] - 2026-06-12

### Added
- `masked_positions` on the average/point/subset spectra responses — indices into
  the **served** arrays where stored-mask (ml) despike replaced channels (empty on
  `none`/`modz`; R123 stitch is position-preserving so positions equal absolute
  channels). The Workbench now renders the same spike-removal markers in ML mode as
  in modz mode, behind the existing overlay toggle, with method-aware labels; the CSV
  export emits the `spike_mask` column in ML mode with a `# spike_mask_method:`
  provenance header. (#8)
- Added an optional overlay for 121 detector channels flagged by this pipeline's
  2026 detector characterization (108 in tier 1 and 13 in tier 2 in this release). The 2026 detector characterization was
  cross-checked against the list of anomalous pixels (Jakubek et al. 2025,
  Supplemental Tables S3 and S4). `GET /api/spectra/badpix?region=` returns
  positions in the served arrays. The overlay is off by default and operates
  independently of cosmic-ray despiking. Hollow blue diamonds show the tier
  and source on hover. Enabling the overlay adds the `badpix` CSV column. (#9)

### Fixed
- References panel: corrected the Jakubek et al. citation year (2024 → 2025;
  DOI-verified).

## [4.3.0] - 2026-06-12

### Added
- `despike_method` selector (`none | ml | modz`) on the spectra read endpoints —
  query param on `GET /api/spectra/{scan_id}/average` and
  `GET /api/spectra/{scan_id}/point/{idx}`, body field on
  `POST /api/spectra/{scan_id}/subset`. The legacy `despike: bool` keeps working
  (`true` → `ml`); an explicit `despike_method` takes precedence. `modz` runs the
  legacy rolling-median modified-z despike live on the **served** R1 array
  (display-level, matching the legacy Workbench client step; the CLI pipeline's
  per-spectrum pre-fit modz is unchanged). Non-R1 regions under `modz` are served
  non-despiked with `despike_missing_regions` disclosing the gap. New additive
  response field `despike_params_used` (populated on the modz path only).
- `ml_mask_count` on the scan detail response: count of stored cosmic-ray mask rows
  for the scan. 0-safe on mask-less scans and pre-migration databases (never a 500).
  Clients gate ML despike availability on `> 0`.
- Workbench **despike method selector (None | ML | modz)** in the processing chain.
  ML applies the stored masks server-side at fetch, with provenance displayed
  (precise method string, masked-channel count, composite all-or-none missing-regions
  warning); modz keeps its tunable client-side step; the method enum selects exactly
  one application site, so two despike methods can never apply to one rendered
  spectrum. The ML option is disabled with a hint when the scan has no stored masks;
  modz is disabled outside R1.

### Fixed
- The ML despike shipped in 4.2.x was only reachable through the Scan Detail view,
  which nothing in the app routes to. The despike controls are now first-class in
  the Workbench, where scans actually open. (#6)

## [4.2.1] - 2026-06-11

### Added
- `backfill-masks` CLI command: populates the `cosmic_ray_masks` table for
  already-processed scans by running the ML despike detector over each scan's
  normalized spectra and persisting the per-(point, region) channel masks —
  **without re-fitting**. Masks-only: `fitted_peaks`, mineral IDs, fluorescence
  groups, and manual review decisions are left untouched (preprocessing performs no
  DB writes; the only write is to `cosmic_ray_masks`). Idempotent; supports `--sol`,
  `--science`, `--no-engineering`, `--data-dir`, `--results-dir`, and `--dry-run`.
  Requires the `ml-despike` extra (onnxruntime). The masks produced are identical to
  those `full-pipeline` would persist (same despike path and provenance/method
  string).

  This is the supported path to make the web despike toggle functional for the
  existing mission dataset after upgrading to 4.2.x — deploying the 4.2.x image alone
  leaves the toggle present but empty until masks are backfilled. The full re-fit (ML
  despike feeding the fitting stage) remains deferred pending a golden-baseline
  fit-sensitivity assessment.

## [4.2.0] - 2026-06-11

The cosmic-ray despike step gains a method selector and the ML CR detector (v1.1)
becomes the **default method**: `despike_method ∈ {ml, modz, none}`, resolved
CLI > config > default `ml`. Detection runs on the raw ACTIVE/DARK planes from the
Loupe workspace at the frozen operating point; replacement uses the existing
interpolation at the existing despike stage, so `modz` output remains byte-identical
to pre-change behavior (verified against the frozen `tests/golden/sol_921_detail_1/`
anchor).

### Added
- `--despike-method {ml,modz,none}` on `full-pipeline`, `process-new`, and `plot`
  (additive; default defers to config). Invalid values are rejected at parse time
  with the choice list.
- New `sherloc_pipeline.ml_despike` package: frozen model manifest (sha256-pinned
  ONNX artifact, per-region thresholds), sha256-verified fetch-and-cache, 8-channel
  featurization port, ONNX CPU detector. Requires the new optional extra:
  `pip install 'sherloc-pipeline[ml-despike]'` (onnxruntime; the base install stays
  lean and `modz`/`none` never import any ML runtime).
- `cosmic_ray_masks` satellite table (Alembic migration included): per-(point,
  region) channel-index masks with full provenance (method `ml_v1.1_tau_matched`,
  model sha256, per-region tau), attached to the DARK_SUBTRACTED spectrum row with
  CASCADE lifecycle. Run provenance (including the installed onnxruntime version) is
  recorded in pipeline metadata and a `cr_masks.json` run artifact.
- `plot` applies despiking per the selected method: `ml` applies **stored** masks
  from the database (`SHERLOC_DB_PATH`; `plot` never runs inference), `modz` computes
  the legacy method live, `none` renders raw. Spectra without stored masks render
  non-despiked with an aggregated once-per-invocation note; every render prints an
  effective-despike-state summary line.
- New ml default-path golden anchor `tests/golden/sol_921_detail_1_ml/` and a
  `--despike-method` flag on `scripts/generate_golden_baseline.py`.
- **Web stored-mask despike toggle**: a `despike` query parameter on
  `GET /api/spectra/{scan}/average`, `GET /api/spectra/{scan}/point/{idx}`, and
  `POST /api/spectra/{scan}/subset` (plus `despike` on `SubsetRequest`). When set, the
  server applies the **persisted** cosmic-ray masks using the same interpolation
  helper the pipeline uses — no model inference ever runs on the serving host.
  Responses gain additive, defaulted fields (`despike_applied`, `despike_method`,
  `n_masked_channels`, `masked_channels` on the point endpoint,
  `despike_missing_regions` and `n_uncovered_contributor_channels` on composite
  views). R123 is despiked constituent-first and all-or-none; composite views disclose
  the derived uncovered-contributor count (207 of 2148 for the R123 summation view).
  Because the new fields are optional with defaults, `API_SCHEMA_VERSION` stays
  `1.0.0`. The Scan Detail spectrum view gains a despiked-by-default toggle with a
  no-stored-mask indicator. `POST /api/process/despike` is unchanged (modz-only in v1).
- `docs/METHODS.md` gains a power-user section on the ML detector (input contract,
  featurization, frozen operating point, artifact identity, runtime policy, and
  coverage limits).

### Changed
- **Default despike method is `ml`** (config `preprocessing.despike.method: "ml"`).
  Pipeline outputs produced with the default change accordingly; `--despike-method
  modz` reproduces legacy outputs byte-identically. The legacy golden suite is
  verified under explicit `modz` (`pytest -m slow`).
- Internal service API: `PreprocessingService.run_scan(despike_r1: bool)` was replaced
  by `run_scan(despike_method: Optional[str])`; `none` reproduces the former
  `despike_r1=False` behavior exactly. (Internal kwargs only — the CLI surface is
  unchanged and additive.)

### Removed
- **Compatibility note:** the unwired `fluorescence_fitting.despike_enabled` config
  key was removed. It was read by no code path and had zero behavioral effect; the
  unified `despike_method` surface replaces it. Configs still carrying the key are
  unaffected (unknown keys are ignored), and fluorescence-frame despiking is now
  governed by `despike_method` (`ml` screens the covered R2/R3 contributions; `modz`
  preserves the legacy never-despiked fluorescence behavior).

## [4.1.17] - 2026-05-24

Backend fix for a UI regression: any scan whose `context_images.file_path` carried a
pre-v4.1.9 NAS-mount prefix (recorded as the new `PHASE_TEAM_LEGACY_STRIP_ALIASES`
default) returned **HTTP 500 `misconfigured_path`** on every ACI-resolving endpoint
(`/api/images/{id}/aci`, `/api/scans/{id}`, `/api/map/layers/{id}`), making the
affected scans unbrowsable in Workbench + Map Mode. These rows had been failing since
the v4.1.9 R2 migration shipped.

`core/r2_keys.py` now accepts per-tier *legacy aliases* in addition to the canonical
strip prefix. Legacy aliases share the same R2 byte layout under `sherloc-aci/<rel>/`
(rclone preserves the post-prefix tree), so the alias resolves to an identical key
without code- or data-layer changes elsewhere. The default carries the single
known-in-flight team-tier alias; deployments may add more via the new
`PHASE_TEAM_LEGACY_STRIP_ALIASES` / `PHASE_PUBLIC_LEGACY_STRIP_ALIASES` env vars
(colon-separated).

Tier-isolation invariants preserved — the public tier rejects team-tier legacy
aliases (and vice versa); the path-traversal guard still applies post-strip.

### Added
- `TIER_TO_LEGACY_STRIP_ALIASES` table + `_resolve_strip_prefix` helper in
  `src/sherloc_pipeline/core/r2_keys.py`.
- `PHASE_TEAM_LEGACY_STRIP_ALIASES` + `PHASE_PUBLIC_LEGACY_STRIP_ALIASES` env vars
  (colon-separated path list).
- 4 new tests in `tests/unit/web/test_r2_reader.py` covering legacy-alias acceptance
  + tier-isolation + post-strip traversal-guard preservation.

### Changed
- `derive_r2_key()` and `derive_workspace_key()` now accept either the canonical strip
  prefix OR any per-tier legacy alias. Behavior for canonical-prefix paths is
  unchanged.
- `pyproject.toml` version bumped 4.1.16 → 4.1.17.

## [4.1.9] - 2026-05-18

Backend fix: `/api/map/layers/<scan_id>` returned **HTTP 400** for every
scanner-workspace scan in the containerized deployment, because `core/coordinates.py`
did direct local-FS reads against the per-tier strip-prefix root +
`loupe/<sol>/<scan>/<workspace>/{spatial,loupe}.csv`, which works on the legacy
runtime but fails in the docker container that has no local SHERLOC data mount
(production is pure-R2).

v4.1.9 extends the R2-resolver pattern to cover Loupe-workspace companion files via a
new shared module `web/r2_reader`, adds the `spatial.csv` + `loupe.csv` fetch path to
`coordinates.py`, and refactors `web/routes/images.py` to import the shared primitives
(zero behavior change for ACI fetches).

### Added
- `src/sherloc_pipeline/web/r2_reader.py`: shared R2-reader module. Public API:
  `get_r2_client_and_config`, `is_r2_mode`, `derive_r2_key`, `r2_get_bytes`,
  `r2_head_exists`, `find_colorized_key`, `colorized_variant_exists`,
  **`get_working_file(file_path, filename)`** (NEW — companion-file fetch),
  `set_r2_client_for_tests`, `reset_r2_client_for_tests`. Tier→strip-prefix +
  tier→bucket constants preserved unchanged from v4.1.7. Tier isolation remains
  dual-enforced (code-side strip-prefix table + credential-side R2 bucket scoping).
- `core/coordinates.py:resolve_display_coordinates` and `_resolve_scanner_workspace`:
  new `workspace_reader` keyword arg (`Callable[[str, str], bytes] | None`). When
  provided, the resolver fetches `spatial.csv` + `loupe.csv` via the callable
  (production: `r2_reader.get_working_file`; tests: moto-backed mock), materializes the
  bytes through a `tempfile.TemporaryDirectory()`, then calls the unchanged FS-bound
  `load_spatial_table`. R2-404 from the reader maps to `CoordinatesUnavailableError`
  with an explicit "Loupe workspace files not found in R2 for scan `<id>`" message;
  500/502/504 propagate unchanged.
- `web/routes/map.py:get_map_layers` + `start_map_fit`: branch on
  `r2_reader.is_r2_mode()` to inject `get_working_file` in production (PHASE_TIER +
  AWS_* env set) and `None` for legacy local FS reads in dev.
- `tests/unit/web/test_r2_reader.py` (NEW): moto-backed per-tier resolve +
  cross-tier 403→502 + missing 404 + misconfigured_path + traversal + timeout 504;
  `is_r2_mode` env-var branching.
- `tests/unit/core/test_coordinates.py` (NEW): R2-path happy + 404 + 5xx-propagation
  + malformed-CSV + legacy-FS-path happy + missing.

### Changed
- `src/sherloc_pipeline/web/routes/images.py`: removed the inlined R2 client +
  key-derivation + GET/HEAD machinery and imports the same primitives from
  `web.r2_reader`. Behavior is unchanged; all existing
  `tests/unit/web/test_images.py` cases pass against the refactored module without
  modification.
- `tests/unit/web/test_images.py`: reaches into `web.r2_reader` instead of
  `web.routes.images` for the shared test-injection helpers. The route-level
  `_SCAN_ID_BANNED` regex stays in `images.py`.

### Migrated R2 path
Production containers reach R2 from two code sites; the same per-tier strip-prefix +
bucket scoping applies to both:

| Caller | Endpoint | R2 key shape (team example) |
|---|---|---|
| `web/routes/images.py:get_aci_image` | `GET /api/images/<scan_id>/aci` | `phase-team/sherloc-aci/<rest>/img/<aci>.{PNG,IMG}` |
| `core/coordinates.py` (via `routes/map.py:get_map_layers` + `start_map_fit`) | `GET /api/map/layers/<scan_id>`, `POST /api/map/fit` | `phase-team/sherloc-aci/<rest>/{spatial.csv,loupe.csv}` |

`<rest>` derives from `Path(file_path).parent.parent.relative_to(strip_prefix)` where
`strip_prefix` is the per-tier `TIER_TO_STRIP_PREFIX[tier]` value (distinct team /
public roots; see `web/r2_reader.py`). No new R2 prefix shape introduced; only a new
filename within the existing per-scan workspace directory.

## [4.1.8] - 2026-05-18

Frontend-only fix for two Auth0-related bugs:

- **Bug A — cross-tool SSO silent flow:** the SPA now calls
  `getTokenSilently({ cacheMode: 'on' })` on mount, so users navigating from the apex
  dashboard or the viewer inherit the Auth0 session via hidden iframe without clicking
  "Log in". Failure paths (`login_required`, `consent_required`,
  `interaction_required`) are silenced; unexpected errors get a sanitized
  console.warn (no token/URL leak).
- **Bug B — ACI image + map-layer fetches lacked Bearer auth:** the frontend
  previously used `new Image() + img.src = url` (browser-native, no `Authorization`
  header) and raw `fetch('/api/map/layers/...')` (bypassed the auth-attaching
  `fetchJson` wrapper). Both produced 401 `authn failed reason=no_credential` under
  Auth0 mode (worked under legacy CF Zero Trust cookie auth). v4.1.8 introduces
  authenticated helpers `fetchAciImage()` (fetch → blob → decoded HTMLImageElement)
  and `getMapLayers()` (typed wrapper over `fetchJson`), and a typed
  `AuthRequiredError` for "Log in required" UI states.

The backend resolver (`src/sherloc_pipeline/web/routes/images.py`) is **unchanged**
from v4.1.7 — the bug is purely in frontend HTTP discipline. Backend
`tests/unit/web/test_images.py` still pass without modification.

### Changed
- `src/sherloc_pipeline/web/frontend/src/lib/auth.ts`: add `bootstrapAuthReady`
  promise (auth-readiness gate for protected helpers). Add silent-SSO call in
  `buildAuth0Session()` after `createAuth0Client` returns and BEFORE the
  redirect-callback handler path. Narrow error catch (only expected Auth0 errors
  silenced).
- `src/sherloc_pipeline/web/frontend/src/lib/api.ts`: add `AuthRequiredError` class;
  add private `ensureAuthenticated()` gate; add `fetchAciImage(scanId, opts)`
  (replaces direct `<img src=>` usage) and `getMapLayers(scanId)` (typed,
  auth-attaching wrapper). Mark `getAciImageUrl()` `@deprecated` (kept for any
  unmigrated caller).
- `src/sherloc_pipeline/web/frontend/src/components/AciViewer.svelte`: `loadImage()`
  switches to `fetchAciImage`; preserves the stale-load guard; handles
  `AuthRequiredError` → renders a "Log in to view ACI image" placeholder.
- `src/sherloc_pipeline/web/frontend/src/lib/renderers/BaseImageRenderer.ts`:
  `loadImage(url)` replaced with synchronous `setImage(img)` (the caller now owns the
  fetch).
- `src/sherloc_pipeline/web/frontend/src/components/map/MapMode.svelte`: swap
  `aciUrl: string` → `aciImage: HTMLImageElement | null`; both
  `/api/map/layers/...` raw fetches → `getMapLayers()`; add a stale-load guard and a
  map auth-required UI state.
- `src/sherloc_pipeline/web/frontend/src/components/map/MapCanvas.svelte`: accepts
  `aciImage` / `colorizedAciImage` / `aciLoading` props instead of URLs;
  `loadImage()` replaced with `applyActiveImage()` (sync).

### Note on test coverage
The repo did not yet carry a JS test runner (vitest) at v4.1.8; coverage for the new
auth helpers was added in a later release. Backend `pytest
tests/unit/web/test_images.py` passes (resolver unchanged from v4.1.7), and
`svelte-check` is clean.

## [4.1.7] - 2026-05-15

Implements the R2-aware SHERLOC ACI resolver (hierarchical-key model). Produces the
`ghcr.io/archaeon-ai/sherloc-pipeline:v4.1.7` image.

### Added
- `src/sherloc_pipeline/web/routes/images.py`: full rewrite of the ACI endpoint.
  Replaces local-FS reads with R2 GET via a boto3 S3 client cached at module level.
  A per-tier strip-prefix table (team data root → `phase-team`; public PDS data root
  → `phase-public`; defaults documented in the source and overridable via
  `PHASE_TEAM_STRIP_PREFIX` / `PHASE_PUBLIC_STRIP_PREFIX` env vars) derives the R2 key
  from the DB-stored `context_images.file_path`. Preserves the existing route surface
  (`colorized`, `enhanced`, `upscale` query params; VICAR `.IMG` → PNG in-process
  conversion via tempfile shim through the existing `read_aci_image` helper). New
  module-level helpers: `_get_r2_client_and_config`, `_derive_r2_key`,
  `_r2_get_bytes`, `_r2_head_exists`, `_find_colorized_key`,
  `colorized_variant_exists` (public predicate for `routes/map.py`).
- `boto3>=1.34.0` in the `[web]` optional-dependency extra.
- `moto[s3]>=5.0.0` in the `[dev]` extra for the new R2 test fixtures.
- `tests/unit/web/test_images.py`: full rewrite around a moto-backed S3 mock. New
  tests: team-tier resolve (200), public-tier VICAR convert, missing-object 404,
  cross-tier credential 403→502, R2 timeout → 504 upstream_timeout, R2 non-timeout
  BotoCoreError → 500 upstream_error, misconfigured-path 500 (DB tier ≠ file_path
  prefix), `pds:` LIDVID returns 500 misconfigured_path (an unresolved on-demand ref
  is broken ingestion), colorized variant via R2 (SHA-asserted against base),
  colorized fall-back to base, resolver-config edge cases (PHASE_TIER unset, invalid
  tier, key derivation, path-traversal).
- `src/sherloc_pipeline/web/config_check.py`: new `_check_r2()` — enforces PHASE_TIER
  + AWS_ACCESS_KEY_ID + AWS_SECRET_ACCESS_KEY + AWS_ENDPOINT_URL when
  `SHERLOC_AUTH_MODE=auth0`. Fails container startup loudly rather than at first ACI
  request. Defense-in-depth for the same condition the resolver maps to HTTP 500
  "tier_unset" at request time.
- `tests/unit/web/test_config_check.py`: new tests covering the R2 env-var requirement
  under auth0 mode + the dev-mode bypass.
- `Dockerfile`: build-time smoke check extended with `import boto3`.

### Changed
- `src/sherloc_pipeline/web/routes/map.py`: colorized-variant availability now probes
  R2 (via `colorized_variant_exists`) instead of the local FS. Same API-stable
  predicate; the backing store differs.
- `pyproject.toml` version: 4.1.6 → 4.1.7.
- `requirements-lock.txt` regenerated (boto3 + botocore + s3transfer + jmespath added;
  urllib3 bumped per the boto3 transitive requirement).

## [4.1.6] - 2026-05-15

GHCR publish workflow. Produces the `ghcr.io/archaeon-ai/sherloc-pipeline:v4.1.6`
image.

### Added
- `.github/workflows/publish.yml`: tag-triggered GHCR publish for `v*` tags. Builds
  the Dockerfile `runtime` stage on `linux/amd64`, logs into GHCR with
  `GITHUB_TOKEN`, and pushes `ghcr.io/archaeon-ai/sherloc-pipeline:<tag>`.
  Supply-chain extras (cosign sign, SPDX SBOM, SLSA provenance) intentionally
  deferred to a follow-up — see the comment header in the workflow file.

### Fixed
- `Dockerfile` stage 2: align the pre-built `phase-platform-auth` wheel URL with the
  `pyproject.toml` pin so both reference `archaeon-ai/phase-platform-auth@v0.1.0`.

## [4.1.5] - 2026-05-08

### Fixed
- `core/data_ingestion.restructure_fluorescence_data` and `create_r123_spectrum`
  skipped past interleaved `R{1,2,3}_Channel*` header rows in raw Loupe
  `darkSubSpectra*.csv`, restoring `sherloc plot --domain fluor` and `--domain both`
  against R2/R3 from raw workspaces. The database ingest path (which has its own
  section-header guard) was unaffected.

## [4.1.4] - 2026-05-07

### Fixed
- `docker-entrypoint.sh`: launch uvicorn with
  `--factory sherloc_pipeline.web.app:create_app` rather than importing `app`
  directly. The `runtime` stage's smoke check already imports `create_app`, but the
  entrypoint was still resolving `sherloc_pipeline.web.app:app`, which raised
  `AttributeError` at container start.

## [4.1.3] - 2026-05-07

### Fixed
- `Dockerfile` stage 3: drop `--no-index` from the final `pip install`. The PEP 517
  build for the direct-URL `phase-platform-auth` extra needs to fetch its build
  backend (hatchling) from PyPI; `--no-index` blocked that. `/wheels/` is still
  authoritative via `--find-links` for locked deps.

## [4.1.2] - 2026-05-07

### Fixed
- `Dockerfile` stage 3: install `git` in the runtime image too. pip resolves the
  `phase-platform-auth @ git+https://...` direct-URL specifier by cloning the URL even
  when a matching wheel exists in `/wheels/`; `--no-index` does not disable direct-URL
  fetches. Stage 2's pre-built wheel is kept as defense in depth.

## [4.1.1] - 2026-05-07

### Fixed
- `Dockerfile` stage 2: pre-build a wheel for the `[web]` extra's git-URL
  `phase-platform-auth` dep into `/wheels/` so stage 3 can resolve it offline
  alongside the other locked-dep wheels.

## [4.1.0] - 2026-05-06

Auth0 JWT validator switchover. The validator now lives in
[`archaeon-ai/phase-platform-auth`](https://github.com/archaeon-ai/phase-platform-auth)
v0.1.0; SHERLOC consumes it as a runtime dependency rather than shipping a parallel
implementation. CFAccessValidator, DevValidator, and the FastAPI dependency continue
to live in this repo.

### Added
- New runtime dependency `phase-platform-auth >= 0.1.0, < 1` (web extra). Pinned to
  the v0.1.0 git tag until PyPI publish.

### Changed
- `sherloc_pipeline.web.auth.Auth0Validator` is now a re-export of
  `phase_platform_auth.Auth0Validator`. `TokenClaims`, `AuthError`,
  `JWKSUnavailableError`, and `build_www_authenticate` likewise route to the package.
  The SHERLOC import surface is unchanged.
- DevValidator synthetic claims now carry `phase:team-member`; the legacy
  `sherloc:internal` was retired.
- `SHERLOC_AUTH0_IDENTITY_CLAIM_URI` is now mandatory in `auth0` mode; startup fails
  fast if unset. Better than a silent role-name mismatch at runtime.
- The default `WWW-Authenticate` realm is now `m2020-phase`. Override via
  `SHERLOC_AUTH_REALM`.

### Removed
- The legacy `{role_claim_uri}/roles` backward-compat path. An instance running
  without `SHERLOC_AUTH0_IDENTITY_CLAIM_URI` will refuse to start.
- `SHERLOC_AUTH0_ROLE_CLAIM_URI` env var (no longer read by the validator factory or
  the `/api/config` builder).
- Conformance test suite for the Auth0 validator (`tests/unit/test_auth0_validator.py`)
  — replaced with a smoke test that confirms the import surface routes to the package.
  The conformance suite itself lives in the `phase-platform-auth` package.

## [4.0.0] - 2026-04-28

First public release. v4.0.0 supersedes the prior v3.0.0 stable release; the CLI
surface (`full-pipeline`, `plot`, `apply-review`) and Python API
(`sherloc_pipeline.api.spectral`) of v3.0 are preserved.

### Security
- CF Access JWT signature validation now enforced on all authenticated routes.
  Validation covers signature (against the live JWKS), issuer, audience, and expiry.
  The `Cf-Access-Authenticated-User-Email` convenience header is no longer trusted.
- The CORS allowlist is now env-driven via `SHERLOC_CORS_ALLOWED_ORIGINS`; the
  default is empty (no cross-origin requests).
- JWKS unavailability returns HTTP 503 (not 401), with a 24-hour grace window during
  which a stale cache is reused.
- Dev escape hatch: `SHERLOC_AUTH_MODE=dev` bypasses validation and logs a prominent
  startup warning.

### Added
- Web UI (FastAPI + Svelte) with averaged- and per-point spectral exploration,
  classification profiles, and user preferences.
- Map Mode: WebGL-rendered scan-point map with on-demand fitting, push-WebSocket job
  updates, and an inline spectrum viewer.
- PDS4 ingestion (`sherloc pds-ingest`) for Mars 2020 SHERLOC archive data published
  through the PDS Geosciences Node.
- PIXL Pixlise ingestion (`sherloc pixl-ingest`) for cross-instrument context.
- Fluorescence fitting engine (`fit-fluor`, `core/fluor_fitting.py`) with an agnostic
  AICc default and an optional hypothesis-driven strategy. Group assignment for Ce³⁺
  doublet (anhydrite), Ce³⁺ phosphate, and silicate-defect bands.
- Unified peak persistence: `fitted_peaks.fit_modality` discriminates `minerals`,
  `organics`, `hydration`, and `fluorescence`. New `backfill`, `persist-peaks`, and
  `extract-training` CLI commands.
- Cross-modal annotation: fluorescence groups co-scored against Raman mineral
  assignments at the same scan point.
- R1 (523-channel) and R123 (2148-channel) spectrogram visualization pipelines.
- Grain segmentation and morphometry (optional SAM-based, behind the `[ml]` extra).
- Loupe-polynomial wavelength/wavenumber calibration; R123 stitching via Loupe
  overlap summation.
- Parallel per-point fitting for all four domains (configurable via
  `fitting.parallel_workers` and `fluorescence_fitting.parallel_workers`).

### Changed
- The database default location is now repository-relative (`./phase.db`,
  `./phase_pds.db`) rather than a hardcoded local path.
- Web UI configuration is now fully env-driven (`SHERLOC_DB`, `SHERLOC_ACCESS_MODE`,
  `SHERLOC_CORS_ALLOWED_ORIGINS`, `SHERLOC_CF_TEAM_DOMAIN`, `SHERLOC_CF_AUDIENCE`,
  `SHERLOC_AUTH_MODE`).
- Tests are installable on a fresh clone (no absolute paths).

### Removed
- Personal-infrastructure references (paths, hostnames) scrubbed from tracked content.
- Internal coordination tooling and scratch files untracked.
- Experimental research scripts are no longer shipped (kept locally by maintainers;
  not a public surface).

## [3.0.0] - 2024-12-02

### Added

#### New `sherloc plot` Command
A flexible spectral plotting command with three modes:

- **Averaged mode**: Average all points in a scan with optional processing
  ```bash
  sherloc plot --sol 0921 --target Amherst_Point --scan detail_1 \
    --background fs --baseline --fit --export both
  ```

- **Subset mode**: Average specific points (ad-hoc label averaging)
  ```bash
  sherloc plot --sol 0921 --target Amherst_Point --scan detail_1 \
    --points 21,41,49,71,86 --avg trim-mean --baseline --fit
  ```

- **Point mode**: Process single point from Loupe data
  ```bash
  sherloc plot --sol 0921 --target Amherst_Point --scan detail_1 \
    --point 91 --background fs --baseline --fit
  ```

#### Processing Options
- `--background as|fs`: Background subtraction (arm stowed or fused silica)
- `--bgscale auto|<float>`: Automatic PPP-based scaling or explicit value
- `--baseline`: asPLS baseline correction
- `--fit`: Gaussian peak fitting with AICc model selection
- `--single-peak <center>`: Fit exactly one Gaussian near specified position
- `--n-peaks <n>`: Limit automatic peak detection to N peaks maximum
- `--min-snr <float>`: Override minimum SNR threshold (default: 3.0)
- `--fwhm-min <float>`: Override minimum FWHM filter (default: 30 cm⁻¹)
- `--fwhm-max <float>`: Override maximum FWHM constraint (default: 90 cm⁻¹)

#### Python API
New `sherloc_pipeline.api.spectral` module for Jupyter notebook workflows:

- `process_scan_average()`: Process averaged spectrum from Loupe data
- `process_subset_average()`: Process subset of points
- `process_point()`: Process single point from Loupe data
- `load_point_spectrum()`: Load from existing pipeline outputs
- `load_reference_spectrum()`: Load reference mineral spectra
- `plot_spectrum()`: Generate single spectrum plots
- `plot_overlay()`: Generate multi-spectrum comparison plots

#### Example Notebook
- `notebooks/spectral_analysis_example.ipynb`: Complete API usage examples

#### Background Configuration
- Background file paths now configurable via `config.yaml`
- Column name mappings for different background formats
- Interpolation sanity checks with warnings for edge cases

### Changed

#### Dependencies
- Requires Python 3.9+ (was 3.8+) due to `list[int]` type hints
- Relaxed version constraints: `matplotlib>=3.5.0`, `Pillow>=9.0.0`
- Development dependencies (`pytest`, `ruff`, `jupyter`, `ipykernel`) moved to optional `[dev]` extra

#### Baseline Correction
- **CRITICAL FIX**: `baseline_aspls()` now uses all `BaselineParams` fields
  - Previously ignored: `asymmetric_coef`, `iters`, `tol`
  - Now correctly passed to `pybaselines.Baseline.aspls()`
  - Ensures consistent baseline behavior across full-pipeline and sherloc plot

#### Documentation
- PRD renamed to `docs/PRD.md`
- README updated with Python API section and examples
- New `docs/API.md` for API reference

### Fixed
- Background interpolation now warns when spectrum exceeds background range
- PPP scaling warns for missing or zero values
- Baseline parameters properly propagated to asPLS algorithm

### Removed
- Development prototype scripts in `scripts/` directory
- Vestigial plotting code comments about "deterministic" output

---

## [1.0.0] - 2024-11-26

Initial release with `full-pipeline` and `apply-review` commands.

### Added
- `sherloc full-pipeline`: Complete processing from Loupe data to spatial overlays
- `sherloc apply-review`: Manual review workflow with overlay regeneration
- Automated spectral preprocessing (despike, baseline, background subtraction)
- Gaussian peak fitting with quality flags
- Mineral classification by wavenumber ranges
- Spatial overlay rendering on ACI context images
