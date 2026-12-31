# SHERLOC Pipeline Python API

**Module:** `sherloc_pipeline.api.spectral`

The Python API provides notebook-friendly functions for SHERLOC spectral analysis, enabling Jupyter workflows without CLI interaction.

---

## Quick Start

```python
from sherloc_pipeline.api.spectral import (
    process_scan_average,
    process_point,
    process_subset_average,
    load_point_spectrum,
    load_reference_spectrum,
    plot_spectrum,
    plot_overlay,
)

# Process averaged spectrum with fitting
df, fit = process_scan_average(
    sol="0921", target="Amherst_Point", scan="detail_1",
    background="fs", baseline=True, fit=True
)

# Generate a plot
fig = plot_spectrum(df, fit_result=fit, xlim=(700, 1200))
fig.savefig("spectrum.png", dpi=300)
```

---

## Processing Functions

### `process_scan_average()`

Process averaged spectrum from Loupe data (all points).

```python
def process_scan_average(
    sol: str,
    target: str,
    scan: str,
    *,
    avg_method: Literal["mean", "median", "trim-mean"] = "trim-mean",
    trim_pct: float = 2.0,
    background: Optional[Literal["as", "fs"]] = "fs",
    bgscale: Union[float, Literal["auto"]] = "auto",
    baseline: bool = True,
    fit: bool = False,
    fit_range: Optional[Tuple[float, float]] = None,
    single_peak_center: Optional[float] = None,
    n_peaks: Optional[int] = None,
    min_snr: Optional[float] = None,
    fwhm_min: Optional[float] = None,
    fwhm_max: Optional[float] = None,
    data_dir: Optional[Path] = None,
    results_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, Optional[FitResult]]
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `sol` | str | required | Sol number (e.g., "0921") |
| `target` | str | required | Target name (e.g., "Amherst_Point") |
| `scan` | str | required | Scan identifier (e.g., "detail_1") |
| `avg_method` | str | "trim-mean" | Averaging method: "mean", "median", "trim-mean" |
| `trim_pct` | float | 2.0 | Trim percentage for trim-mean (0-50) |
| `background` | str/None | "fs" | Background type: "as", "fs", or None |
| `bgscale` | float/"auto" | "auto" | Scale factor or "auto" for PPP-based |
| `baseline` | bool | True | Apply asPLS baseline correction |
| `fit` | bool | False | Apply Gaussian peak fitting |
| `fit_range` | tuple | None | Fit range in cm⁻¹ (min, max) |
| `single_peak_center` | float | None | Fit single peak at position |
| `n_peaks` | int | None | Maximum peaks to fit |
| `min_snr` | float | None | Override minimum SNR threshold (default: 3.0) |
| `fwhm_min` | float | None | Override minimum FWHM in cm⁻¹ (default: `fitting.filter_fwhm_min_cm1` in `config.yaml`) |
| `fwhm_max` | float | None | Override maximum FWHM in cm⁻¹ (default: 90) |
| `data_dir` | Path | None | Override data directory |
| `results_dir` | Path | None | Override results directory |

**Returns:** `Tuple[DataFrame, Optional[FitResult]]`

- DataFrame with columns: `raman_shift`, `intensity`
- FitResult if `fit=True`, else None

**Example:**

```python
# Basic processing with defaults (trim-mean, FS background, baseline)
df, _ = process_scan_average("0921", "Amherst_Point", "detail_1")

# Full processing with fitting
df, fit = process_scan_average(
    sol="0921", target="Amherst_Point", scan="detail_1",
    background="fs", baseline=True, fit=True
)
if fit:
    for peak in fit.peaks:
        print(f"Peak at {peak.m_cm1:.1f} cm⁻¹, FWHM={peak.fwhm:.1f}")

# Single-peak fit seeded at 1090 cm⁻¹, inside the hi-carb window (1075-1105 cm⁻¹ in config.yaml)
df, fit = process_scan_average(
    sol="0921", target="Amherst_Point", scan="detail_1",
    fit=True, fit_range=(1000, 1200), single_peak_center=1090
)
```

---

### `process_point()`

Process a single point from Loupe data.

```python
def process_point(
    sol: str,
    target: str,
    scan: str,
    point: int,
    *,
    background: Optional[Literal["as", "fs"]] = None,
    bgscale: Union[float, Literal["auto"]] = "auto",
    baseline: bool = False,
    fit: bool = False,
    fit_range: Optional[Tuple[float, float]] = None,
    single_peak_center: Optional[float] = None,
    n_peaks: Optional[int] = None,
    min_snr: Optional[float] = None,
    fwhm_min: Optional[float] = None,
    fwhm_max: Optional[float] = None,
    data_dir: Optional[Path] = None,
    results_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, Optional[FitResult]]
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `sol` | str | required | Sol number |
| `target` | str | required | Target name |
| `scan` | str | required | Scan identifier |
| `point` | int | required | Point index (0-based) |
| `background` | str/None | None | Background type: "as", "fs", or None |
| `bgscale` | float/"auto" | "auto" | Scale factor |
| `baseline` | bool | False | Apply baseline correction |
| `fit` | bool | False | Apply Gaussian fitting |
| `fit_range` | tuple | None | Fit range in cm⁻¹ |
| `single_peak_center` | float | None | Single peak center |
| `n_peaks` | int | None | Maximum peaks |
| `min_snr` | float | None | Override minimum SNR threshold (default: 3.0) |
| `fwhm_min` | float | None | Override minimum FWHM in cm⁻¹ (default: `fitting.filter_fwhm_min_cm1` in `config.yaml`) |
| `fwhm_max` | float | None | Override maximum FWHM in cm⁻¹ (default: 90) |
| `data_dir` | Path | None | Override data directory |
| `results_dir` | Path | None | Override results directory |

**Returns:** `Tuple[DataFrame, Optional[FitResult]]`

**Example:**

```python
# Process point 91 with background and baseline
df, fit = process_point(
    sol="0921", target="Amherst_Point", scan="detail_1",
    point=91, background="fs", baseline=True, fit=True
)
```

---

### `process_subset_average()`

Process averaged spectrum from a subset of points.

```python
def process_subset_average(
    sol: str,
    target: str,
    scan: str,
    points: List[int],
    *,
    avg_method: Literal["mean", "median", "trim-mean"] = "trim-mean",
    trim_pct: float = 2.0,
    background: Optional[Literal["as", "fs"]] = "fs",
    bgscale: Union[float, Literal["auto"]] = "auto",
    baseline: bool = True,
    fit: bool = False,
    fit_range: Optional[Tuple[float, float]] = None,
    single_peak_center: Optional[float] = None,
    n_peaks: Optional[int] = None,
    min_snr: Optional[float] = None,
    fwhm_min: Optional[float] = None,
    fwhm_max: Optional[float] = None,
    data_dir: Optional[Path] = None,
    results_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, Optional[FitResult]]
```

**Parameters:**

Same as `process_scan_average()` plus:

| Parameter | Type | Description |
|-----------|------|-------------|
| `points` | List[int] | List of point indices to average (0-based, min 2 points) |

**Example:**

```python
# Average specific points (like ad-hoc label averaging)
df, fit = process_subset_average(
    sol="0921", target="Amherst_Point", scan="detail_1",
    points=[21, 41, 49, 71, 86, 87, 88, 90, 91, 92, 98],
    background="fs", baseline=True, fit=True
)
```

---

## Loading Functions

### `load_point_spectrum()`

Load a single point spectrum from existing pipeline outputs.

```python
def load_point_spectrum(
    sol: str,
    target: str,
    scan: str,
    point: int,
    level: Literal[
        "normalized",
        "normalized_baselined",
        "normalized_despiked_baselined"
    ],
    *,
    results_dir: Optional[Path] = None,
) -> pd.DataFrame
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `sol` | str | required | Sol number |
| `target` | str | required | Target name |
| `scan` | str | required | Scan identifier |
| `point` | int | required | Point index (0-based) |
| `level` | str | required | Processing level |
| `results_dir` | Path | None | Override results directory |

**Processing levels:**
- `"normalized"`: Laser-normalized only
- `"normalized_baselined"`: Normalized + baseline corrected
- `"normalized_despiked_baselined"`: Normalized + despiked + baseline corrected

**Returns:** DataFrame with `raman_shift` and `intensity` columns

**Example:**

```python
# Load fully processed point
df = load_point_spectrum(
    sol="0921", target="Amherst_Point", scan="detail_1",
    point=91, level="normalized_despiked_baselined"
)
```

---

### `load_reference_spectrum()`

Load a reference mineral spectrum.

```python
def load_reference_spectrum(
    mineral: str,
    *,
    library_path: Optional[Path] = None,
) -> pd.DataFrame
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `mineral` | str | required | Mineral name (case-insensitive partial match) |
| `library_path` | Path | None | Reference library directory (default: `tests/fixtures/reference`) |

**Returns:** DataFrame with `raman_shift` and `intensity` columns

**Example:**

```python
# Load forsterite reference
ref_df = load_reference_spectrum("forsterite")

# Case-insensitive partial matching
ref_df = load_reference_spectrum("Forst")  # Also works
```

---

## Plotting Functions

### `plot_spectrum()`

Generate a single-spectrum plot.

```python
def plot_spectrum(
    df: pd.DataFrame,
    *,
    fit_result: Optional[FitResult] = None,
    xlim: Optional[Tuple[float, float]] = None,
    ylim: Optional[Tuple[float, float]] = None,
    title: Optional[str] = None,
    color: str = "#1f77b4",
    linewidth: float = 1.2,
    linestyle: str = "-",
    show_grid: bool = True,
    figsize: Tuple[float, float] = (12, 6),
) -> Figure
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `df` | DataFrame | required | Spectrum data with `raman_shift` and `intensity` |
| `color` | str | "#1f77b4" | Line color |
| `linewidth` | float | 1.2 | Line width |
| `linestyle` | str | "-" | Line style: "-", "--", "-.", ":" |
| `fit_result` | FitResult | None | Optional fitting results to overlay |
| `xlim` | tuple | None | X-axis limits (min, max) |
| `ylim` | tuple | None | Y-axis limits (min, max) |
| `title` | str | None | Plot title |
| `show_grid` | bool | True | Show grid lines |
| `figsize` | tuple | (12, 6) | Figure size in inches |

**Returns:** matplotlib Figure

**Example:**

```python
df, fit = process_scan_average(
    sol="0921", target="Amherst_Point", scan="detail_1",
    fit=True
)

fig = plot_spectrum(
    df,
    fit_result=fit,
    xlim=(700, 1200),
    title="Amherst Point - R1 Region"
)
fig.savefig("spectrum.png", dpi=300)
```

---

### `plot_overlay()`

Generate a multi-spectrum overlay plot.

```python
def plot_overlay(
    spectra: List[Dict[str, Any]],
    *,
    xlim: Optional[Tuple[float, float]] = None,
    ylim: Optional[Tuple[float, float]] = None,
    scale_to_peak: Optional[Tuple[float, float]] = None,
    title: Optional[str] = None,
    show_grid: bool = True,
    figsize: Tuple[float, float] = (12, 6),
    legend_loc: str = "upper right",
) -> Figure
```

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `spectra` | List[dict] | required | List of spectrum dictionaries |
| `xlim` | tuple | None | X-axis limits |
| `ylim` | tuple | None | Y-axis limits |
| `scale_to_peak` | tuple | None | Range (min, max) for peak normalization |
| `title` | str | None | Plot title |
| `show_grid` | bool | True | Show grid lines |
| `figsize` | tuple | (12, 6) | Figure size |
| `legend_loc` | str | "upper right" | Legend location |

**Spectrum dictionary format:**

```python
{
    "df": DataFrame,           # Required: spectrum data
    "label": str,              # Optional: legend label
    "color": str,              # Optional: line color
    "linewidth": float,        # Optional: line width (default: 1.2)
    "linestyle": str,          # Optional: line style (default: "-")
}
```

**Returns:** matplotlib Figure

**Example:**

```python
# Load Mars spectrum and reference
mars_df, _ = process_scan_average(
    sol="0921", target="Amherst_Point", scan="detail_1"
)
ref_df = load_reference_spectrum("forsterite")

# Create overlay with peak normalization
fig = plot_overlay(
    spectra=[
        {"df": mars_df, "label": "Mars (Amherst Point)", "color": "blue"},
        {"df": ref_df, "label": "Forsterite reference", 
         "color": "green", "linestyle": "--"},
    ],
    xlim=(700, 1200),
    scale_to_peak=(820, 870),  # Normalize to olivine band
    title="Mars vs Forsterite Comparison"
)
fig.savefig("comparison.png", dpi=300)
```

---

## Error Handling

All functions may raise:

- `ValueError`: Invalid parameters (e.g., point out of range, invalid method)
- `SpectralPlotError`: Processing failures (file not found, parsing errors)
- `FileNotFoundError`: Missing data or reference files

**Example:**

```python
from sherloc_pipeline.services.spectral import SpectralPlotError

try:
    df, fit = process_scan_average(
        sol="9999", target="Nonexistent", scan="detail_1"
    )
except SpectralPlotError as e:
    print(f"Processing failed: {e}")
except ValueError as e:
    print(f"Invalid parameters: {e}")
```

---

## FitResult Structure

When `fit=True`, returns a `FitResult` object:

```python
@dataclass
class FitResult:
    peaks: List[PeakFit]      # Fitted peaks
    r2: float                 # R² goodness of fit
    rss: float                # Residual sum of squares
    dof: int                  # Degrees of freedom
    warnings: List[str]       # Any fitting warnings

@dataclass
class PeakFit:
    m_cm1: float              # Peak center / mean (cm⁻¹)
    a: float                  # Amplitude (peak height)
    fwhm: float               # Full width at half maximum (cm⁻¹)
    sigma: float              # Standard deviation corresponding to FWHM
    area: float               # Area under the Gaussian
    snr: float                # Signal-to-noise ratio estimate
    pass_snr: bool            # Met the SNR threshold
    pass_fwhm: bool           # Met the FWHM bounds
    pass_r2: bool             # Met the R² threshold
    sharpness_ratio: float    # data_at_center / amplitude (>>1 → cosmic ray)
    pass_sharpness: bool      # False if sharpness_ratio exceeds threshold
```

**Example:**

```python
df, fit = process_scan_average(
    sol="0921", target="Amherst_Point", scan="detail_1",
    fit=True
)

if fit:
    print(f"R² = {fit.r2:.4f}")
    print(f"Found {len(fit.peaks)} peaks:")
    for peak in fit.peaks:
        accepted = peak.pass_snr and peak.pass_fwhm and peak.pass_r2 and peak.pass_sharpness
        status = "✓" if accepted else "✗"
        print(f"  {peak.m_cm1:.1f} cm⁻¹, FWHM={peak.fwhm:.1f}, A={peak.a:.1f} {status}")
```

---

## Web HTTP API — Scan Browser query parameters

`GET /api/scans` supports the Scan Browser's range filtering, sortable
columns, and pagination. All parameters are optional:

| Parameter | Meaning |
|---|---|
| `sol` | Exact sol match (retained for backward compatibility) |
| `sol_from`, `sol_to` | Inclusive lower and upper sol bounds |
| `target` | Case-insensitive substring match; spaces and underscores are equivalent |
| `scan_class`, `scan_type`, `processing_status` | Existing categorical filters |
| `has_fitted_peaks` | `true`: scans with at least one fitted peak; `false`: scans with none |
| `sort_by` | `sol` or `target` |
| `sort_order` | `asc` or `desc` (defaults to `asc`) |
| `offset`, `limit` | Pagination offset and page size |

Each scan in the list, and the scan in `GET /api/scans/{id}`, carries
`has_fitted_peaks`, derived when the request is served: `true` when at
least one `fitted_peaks` row belongs to the scan through its spectra and
points. `processing_status` is the stored column, reported unchanged:
`completed` or `failed` for scans a full-pipeline run (including `refit`
and `process-new`) has recorded since 5.7.7, else `null`.

A reversed sol range, unknown sort field, or unknown sort direction returns
HTTP 400. Sorting includes stable sol/name tie-breakers so rows do not move
between paginated requests.

---

## Web HTTP API — Spectra despike method selector

The web API (`sherloc_pipeline.web`) exposes a despike **method selector** on
the three spectra read endpoints. Two strategies are available:

- **`ml`** — a **stored-mask** cosmic-ray despike. The serving host never
  runs model inference: it looks up the cosmic-ray masks the pipeline already
  persisted (`cosmic_ray_masks` table) and applies the same interpolation
  replacement the pipeline uses. See [`METHODS.md`](METHODS.md) §2.2.1 for the
  detector and its coverage limits.
- **`modz`** — the legacy rolling-median **modified-z-score** despike
  (`core/preprocessing.py::despike_r1_spectrum`, the same algorithm behind
  `POST /api/process/despike`), computed live on the host. **R1 only.**

### Parameter

| Endpoint | How to pass the selector |
|---|---|
| `GET /api/spectra/{scan_id}/average` | `?despike_method=none\|ml\|modz` (and legacy `?despike=true`) |
| `GET /api/spectra/{scan_id}/point/{idx}` | `?despike_method=none\|ml\|modz` (and legacy `?despike=true`) |
| `POST /api/spectra/{scan_id}/subset` | `despike_method: "none"\|"ml"\|"modz"` JSON body field (and legacy `despike: true`) |

- **Allowed values:** `none`, `ml`, `modz` (case-sensitive). Any other value
  returns **422**.
- **Precedence (backward-compatible):** an explicit `despike_method` wins.
  When `despike_method` is absent, the legacy `despike` bool maps
  `false → none`, `true → ml` — the exact v4.2.x stored-mask behavior. The
  `despike` bool keeps working forever (see [`INVARIANTS.md`](INVARIANTS.md)).

### `ml` semantics (unchanged from v4.2.x)

Masks attach to the **DARK_SUBTRACTED** spectrum row, so `ml` is a no-op for
representations that carry no stored mask (e.g. PDS `laser_normalized`
spectra) — the response simply reports `despike_applied: false`. Despiking is
applied per point **before** any averaging. The response `despike_method`
returns the **precise stored provenance string** (e.g. `ml_v1.3_tau_matched`),
not the coarse request enum.

### `modz` semantics (new)

`modz` runs the rolling-median modified-z-score despike **on the served
array**:

- The **average** / **subset** endpoints despike the *averaged* spectrum
  (not each constituent). The **point** endpoint despikes the single point's
  served spectrum.
- This is **display-level** behavior that intentionally matches the legacy
  Workbench client-side modz step. It **differs** from the CLI pipeline's
  per-spectrum, pre-fit modz, which despikes each raw point spectrum before
  averaging and fitting.
- **R1 only.** For any non-R1 region (`R2`, `R3`, or the `R123` composite)
  the array is served **non-despiked** with `despike_applied: false` and
  `despike_missing_regions` naming the un-covered region(s) (`R123` lists
  `["R1","R2","R3"]`). Windowed modz inside a stitched composite is not
  attempted.
- On the R1 path: `despike_applied: true`, `despike_method: "modz"`,
  `n_masked_channels` = number of spike channels replaced,
  `despike_missing_regions: []`, and `despike_params_used` populated with the
  config-default modz parameters used. Because `modz` is a live compute, it
  works on scans that have **no** stored masks.

### Additive response fields

All fields are optional with defaults, so existing clients are unaffected and
`schema_version` stays `1.0.0`:

| Field | Type | Meaning |
|---|---|---|
| `despike_applied` | bool | `true` iff a despike was applied to this view |
| `despike_method` | str \| null | precise provenance label of the applied despike: the stored mask's label for `ml` (e.g. `ml_v1.3_tau_matched`), or the literal `"modz"` |
| `n_masked_channels` | int | channels replaced in the returned array |
| `masked_channels` | int[] | *(point endpoint, `ml` only)* the applied **absolute CCD channel** indices, `0..2147` (empty for `modz`, which reports a count) |
| `masked_positions` | int[] | *(all three endpoints, `ml` only)* positions **into the served arrays** where the stored-mask despike replaced channels — empty for `none`/`modz` |
| `despike_missing_regions` | str[] | regions that could not be despiked — `ml` composite contributors lacking a stored mask, or the non-R1 region(s) for `modz` |
| `n_uncovered_contributor_channels` | int | *(`ml` composite views)* channels carrying ≥1 uncovered contributor; `0` for single-region and `modz` views |
| `despike_params_used` | object \| null | *(`modz` R1 path only)* the modz parameters used (config defaults); `null` on the `ml`/`none` paths |

#### `masked_channels` vs `masked_positions` — two coordinate systems

These two `ml`-only fields describe the **same** replaced channels in
**different** coordinate systems, and are not interchangeable:

- **`masked_channels`** (point endpoint only) — **absolute** CCD channel
  indices in `0..2147`. The original v4.2.x field, retained unchanged for
  back-compat.
- **`masked_positions`** (average, point, subset — added in issue #8) —
  **0-based positions into the served `wavenumber`/`intensity` arrays** (length
  == `n_channels`). A marker at `masked_positions[k]` lands on
  `wavenumber[masked_positions[k]]`. This is what the Workbench uses to render
  the red-triangle spike markers in ML mode.

  For a **single region** the served array is the region's wavelength
  selection, so an absolute channel maps to its row within that selection
  (e.g. R1 begins at absolute channel 52, so absolute channel 205 is served
  position 153). For the **`R123`** composite the served array is the full
  2148-channel stitch (a position-preserving copy/sum at each channel index),
  so served position equals the absolute channel and
  `masked_positions == masked_channels`. The average/subset endpoints report
  the **union** of replaced positions over the contributing points.

### `ml` `R123` semantics

- **No stored mask → communicated state.** A spectrum without a stored
  mask renders non-despiked with `despike_applied: false` (no error, no
  inference attempt).
- **R123 is constituent-first.** Each region's stored mask is applied to
  its DARK_SUBTRACTED constituent **before** the overlap summation — a mask
  is never applied to an already-summed value.
- **All-or-none composite availability.** If any contributing region of an
  R123 view lacks a stored mask, the whole composite renders non-despiked
  with `despike_applied: false` and `despike_missing_regions` naming the
  missing regions. A partially despiked composite is never labeled
  applied.
- **Coverage disclosure.** Composite views report
  `n_uncovered_contributor_channels` — the count of summed-output channels
  carrying at least one contributor outside its certified detection window
  (these retain legacy never-screened behavior). With the certified
  windows this is **207 of 2148** for the R123 summation view; single-region
  views report `0`. The value is derived from the frozen manifest windows
  plus the construction segment map, not hardcoded.

### Scan-detail ML availability — `ml_mask_count`

`GET /api/scans/{scan_id}` carries an additive field `ml_mask_count`
(`int`). This counts despike rows in `cosmic_ray_masks` for the scan.
The two O-H methods are excluded from this count and from all default
despike reads. The frontend gates the despike selector's **ML** option on `ml_mask_count > 0`.
It is `0` for a mask-less scan, and `0` (never a 500) against a pre-migration
database with no `cosmic_ray_masks` table — mirroring the tolerance of the
stored-mask read path.

`POST /api/process/despike` (the interactive modz endpoint) is unchanged and
does not gain a method selector.

---

## Web HTTP API — Anomalous pixel overlay

`GET /api/spectra/anomalous-pixels?region=R1|R2|R3|R123`

Returns the anomalous pixels (Jakubek et al. 2025, Supplemental Tables S3 and S4)
within the requested view, sorted by served position. In stowed-arm scans, these
pixels fell beyond ±3σ more often than expected from noise. The overlay is
off by default and marks channels without changing spectral values.

The endpoint requires no scan ID or database access. The default region is
`R1`. An invalid region returns HTTP 400.

### Response

Example showing the first R1 item:

```json
{
  "schema_version": "2.0.0",
  "region": "R1",
  "n_channels": 523,
  "anomalous_pixels": [
    { "position": 54, "channel": 106, "table": "S3" }
  ]
}
```

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | str | `2.0.0` for this response |
| `region` | str | Requested region view |
| `n_channels` | int | Length of the served array for the region |
| `anomalous_pixels[].position` | int | 0-based position in the served array. For the full R123 view, `position == channel`. |
| `anomalous_pixels[].channel` | int | Absolute 0-based CCD channel index, 0..2147 |
| `anomalous_pixels[].table` | str | Supplemental table listing the pixel. S3 covers R1 Raman and S4 covers R2 and R3 fluorescence. |

When the overlay is enabled and the view contains anomalous pixels, the CSV export
includes an `anomalous_pixel` column (1 for a marked row, 0 otherwise) and a
`# anomalous_pixel_source:` citation line. JSON provenance lists the marked items
under `annotations.anomalous_pixels`.

Jakubek, R.S. et al. (2025), Spectral Background Calibration of Scanning Habitable
Environments with Raman and Luminescence for Organics and Chemicals (SHERLOC)
Spectrometer Onboard the Perseverance Rover Enables Identification of a Ubiquitous
Martian Spectral Component, *Appl. Spectrosc.* 79(6), 904–918,
[doi:10.1177/00037028241280081](https://doi.org/10.1177/00037028241280081).

---

## Web HTTP API — Hydration screening

### Point spectrum

`GET /api/spectra/{scan_id}/point/{idx}` includes two optional lists for
dark-subtracted R1 and for the R1 part of R123, independent of the
despike selector. Each number is a **zero-based position in the returned
arrays**. Use `channel_indices[position]` for the absolute detector channel
or `wavenumber[position]` for its shift.

| Field | Meaning |
|---|---|
| `hydration_masked_positions` | Channels to exclude from the O-H fit |
| `hydration_not_measured_positions` | Stored intervals where too few fitted channels remained |

A null or absent field means no such row is available. An empty list
means the row exists with no channels flagged. The second list can be
absent on a rising baseline or after a failed fit. It describes the stored fit and does not
select channels for a new fit. Average and subset responses carry neither
list. ML replacement positions remain in `masked_positions`.

### Workbench hydration fit and batch rules

With `params.fitting.domain = "hydration"`, pass the point's
`hydration_masked_positions` unchanged in the body of
`POST /api/process/fit`, including an empty list. Supply distinct,
increasing integer positions in bounds (otherwise HTTP 422) and inside
the configured screening window (otherwise HTTP 400 with screening
enabled). Other domains ignore the mask. Omit the field for averages
and spectra without screening. A missing or null field, or disabled
screening, preserves the unscreened calculation.

The fit excludes masked samples from the optimization and the R² score.
The fitted line and model still span gaps on the displayed axis. A
residual at an excluded position is for display only. Each returned
peak stays in the list even if the batch would refuse it. A live fit
can differ from the stored fit because the user chooses the input and
settings. The Workbench shows the batch decision separately from the
quality of the displayed fit.

The hydration fit models Gaussians plus a straight line over the fit range. `baseline` carries that
line, and `corrected` is the posted row minus it. `residual` and `r_squared` describe the line plus
the bands returned in `peaks`. The model omits components merged into a neighbor
or below the amplitude or display SNR floor (`fitting.min_display_snr`). With no
band returned, `r_squared` is null. Each band's `fit_quality` is the same `r_squared`, and its
`quality` is judged on it. The fit's own R² over all its components, which the batch's gates use, is
`hydration_batch_check.r2.value`.

The batch evaluates the following rules in order.

1. **Rising-baseline rule** (`rising_baseline`: `status` flagged / not_flagged / not_computed / off,
   `rise_rel`, `rise_noise`, `b_lowA`, and the two limits). It reads the row before any baseline
   subtraction. Send that row as `unbaselined_intensity` (same length as `wavenumber`) when the
   posted `intensity` has a baseline subtracted; without it the posted row is used. A flagged point
   is not assessed by the batch.
2. **Pre-fit gate** (`prefit_snr`). The batch does not fit a point with fewer than 10 channels in
   the hydration fit range (no value; `note` says so), nor one whose signal-to-noise ratio is
   below `fitting.hydration_prefit_min_snr`.
3. **Fit R²**: `r2`, at least `fitting.hydration_r2_min`; then `r2_storage_floor`, which R² must
   exceed (`fitting.posthoc_filters.r2_min`). Each gate carries `comparison` (`>=` or `>`).
4. **Per band** (`bands`, in the order of `peaks`): `kept`, and `reasons` for a band the batch would
   not store: center outside `fitting.hydration_center_range`, the sharpness test, SNR below
   `fitting.store_min_snr`, FWHM below `fitting.reviewable_fwhm_min_cm1`.

For a screened fit, each entry in `hydration_batch_check.bands` also
reports `fitted_channels` and `height_over_error`. Both are gate objects
with `name`, `value`, `threshold`, `comparison`, `passes` and `note`.
The defaults require at least three samples inside the half width and
a height of at least four standard errors. The gates are null on an
unscreened fit. `hydration_batch_check.screening_note` states whether
the fit used a mask.

`outcome` is `not_assessed`, `not_fitted`, `not_measured`, `no_band` or
`stored`. A rising baseline or a failed optimization gives `not_assessed`. A channel shortage gives `not_measured` and the affected
wavenumbers in `summary`, also when R² is below the storage floor. The pre-fit gate evaluates the configured batch
window. A narrower screened fit also needs ten remaining channels in
the selected window. When another band survives, the outcome is
`stored` and the summary still gives the unmeasured center.
`setting_differences` lists the fit settings (range, FWHM bounds, max peaks) that differ from the
batch's. The outcome is for the posted row and settings: the batch fits the photodiode-normalized,
ML-despiked row with no other background or baseline step.

### Live map

`POST /api/map/fit` streams each point on `/ws/map/{job_id}`. The retained
points at `GET /api/map/jobs/{job_id}/results` carry the same
`results.hydration` object. A live map fit does not write batch results.
It uses the stored ML mask for replacement when available, then fits
before baseline subtraction. Without an ML mask it uses the normalized
signal directly. Only the separate O-H mask enables the two band tests.

| `status` | Interpretation |
|---|---|
| `measured` | At least one stored-strength band reaches SNR 3 |
| `below_threshold` | A nonempty `peaks` list gives weaker retained bands. An empty list means no band passed. |
| `not_assessed` | The point could not be assessed: its baseline rises, or the fit failed (`reason`) |
| `not_measured` | Too few channels remained for the fit window or a candidate, with no other retained band |

The optional boolean `screened` indicates whether the O-H mask was used.
False means no O-H cosmic-ray screening. The optional `reason` describes
gaps and also reports any unmeasured band beside a retained band.
The live map draws an amber cross for points not assessed or not
measured. Select a point to see the reason and the list of bands,
including those below the display threshold.

## Web HTTP API — Stored bands at one point

`GET /api/scans/{scan_id}/points/{idx}/stored-bands[?domain=minerals|organics|hydration]` returns
the stored `fitted_peaks` rows of the Raman domains at one point: center, amplitude, FWHM, area,
SNR, fit R², assignment, `kept_by`, `aicc_gain`, `step_p`, `fwhm_at_cap`, `cr_mask_review`, and
`shown` (false for a row below the display threshold `fitting.min_snr`). Without `domain`, all three
domains are returned. This endpoint still reports `assessment_recorded` as false.
An empty list alone cannot distinguish a point the batch did not assess from
one where it found no band. Consult the point spectrum's O-H coverage fields
and the rising-baseline flag in `R1_hydration_summary.csv`.
On a database held at a revision before those columns were added (the public tier may run at
`b7e4f3a9c1d2`), the route selects only the columns the table has; `unavailable_fields` lists the
missing ones, which are null in every band. At the current head it is empty.

## Web HTTP API — Compare spectra

Compare is read-only and disabled by default. An authorized configuration reports
`capabilities.comparison` only when enabled. Scan access and selection use the same
permissions as the single-scan views. A comparison has no server identifier or saved
job. Its document is the `metadata.json` in the download.

| Request | Result |
|---|---|
| `GET /api/compare/scans/{scan_id}` | Authorized scan and ordered point metadata without coordinates or image probes. Use the actual point indices, which may start at zero and have gaps. |
| `POST /api/compare/row` | Re-resolved native samples, the applied steps, warnings, provenance, defaults and source and result digests for one selector and recipe. |
| `POST /api/compare/export` | A proof or a complete ZIP of the reviewed comparison. Both modes recheck access and inputs. |

A row has a client-assigned `row_id`, integer `revision`, `source` and `recipe`.
Use a point with its index, a complete scan, a subset with explicit point indices,
or a group of whole scans. An all-points group has a single averaging method.
A mean of scan averages uses one reduction per scan followed by one mean.
For unequal exposures, per-shot means use shot weights. Median and trimmed
mean use individual per-shot values with equal weights. The largest count is
the reference exposure. Combinations with no recorded counts use stored
intensities and require manual background scaling.

Send the returned `source_digest` as `expected_source_digest` for replay.
A fit uses the committed row's `result_digest` as `expected_input_digest`.
Use `expected_native_digest` to check the underlying acquisition across
preparation changes. The selection and operations are explicit in the request.
The server accepts no spectrum arrays, file locations or account fields.

### Hydration fits in Compare

For a point with `recipe.fitting.domain = "hydration"`, the server reads
the stored O-H mask of the selected dark-subtracted R1 spectrum in the
same database snapshot as the samples. The browser supplies no mask.
The Workbench fit uses the corresponding positions on the prepared row.
The row's `y` values stay intact. A served position outside the screening
window returns HTTP 422 when screening is enabled.

An empty mask enables both band tests. Without a mask, or with screening
disabled, the original unscreened fit applies. Upstream-normalized spectra,
averages, subsets (even of one point) and groups do not use a point mask.
See `fit.hydration_batch_check.screening_note` for the screening status and
`bands` for the decisions in peak order. A screened point can return fitted
peaks even if the batch would reject them or decline to assess the point.
Check `outcome` and `summary` for missing coverage even when `peaks` is empty.
If the batch check itself fails, a screened fit returns HTTP 422 with
“O-H batch decision unavailable for this screened fit.”

Only a screened fit adds `fit.provenance.hydration_mask`.

| Field | Meaning |
|---|---|
| `method`, `settings_sha256` | Stored method and digest of the settings that produced the mask |
| `channel_indices` | Absolute detector indices from the stored mask. Intersect these with the row's `channel_indices` and the requested fit interval to find excluded samples |
| `row_sha256` | Digest of the complete mask record, including its UUIDs in canonical form, serialized as compact sorted-key JSON without null fields |
| `source_spectrum` | Point index, region, spectrum type, processing level and SHA-256 of the native little-endian float32 intensities |

This record exposes no database keys. It affects `result_digest` only.
A mask replacement after review causes proof and download to return
HTTP 409, “Result changed. Refresh the selection.” This also applies if
the new mask cannot be read or used. The refreshed row then gives the
reason with HTTP 422. Reopening a comparison
rereads the spectra without restoring its fits.

### Proof and download

Include `revision`, ordered `rows` containing each `request` and `result_digest`,
the `display` settings and an `outputs` list. The default output list is

```json
[{"format":"png","dpi":600},{"format":"svg"},{"format":"pdf"}]
```

EPS and TIFF are also available. Choose each format at most once. PNG and TIFF
require integer dpi from 72 to 1200. Vector formats omit density. Raster dimensions
are rounded once to the nearest pixel. TIFF uses LZW compression. SVG preserves
editable text. PDF and EPS embed TrueType fonts. The physical page is RGB on white.
The proof reports actual typefaces, including fallbacks, and the measured layout.

Submit `mode: "proof"` and inspect the PNG preview, output sizes, warnings and
account. The provider-qualified subject in the proof will be in the metadata.
Only the figures and spectra belong in a publication. Review the metadata for
identifying fields before sharing the full archive. Grayscale preview has no
effect on the file colors. To download, resend the same selectors and settings
with `mode: "download"` and the proof's `proof_digest` as `expected_proof_digest`.
A changed actor, result, format or display requires another proof. The ZIP contains
only `spectra.csv`, `metadata.json` and the selected `figure.*` files.

The comparison API accepts up to 256 KiB per request, 32 plotted spectra, 64 scans
per group, 16,384 samples per node and five million samples across the graph.
Shared inputs count once. Each raster is limited to 64 megapixels. Uncompressed
files are limited to 256 MiB in total. One figure job per web worker runs with a
60-second deadline over reading, processing, drawing and packing, checked between
those steps. Disconnecting cancels the active render. Responses carry
`private, no-store`. A changed input returns 409, a size limit 413, incompatible
settings 422, a busy renderer 429 with `Retry-After` and an unavailable renderer 503.
A failed format never produces a smaller, partial archive.

### Comparison document and offline reconstruction

The [version 1 schema](schema/comparison-v1.json) defines the JSON document.
Both files identify `sherloc-comparison/1`. Times are UTC. The document contains
the verified account, software versions, contributing sources, ordered steps,
parameters, fits, requested and resolved drawing options, citations when applicable
and file sizes in physical or pixel units. Internal keys join nodes within the
download. A scan name, sol and point selection identify an observation outside it.

Use a CSV reader that preserves field order and round-trips binary64 numbers.
The file is UTF-8 with CRLF line endings. Empty numerical fields mean unavailable.
Each node precedes its dependents. The primary key is `(node_id, index)`. Native
coordinates can repeat. `channel` is the detector index where available.
`axis.break_before` lists the starting indices of new line segments.

| Columns | Meaning |
|---|---|
| `input_y`, `despiked_y`, `background_scaled`, `after_background`, `baseline` | Input signal and the intermediate columns actually produced by the recipe. |
| `y`, `fit_line`, `fit_y`, `residual` | Unscaled result, optional hydration line, supported model on the signal basis and residual. Values outside the fitted support are blank in the fit columns. |
| `trace_order`, `scale`, `offset`, `plot_y`, `plot_fit_y` | One-based visible order and the final display transform for each plotted node. Multiply by the recorded factor before adding the offset. In Overlay the applied offset is zero. |

For an applied O-H fit the line, model and residual span the entire
requested interval, including excluded channels. Those values describe
the displayed curve. Excluded samples have no weight in the fit or R².
The document format remains `sherloc-comparison/1`.

To reconstruct locally, place the
[standalone drawing script](../src/sherloc_pipeline/visualization/comparison.py)
beside `spectra.csv` and `metadata.json`. With Python 3.12, NumPy, Matplotlib,
Pillow and the recorded fonts available, run

```sh
python -I comparison.py
```

The script verifies the graph, document version, checksums, native coordinates,
fit support, display arithmetic and rendered vertices. An SVG is also checked
in printer points. On success it writes the selected figures to `rebuilt/` and
prints `PASS`. On an inconsistency it prints `FAIL` and exits with nonzero status.
This draws the recorded results offline. Repeating the analysis requires the
authorized original sources. Checksums detect changes to the recorded data.
They do not establish the origin of a file supplied by someone else.

### Open a comparison file

Open the original ZIP or `metadata.json` on the Compare page. The browser reads
the comparison document locally. It checks the version, source identities,
point selections, recipes and display controls. Browsers without raw DEFLATE
support can open the extracted JSON. The ZIP reader reads the directory and
the metadata entry only.

Each row resolves against the current access tier. Scans use the exact scan name
and sol. Points and subsets require those original point indices to be present.
If multiple permitted scans share a name and sol, select one explicitly. File
identifiers from another store have no authority here. The browser sends current
selectors and validated settings to the comparison API. The file's account,
coordinates, spectrum arrays and fitted curves stay local.

Review each source as **Unchanged**, **Changed** or **No longer available**.
The pipeline version and a changed unscaled result are reported separately.
A changed input or result requires confirmation. An unavailable row blocks the
replacement. Opening checks the sources again and replaces the current comparison
only after the entire selection resolves. A fit is never restored or run
automatically. A new download uses the current session identity.

The `native_digests` table compares acquisitions across stores. The additional
`signal_digests` table in `configuration` records the SHA-256 of each plotted
node's unscaled `y` as little-endian binary64 values. An input with changed
background subtraction can have the same native digest and a different signal
digest. A fit alone cannot change either vector.

### Laboratory metadata for Compare

Comparison discovery uses the authenticated reference endpoints with the pinned
`release_id` and `comparison=1`. It requires the internal team tier, Compare,
a ready approved release, the matching serving policy and any configured
allowlist. A release producer must also supply trace-specific numerical and
citation export permissions. The existing view permission alone is insufficient.
The comparison code supplies no production permissions or library importer.

For `GET /api/references` include `modality=raman` or `modality=fluorescence`.
Optional `q` matches a literal, case-insensitive sample name substring or an exact
record, file, file and trace index, full source key or trace revision ID.
`instrument` and `form` match whole values without regard to case.
`role` accepts `measurement` or `source_mean`. Text filters are limited to
160 printable characters. The default limit is 25 and the maximum is 100.
Use `next_cursor` with the original query until it is null, including after an
empty page. The cursor is specific to the release, policy, page size and filters.
An empty page with a cursor means that its candidates may not be exported.
The page in the browser reads at most 20 of them in a row before it hands over
to **Next**.

The comparison response projects the selected record, file and trace identities,
sample, acquisition and processing evidence, native axis and intensity digests,
units, citation, rights and available levels. Each result has an explicit
physical axis. Unknown intensity or excitation units remain unset.
`GET /api/references/{trace_revision_id}` with the same release and comparison
flag reads the two native vectors through the verified loader. It preserves
repeated coordinates. Permissions are checked before using a cached vector.

### References in a comparison

Select a laboratory curve with a `reference` source, the pinned `release_id`
and `trace_revision_id`. Use the digest returned by discovery as
`expected_source_digest`. The request's `region` selects the common axis family.
Raman shift uses `R1` and wavelength uses `R123`. It assigns no detector region to
the reference. A laboratory row always has `despike_method` set to `none`.

Use the levels in `available_levels`. The initial level is `supplied`.
A documented starting signal with an explicit normalization basis can expose
`norm`. A reference can use the interactive `base` step only with evidence of
an uncorrected baseline, continuous strictly increasing Raman shifts and the
same validated asPLS parameters. The original array is retained. Neither a
processed mean nor a maximum of one establishes a normalized starting signal.
A reference cannot use a rover background, laser or mask correction, contribute
to a scan average or request an instrument fit. The bulk sample controls skip it.

The comparison stores the approved projection at `node.source.reference`.
The reference catalog's typed-array digests and the CSV binary64 digests have
different definitions. The CSV has empty detector indices and no inferred
secondary axis for a reference. The JSON preserves the source unit, missing
excitation evidence, measurement role, publication and license. Shared citations
appear once in `notes.publications`. Reopening checks the same release and trace
again. If export permission is withdrawn after proof, the complete download is
refused.

## See Also

- [README.md](../README.md) - CLI usage and examples
- [METHODS.md](METHODS.md) - Cosmic-ray detection (ML, v1.1) and coverage limits
- [notebooks/spectral_analysis_example.ipynb](../notebooks/spectral_analysis_example.ipynb) - Complete notebook examples
- [CHANGELOG.md](../CHANGELOG.md) - Version history
