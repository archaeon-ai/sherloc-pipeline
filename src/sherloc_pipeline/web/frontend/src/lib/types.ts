// ============================================================
// TypeScript interfaces matching WEB_API_SPEC.md v1.0.0
// ============================================================

// --- Error ---

export interface ApiErrorResponse {
  schema_version: string;
  error: string;
  detail?: string;
}

// --- Scans ---

export interface ScanListItem {
  id: string;
  sol_number: number;
  target: string | null;
  scan_name: string;
  scan_id: string;
  n_points: number;
  scan_class: 'primary' | 'sub_scan' | 'composite';
  scan_type: 'detail' | 'line' | 'HDR' | 'survey' | 'calibration' | null;
  target_type: 'mars_target' | 'cal_target' | 'engineering';
  processing_status: 'completed' | 'failed' | null;
  processed_at: string | null;
  processing_pipeline_version: string | null;
  /** Derived by the API: the scan has at least one fitted peak. */
  has_fitted_peaks: boolean;
}

export interface ScanListResponse {
  schema_version: string;
  scans: ScanListItem[];
  total: number;
  offset: number;
  limit: number;
  // Populated only on the unfiltered empty-DB response per spec §12.2;
  // SPA renders the onboarding panel when this is non-null.
  message?: string | null;
}

export interface ScanDetail {
  id: string;
  sol_number: number;
  target: string | null;
  scan_name: string;
  scan_id: string;
  n_points: number;
  n_channels: number;
  shots_per_point: number;
  laser_wavelength_nm: number;
  scan_class: 'primary' | 'sub_scan' | 'composite';
  scan_type: 'detail' | 'line' | 'HDR' | 'survey' | 'calibration' | null;
  target_type: 'mars_target' | 'cal_target' | 'engineering';
  data_source: string;
  site_drive: string | null;
  sequence_id: string | null;
  parent_scan_id: string | null;
  source_scan_ids: string[] | null;
  processing_status: 'completed' | 'failed' | null;
  processed_at: string | null;
  processing_pipeline_version: string | null;
  /** Derived by the API: the scan has at least one fitted peak. */
  has_fitted_peaks: boolean;
  processing_config_hash: string | null;
  processing_error: string | null;
  sclk_start: number | null;
  sclk_stop: number | null;
  created_at: string;
  updated_at: string;
  // True iff R2 has a sol_NNNN_colorized/ sibling for this scan's ACI.
  // Drives Workbench AciViewer's "Colorized" button enabled state.
  // Optional + defaults to false on the SPA side so the older backends
  // (no `colorized_aci_available` field in the JSON) keep their pre-fix
  // behavior of treating the variant as absent — i.e. button disabled
  // rather than a TypeScript runtime crash.
  colorized_aci_available?: boolean;
  // Count of stored ML cosmic-ray despike masks for this scan (issue #6).
  // Drives the Workbench despike method selector's "ML" availability: the
  // option is disabled when this is 0/undefined ("No ML masks stored").
  // Optional + treated as 0 on the SPA side so a legacy backend that omits
  // the field (no `ml_mask_count` in the JSON) keeps ML disabled rather
  // than throwing.
  ml_mask_count?: number;
}

export interface ScanDetailResponse {
  schema_version: string;
  scan: ScanDetail;
}

// --- Points ---

export interface ScanPoint {
  id: string;
  point_index: number;
  x_pixel: number | null;
  y_pixel: number | null;
  x_aci_pixel: number | null;
  y_aci_pixel: number | null;
  // ACI pixel coords against the colorized variant (issue #8). Present only
  // when a colorized ACI exists; the colorized image is a pure crop of
  // grayscale so these differ by the crop origin. The Workbench overlay uses
  // them when Colorized is toggled so points stay registered. Optional so
  // older API responses (no colorized fields) deserialize unchanged.
  x_aci_pixel_colorized?: number | null;
  y_aci_pixel_colorized?: number | null;
  azimuth_dn: number | null;
  elevation_dn: number | null;
  azimuth_error: number | null;
  elevation_error: number | null;
  photodiode_mean: number | null;
  photodiode_std: number | null;
  coordinate_frame: string | null;
}

export interface ScanPointsResponse {
  schema_version: string;
  scan_id: string;
  points: ScanPoint[];
  n_points: number;
}

// --- Spectra ---

export interface SpectrumProvenance {
  calibration_version: string | null;
  axis_source?: string | null;
  axis_sha256?: string | null;
  excitation_nm?: number | null;
  excitation_basis?: string | null;
  wavenumber_unit: string;
  intensity_unit: string | null;
  data_origin?: string | null;
  source?: Record<string, unknown>;
  selection?: Record<string, unknown>;
  source_spectra?: Record<string, unknown>[];
  source_processing?: Record<string, unknown>;
  source_digest?: string | null;
  processing_chain?: Record<string, unknown>[];
  application?: { version?: string | null; commit?: string | null };
  wavelength_unit?: string;
  region?: string | null;
  averaging_method?: string;
  wavelength_filter?: { min_nm: number; max_nm: number };
}

export interface SpectrumResponse {
  schema_version: string;
  scan_id: string;
  region: string;
  n_points_averaged?: number;
  point_index?: number;
  point_indices?: number[];
  effective_trim_pct_per_tail?: number;
  m_trimmed_per_tail?: number;
  baseline_corrected?: boolean;
  laser_normalized?: boolean;
  spectrum_type?: string;
  wavenumber: number[];
  wavelength?: number[];
  channel_indices?: number[];
  intensity: number[];
  n_channels: number;
  photodiode_mean?: number;
  provenance: SpectrumProvenance;
  // Zero-based positions in this point's arrays. An empty mask still means screened.
  hydration_masked_positions?: number[] | null;
  hydration_not_measured_positions?: number[] | null;
  // Despike provenance (spec §4.6; method selector issue #6).
  // All optional + defaulted server-side, so legacy clients are unaffected.
  // Present meaningfully when the request carried `despike_method=ml` (or the
  // legacy `despike=true`). For `despike_method=modz` the server returns the
  // raw spectrum and these stay falsy — the modz result is computed client-
  // side in the chain step, not at the fetch.
  despike_applied?: boolean;
  // Precise applied method string for ML masks, e.g. "ml_v1.3_tau_matched".
  despike_method?: string | null;
  n_masked_channels?: number;
  // ABSOLUTE CCD channel indices (0..2147) replaced on the ml path — point
  // endpoint only. Distinct coordinate system from masked_positions below.
  masked_channels?: number[];
  // Positions INTO the served wavenumber/intensity arrays where the ml
  // despike replaced channels (issue #8). Present on all three spectra
  // endpoints; the Workbench builds the red-triangle spike-marker mask from
  // these in ML mode. Empty/absent on none/modz (modz markers come from the
  // client-side modz compute). For a single region this is the channel's row
  // in that region's wavelength selection; for the R123 composite the served
  // array is the full 2148-stitch so these equal masked_channels.
  masked_positions?: number[];
  // Non-empty when an ML composite (R123) view could not be despiked all-or-
  // none because one or more contributing regions lack a stored mask. The UI
  // surfaces this as a warning rather than silently rendering a mixed view.
  despike_missing_regions?: string[];
  n_uncovered_contributor_channels?: number;
  // Echoed modz parameters when `despike_method=modz` was applied server-side
  // (optional; the Workbench modz path is client-side, so this is typically
  // unused there but typed for completeness against the backend contract).
  despike_params_used?: DespikeParams;
}

/** A marker for anomalous pixels (Jakubek et al. 2025, Supplemental Tables S3 and S4). */
export interface AnomalousPixel {
  position: number; // 0-based index in the served array
  channel: number; // Absolute 0-based CCD index
  table: 'S3' | 'S4';
}

export interface AnomalousPixelsResponse {
  schema_version: string;
  region: string;
  n_channels: number;
  anomalous_pixels: AnomalousPixel[];
}

// --- Processing Params ---

export interface BaselineParams {
  method?: string;
  lam?: number;
  max_iter?: number;
  wavenumber_range?: [number, number];
}

export interface FitParams {
  domain?: 'minerals' | 'organics' | 'hydration' | 'fluorescence';
  wavenumber_range?: [number, number];
  max_peaks?: number;
  min_snr?: number;
  fwhm_bounds?: [number, number];
  model_selection?: 'f-test' | 'aicc';
}

export interface ProcessingParams {
  baseline?: BaselineParams;
  fitting?: FitParams;
}

// --- Baseline ---

export interface BaselineRequest {
  wavenumber: number[];
  intensity: number[];
  params?: BaselineParams;
}

export interface BaselineResponse {
  schema_version: string;
  raw: number[];
  baseline: number[];
  corrected: number[];
  wavenumber: number[];
  params_used: BaselineParams;
}

// --- Fit ---

export interface FitRequest {
  wavenumber: number[];
  intensity: number[];
  params?: ProcessingParams;
  // Hydration: the fit input before the Workbench baseline step (rising-baseline rule).
  unbaselined_intensity?: number[];
  hydration_masked_positions?: number[];
}

// What the batch's hydration rules would do with a Workbench fit (the fit is unchanged).
export interface RisingBaselineCheck {
  status: 'flagged' | 'not_flagged' | 'not_computed' | 'off';
  rise_rel: number | null;
  rise_noise: number | null;
  b_lowA: number | null;
  rr_cut: number;
  rise_noise_min: number;
  note: string;
}

export interface BatchGate {
  name: string;
  value: number | null;
  threshold: number;
  // '>=': at least the threshold; '>': must exceed it.
  comparison: '>=' | '>';
  passes: boolean;
  note: string;
}

export interface BandBatchCheck {
  center_cm1: number | null;
  kept: boolean;
  reasons: string[];
  fitted_channels?: BatchGate | null;
  height_over_error?: BatchGate | null;
}

export interface HydrationBatchCheck {
  outcome: 'not_assessed' | 'not_fitted' | 'not_measured' | 'no_band' | 'stored';
  screening_note?: string | null;
  summary: string;
  rising_baseline: RisingBaselineCheck;
  prefit_snr: BatchGate;
  r2: BatchGate;
  r2_storage_floor: BatchGate;
  bands: BandBatchCheck[];
  setting_differences: string[];
  input_note: string;
  store_note: string;
}

// The batch's stored Raman bands at one point (GET /scans/{id}/points/{idx}/stored-bands).
export type RamanDomain = 'minerals' | 'organics' | 'hydration';

export interface StoredBand {
  fit_modality: RamanDomain;
  center_cm1: number | null;
  amplitude: number;
  fwhm_cm1: number | null;
  area: number | null;
  snr: number | null;
  fit_quality: number | null;
  mineral_assignment: string | null;
  kept_by: string | null;
  aicc_gain: number | null;
  step_p: number | null;
  fwhm_at_cap: boolean | null;
  cr_mask_review: boolean | null;
  shown: boolean;
}

export interface StoredBandsResponse {
  schema_version: string;
  scan_id: string;
  point_index: number;
  display_min_snr: number;
  bands: StoredBand[];
  assessment_recorded: boolean;
  // Per-band fields this database does not have; null in every band.
  unavailable_fields?: string[];
  note: string;
}

export interface Peak {
  center_cm1: number | null;
  center_uncertainty: number | null;
  amplitude: number;
  amplitude_uncertainty: number | null;
  fwhm_cm1: number | null;
  fwhm_uncertainty: number | null;
  area: number | null;
  snr: number | null;
  fit_quality: number | null;
  mineral_assignment: string | null;
  assignment_confidence: number | null;
  fit_modality: string;
  sharpness_ratio: number | null;
  pass_sharpness: boolean | null;
  // Tri-state Workbench Quality badge: "pass" | "review" | "fail".
  // Null only on responses from legacy backends that predate v4.1.12; the
  // current backend always populates it via services.quality.
  quality: 'pass' | 'review' | 'fail' | null;
}

export interface FitProvenance {
  params_used: ProcessingParams;
  calibration_version: string | null;
  config_hash: string;
  wavenumber_unit: string;
  intensity_unit: string | null;
}

export interface FitResponse {
  schema_version: string;
  peaks: Peak[];
  n_peaks: number;
  // Null when a hydration fit keeps no band: there is no fitted curve to describe.
  r_squared: number | null;
  model_selection_method: string;
  residual: number[];
  baseline: number[];
  corrected: number[];
  wavenumber: number[];
  provenance: FitProvenance;
  hydration_batch_check?: HydrationBatchCheck | null;
}

// --- Config ---

export interface MineralRule {
  label: string;
  lo: number;
  hi: number;
}

export interface FeaturesConfig {
  // Runtime feature flags (see backend `FeaturesConfig`). Default each
  // to `true` so a missing field on legacy backends (pre-issue-#21)
  // doesn't accidentally hide nav.
  pds_browser: boolean;
}

export interface ConfigResponse {
  reference_release_id?: string | null;
  schema_version: string;
  config_hash: string;
  fitting: {
    r1_fit_range: [number, number];
    max_peaks: number;
    min_snr: number;
    fwhm_bounds_minerals: [number, number];
    fwhm_bounds_organics: [number, number];
    fwhm_bounds_hydration: [number, number];
    model_selection: string;
    ftest_alpha: number;
    hydration_fit_range: [number, number];
    organics_fit_range: [number, number];
    posthoc_filters: {
      r2_min: number;
      sharpness_max: number;
      organics_fwhm: Record<string, number>;
      hydration_center_range: [number, number];
    };
    mineral_rules: MineralRule[];
    parallel_workers: number;
  };
  fluorescence_fitting: {
    fit_range_nm: [number, number];
    fwhm_range_nm: [number, number];
    max_peaks: number;
    snr_threshold: number;
    fluorescence_rules: MineralRule[];
  };
  preprocessing: {
    baseline_method: string;
    lam: number;
    iters: number;
    trim_mean_baseline_pct: number;
  };
  calibration: {
    version: string;
    laser_wavelength_nm: number;
    cutoff_channel: number;
    n_channels: number;
    raman_coefficients: number[];
    fluorescence_coefficients: number[];
  };
  auth: AuthConfig;
  features?: FeaturesConfig;
  access_mode: 'internal' | 'public';
  tier: 'team' | 'public';
  capabilities: {
    references: boolean;
    comparison?: boolean;
  };
}

/** GET /api/config/bootstrap: the anonymous subset the SPA needs before login. */
export interface BootstrapConfigResponse {
  schema_version: string;
  auth: AuthConfig;
}

// --- Auth (§13.4) ---

export type AuthMode = 'auth0' | 'cf-access' | 'dev';

export interface AuthConfig {
  auth_mode: AuthMode;
  auth0_domain: string | null;
  auth0_client_id: string | null;
  auth0_audience: string | null;
  role_claim_uri: string | null;
}

// --- Health ---

export interface HealthCheck {
  status: 'ok' | 'error';
  [key: string]: unknown;
}

export interface HealthResponse {
  schema_version: string;
  status: 'ok' | 'degraded' | 'error';
  timestamp: string;
  pipeline_version: string;
  checks: {
    database: HealthCheck;
    config: HealthCheck;
    pds_reachable: HealthCheck;
    job_queue: HealthCheck;
    unprocessed_scans: HealthCheck;
  };
}

// --- PDS ---

export interface PdsSol {
  sol: number;
  n_scans: number;
  data_volume_mb: number | null;
  pds_url: string;
}

export interface PdsAvailableResponse {
  schema_version: string;
  sols: PdsSol[];
  total: number;
  already_ingested: number[];
}

export interface PdsDownloadRequest {
  sol: number;
  force_reingest?: boolean;
}

export interface PdsDownloadResponse {
  schema_version: string;
  job_id: string;
  status: string;
  queue_position: number;
  sol: number;
  submitter_token: string;
  created_at: string;
}

// --- WebSocket Messages (spec protocol v2) ---

export interface WsProgressMessage {
  type: 'progress';
  phase: 'downloading' | 'ingesting' | 'aci_download' | string;
  progress: number;  // 0.0 to 1.0
  message: string;
}

export interface WsCompleteMessage {
  type: 'complete';
  result: {
    n_scans: number;
    n_spectra: number;
    n_aci: number;
    n_downloaded: number;
    n_skipped: number;
    warnings: string[];
  };
}

export interface WsErrorMessage {
  type: 'error';
  error: string;
  partial_result?: { n_scans: number; n_spectra: number };
}

export interface WsHeartbeatMessage {
  type: 'heartbeat';
}

export interface WsCancelledMessage {
  type: 'cancelled';
  job_id: string;
}

export type WsMessage =
  | WsProgressMessage
  | WsCompleteMessage
  | WsErrorMessage
  | WsHeartbeatMessage
  | WsCancelledMessage;

// --- Filter params (client-side) ---

export interface ScanFilterParams {
  literal_target?: boolean;
  sol?: number;
  scan_name?: string;
  sol_from?: number;
  sol_to?: number;
  target?: string;
  scan_class?: string;
  scan_type?: string;
  processing_status?: string;
  has_fitted_peaks?: boolean;
  sort_by?: 'sol' | 'target';
  sort_order?: 'asc' | 'desc';
  offset?: number;
  limit?: number;
}

// Despike method selector (issue #6). Three-way replacement for the legacy
// `despike: bool` on/off semantics:
//   - 'none' — no despike (server returns raw; legacy `despike=false`).
//   - 'ml'   — server applies stored cosmic-ray masks + interpolation; the
//              returned `intensity` IS despiked (legacy `despike=true`).
//   - 'modz' — server returns raw; the rolling-median MAD compute runs
//              client-side in the chain step. Sent so the contract is
//              explicit, but `none` and `modz` are interchangeable at the
//              fetch (both yield a raw spectrum).
export type DespikeMethod = 'none' | 'ml' | 'modz';

export interface SpectrumParams {
  region?: string;
  baseline_corrected?: boolean;
  spectrum_type?: string;
  averaging_method?: 'mean' | 'trim_mean' | 'median';
  trim_pct?: number;
  // Despike method applied server-side (spec §4.6; issue #6). Supersedes the
  // legacy `despike: bool`. Only `ml` changes the returned array; `none` and
  // `modz` both return raw.
  despike_method?: DespikeMethod;
  // Legacy on/off flag — still accepted by the backend. New code should send
  // `despike_method` instead. Retained for backward compatibility.
  despike?: boolean;
}

export interface SubsetRequest {
  point_indices: number[];
  region?: string;
  averaging_method?: 'mean' | 'trim_mean' | 'median';
  trim_pct?: number;
  despike_method?: DespikeMethod;
  // Legacy on/off flag (see SpectrumParams.despike).
  despike?: boolean;
}

// --- Despike ---

export interface DespikeParams {
  window_size?: number;
  zscore_threshold?: number;
  max_iterations?: number;
  sulfate_guard?: boolean;
}

export interface DespikeRequest {
  wavenumber: number[];
  intensity: number[];
  params?: DespikeParams;
}

export interface DespikeResponse {
  schema_version: string;
  despiked: number[];
  spike_mask: boolean[];
  n_spikes: number;
  params_used: DespikeParams;
}

// --- Background Subtraction ---

export interface BackgroundRequest {
  wavenumber: number[];
  intensity: number[];
  bg_type: 'as' | 'fs';
  scale: 'auto' | number;
  scan_ppp: number;
}

export interface BackgroundResponse {
  schema_version: string;
  subtracted: number[];
  background_scaled: number[];
  scale_used: number;
  bg_type: 'as' | 'fs';
}

// --- Access Mode ---

export interface AccessModeResponse {
  schema_version: string;
  access_mode: 'internal' | 'public';
}

// --- Processing Chain ---

export type ProcessingStage = 'raw' | 'despiked' | 'bg_subtracted' | 'baseline_corrected' | 'raman_fitted';

export interface ProcessingArtifacts {
  spikeMask?: boolean[];
  baseline?: number[];
  baselineRange?: [number, number];
  background?: number[];
  backgroundScaled?: number[];
  fitCurve?: number[];
  peaks?: Peak[];
  // The batch rules applied to this fit. Undo and Reset restore it with the fit.
  hydrationCheck?: HydrationBatchCheck | null;
  residual?: number[];
  // Null when a hydration fit keeps no band.
  rSquared?: number | null;
  modelSelectionMethod?: string;
  fitRange?: [number, number];
  // Unit of fitRange: nm for a fluorescence fit (fitted on wavelength), else cm-1.
  fitRangeUnit?: 'cm-1' | 'nm';
}

export interface ExportTrace {
  provenance: SpectrumProvenance;
  source: Record<string, unknown>;
  selection: Record<string, unknown>;
  wavelength: number[] | null;
  channel_indices: number[];
  wavenumber: number[];
  intensity: number[];
}

export interface ProcessingSnapshot {
  inputToken?: number;
  trace?: ExportTrace;
  processingChain?: Record<string, unknown>[];
  stage: ProcessingStage;
  raman: { wavenumber: number[]; intensity: number[] };
  params: Record<string, unknown>;
  artifacts?: ProcessingArtifacts;
}

export interface PointSelectionState {
  mode: 'average' | 'subset' | 'point';
  indices?: number[];
  pointIdx?: number;
}

// --- Approved laboratory metadata for spectral comparisons ---

export type ReferenceModality = 'raman' | 'fluorescence';
export type ReferenceRole = 'measurement' | 'source_mean';
export type ReferenceLevel = 'supplied' | 'norm' | 'base';

export interface ReferenceQuery {
  release_id: string;
  modality: ReferenceModality;
  q?: string;
  instrument?: string;
  form?: string;
  role?: ReferenceRole;
  cursor?: string;
  limit?: number;
}

export interface ComparisonReference {
  source_digest: string;
  baseline_defaults: { method:string; lam:number; max_iter:number; wavenumber_range:[number,number] | null } | null;
  release_id: string;
  trace_revision_id: string;
  file_revision_id: string;
  record_id: string;
  file_id: string;
  trace_index: number;
  point_count: number;
  source_sha256: string;
  axis_sha256: string;
  intensity_sha256: string;
  source_label: string;
  sample_name: string;
  sample_form: string | null;
  instrument: string | null;
  column_role: ReferenceRole;
  modality: ReferenceModality;
  x_quantity: 'wavelength' | 'raman_shift';
  x_unit: 'nm' | 'cm-1';
  x_evidence: string;
  y_unit: string | null;
  excitation_value: number | null;
  excitation_unit: string | null;
  excitation_evidence: string | null;
  source_processing: string[];
  source_processing_state: 'unprocessed' | 'baseline_corrected' | 'unknown';
  source_processing_evidence: string | null;
  qa_flags: string[];
  citation_text: string | null;
  citation_doi: string | null;
  citation_source: string | null;
  license_identifier: string | null;
  license_text: string | null;
  license_source: string;
  rights_status: 'known';
  available_levels: ReferenceLevel[];
  evidence: {
    numeric_export: boolean;
    synthetic: boolean;
    citation_export: boolean;
    institution: string | null;
    formula: string | null;
    acquisition: string | null;
    processing_field: string | null;
    y_evidence: string | null;
    resolution: { value:number; unit:string; evidence:string } | null;
    parse_notes: string[];
    saturated: boolean | null;
    quality_evidence: string | null;
    break_before: number[];
    normalization_basis: string | null;
    normalization_evidence: string | null;
    baseline_removed: boolean | null;
    baseline_evidence: string | null;
    strictly_increasing: boolean;
  };
}

export interface ReferencePage {
  items: ComparisonReference[];
  next_cursor: string | null;
}

export interface NativeReference extends ComparisonReference {
  x: number[];
  y: number[];
}
