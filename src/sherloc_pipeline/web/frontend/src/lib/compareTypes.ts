import type { ComparisonReference, ScanDetail, ScanPoint, SpectrumProvenance, DespikeParams, BaselineParams, FitParams, FitResponse } from './types';

export interface ComparisonScan {
  scan: Omit<ScanDetail, 'colorized_aci_available' | 'processing_error' | 'shots_per_point'> & {
    shots_per_point: number | null;
    product_role: string | null;
    synthetic: boolean;
  };
  points: Omit<ScanPoint, 'x_aci_pixel' | 'y_aci_pixel' | 'x_aci_pixel_colorized' | 'y_aci_pixel_colorized'>[];
  n_points: number;
}

export interface ReferenceSource {
  kind: 'reference';
  release_id: string;
  trace_revision_id: string;
  id?: never;
  point_index?: never;
  average?: never;
}

export interface PointSource {
  kind: 'point';
  id: string;
  point_index: number;
}

export interface Average {
  method: 'mean' | 'median' | 'trim_mean';
  trim_pct?: number;
}

export interface AverageResult {
  n_requested: number;
  n_used: number;
  contributor_indices: number[];
  omitted_indices: number[];
  laser_normalized: number;
  stored_normalization: boolean;
  ml_covered: number | null;
  average: {
    method: Average['method'];
    requested_trim_pct: number | null;
    resolved_trim_pct?: number | null;
    effective_trim_pct_per_tail: number;
    cut_per_tail: number;
    plain_mean_fallback: boolean;
  };
}

export type AverageSource = {
  id: string;
  average: Average;
  point_index?: never;
} & ({ kind: 'scan' } | { kind: 'subset'; point_indices: number[] });

export type GroupOption = 'all_points' | 'scan_averages';
export type GroupSource = {
  kind: 'group';
  id?: never;
  point_index?: never;
} & (
  | { option: 'all_points'; members: { id: string }[]; average: Average }
  | { option: 'scan_averages'; members: { kind: 'scan'; id: string; average: Average }[]; average?: never }
);

export interface MemberEvidence {
  id: string;
  scan_name: string;
  sol: number;
  n_used: number;
  n_requested: number;
  omitted_indices: number[];
  shots_per_point: number | null;
  average?: AverageResult['average'];
  max_photodiode: number | null;
  native_digest: string;
}

export interface GroupEvidence {
  option: GroupOption;
  members: MemberEvidence[];
  membership_incomplete: boolean;
  membership_reviewed: boolean;
  exposure: {
    mixed: boolean;
    per_shot: boolean;
    warning?: string;
    assumption?: string;
    reference_count: number | null;
    unit: 'point' | 'scan';
    weights: number[];
    weight_basis: 'equal' | 'shots';
  };
  noise_check: {
    unit: 'cm-1' | 'nm';
    signal_window: [number, number];
    noise_window: [number, number];
    rms_difference: number | null;
    noise_std: number | null;
    factor: number;
    exceeds_noise: boolean | null;
  };
}

export type Region = 'R1' | 'R123';
export type Bounds = [number, number];
export type Baseline = Required<Pick<BaselineParams, 'method' | 'lam' | 'max_iter'>> & {
  wavenumber_range?: Bounds;
};

export interface Recipe {
  region: Region;
  despike_method: 'none' | 'ml' | 'modz';
  despike_params?: Required<DespikeParams>;
  level: 'norm' | 'base' | 'bkg_base' | 'supplied';
  background?: { bg_type: 'as' | 'fs'; scale: 'auto' | number };
  baseline?: Baseline;
  fitting?: Required<FitParams>;
}

export type ComparisonFit = Pick<FitResponse, 'n_peaks' | 'peaks' | 'r_squared' | 'model_selection_method' | 'hydration_batch_check'> & {
  status: 'applied' | 'empty' | 'refused' | 'skipped' | 'failed';
  request: { fitting: Required<FitParams> };
  interval_indices: Bounds | null;
  provenance: { input_result_digest: string; warnings: string[]; config_hash: string };
};

export interface RowRequest {
  row_id: string;
  revision: number;
  source: PointSource | AverageSource | GroupSource | ReferenceSource;
  recipe: Recipe;
  expected_source_digest?: string;
  expected_native_digest?: string;
  expected_input_digest?: string;
  membership_reviewed?: boolean;
}

export interface RowResult {
  reference?: ComparisonReference;
  row_id: string;
  revision: number;
  source_digest: string;
  result_digest: string;
  native_digest: string;
  input_digest: string;
  signal_digest: string;
  identity: Record<string, unknown>;
  defaults: { figure?: ArtworkDefaults; modz: Required<DespikeParams>; baseline: Baseline };
  selection: Partial<AverageResult & GroupEvidence> & Record<string, unknown>;
  label: string;
  axis: {
    quantity: 'raman_shift' | 'wavelength';
    unit: 'cm-1' | 'nm';
    break_before: number[];
    x_sha256_le_f64: string;
    median_spacing: number | null;
    repeated_adjacent: number;
    reported_resolution: Record<string, unknown> | null;
  };
  x: number[];
  y: number[];
  y_unit: 'counts' | 'au' | 'other' | 'unknown';
  channel_indices: number[];
  wavelength: number[];
  wavenumber: number[];
  level: string;
  path: string[];
  fit: ComparisonFit | null;
  fit_y?: (number | null)[];
  fit_line?: (number | null)[];
  residual?: (number | null)[];
  steps: {
    operation: string;
    status: string;
    parameters: Record<string, unknown>;
    results: Record<string, unknown>;
  }[];
  provenance: Omit<SpectrumProvenance,'wavenumber_unit'> & { wavenumber_unit:string | null };
  warnings: string[];
  synthetic: boolean;
}

export interface ArtworkDefaults {
  science_mm: { one_column: number; two_columns: number };
  alternate_mm: { alternate_one: number; alternate_two: number; alternate_three: number };
  text_pt: number;
  axes_width_pt: number;
  trace_width_pt: number;
  font_families: string[];
}

export interface PageOptions {
  preset: keyof ArtworkDefaults['science_mm'] | keyof ArtworkDefaults['alternate_mm'];
  width_mm?: number;
  height_mm?: number;
  text_pt?: number;
}

export type Pattern = 'solid' | 'longdash' | 'dot' | 'dashdot';
export interface RowStyle {
  name?: string;
  color?: string;
  line?: Pattern;
  width_pt?: number;
}

export interface AxisOptions {
  visible?: boolean;
  title?: string;
  minimum?: number;
  maximum?: number;
  interval?: number;
  numbers?: boolean;
  ticks?: boolean;
}

export interface FigureOptions {
  x_axis?: AxisOptions;
  y_axis?: AxisOptions;
  reverse_x?: boolean;
  grid?: 'off' | 'x' | 'y' | 'both';
  grid_line?: 'solid' | 'dotted';
  legend_position?: 'off' | 'above' | 'below' | 'right';
  legend_content?: 'auto' | 'numbers' | 'names' | 'names_and_path';
}

export interface FormatDraft {
  rows: ComparisonRow[];
  options: FigureOptions;
}

export type DisplayMode = 'stack' | 'overlay';

export interface Match {
  anchor_id: string;
  interval: Bounds;
}

export interface ComparisonRow {
  opened?: { status: 'Unchanged' | 'Changed'; resultChanged: boolean; fitNotRestored: boolean };
  style?: RowStyle;
  adjustment?: number;
  displayScale?: number;
  paletteSlot: number;
  keepOwn?: boolean;
  beforeFit?: { request: RowRequest; result: RowResult };
  memberScans?: ComparisonScan['scan'][];
  request: RowRequest;
  result: RowResult;
  scan?: ComparisonScan['scan'];
}

export type FigureKind = 'png' | 'svg' | 'pdf' | 'eps' | 'tiff';

export type FigureOutput =
  | { format: 'png' | 'tiff'; dpi: number }
  | { format: 'svg' | 'pdf' | 'eps'; dpi?: never };

export interface PrintedFile {
  filename: string;
  format: FigureKind;
  dpi: number | null;
  pixels: Bounds | null;
  width_mm: number;
  height_mm: number;
}

export interface ExportRequest {
  revision: number;
  rows: { request: RowRequest; result_digest: string }[];
  display: {
    options: FigureOptions & { styles: Record<string, RowStyle>; page?: PageOptions };
    active_id: string;
    mode: DisplayMode;
    manual_offsets: Record<string,number>;
    manual_scales: Record<string,number>;
    peak_match?: Match & { rule: 'endpoint-chord/1'; participants: string[] };
    palette_slots: Record<string, number>;
    keep_own_settings: string[];
    x_limits?: Bounds;
  };
  outputs: FigureOutput[];
}

export interface Proof {
  revision: number;
  proof_digest: string;
  account: { subject: string; provider: string; tier: string; synthetic: boolean };
  display: {
    page: {
      width_mm: number; height_mm: number; font: string;
      fallback_fonts: Record<string, string>; text_pt: number; axes_width_pt: number;
    };
    rows: { id: string; label: string; offset: number; width_pt: number; scale?: number; color?: string }[];
    axes?: { x: { limits: Bounds; unit: string }; y: { limits: Bounds; unit: string } };
    mode?: DisplayMode;
    peak_match?: Match | null;
  };
  preview_png?: string;
  preview_svg?: string | null;
  outputs?: PrintedFile[];
  warnings: string[];
}
