import type { ScanDetail, ScanPoint, SpectrumProvenance, DespikeParams, BaselineParams } from './types';

export interface ComparisonScan {
  scan: Omit<ScanDetail, 'colorized_aci_available' | 'processing_error' | 'shots_per_point'> & {
    shots_per_point: number | null;
    product_role: string | null;
    synthetic: boolean;
  };
  points: Omit<ScanPoint, 'x_aci_pixel' | 'y_aci_pixel' | 'x_aci_pixel_colorized' | 'y_aci_pixel_colorized'>[];
  n_points: number;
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

export type Region = 'R1' | 'R123';
export type Bounds = [number, number];
export type Baseline = Required<Pick<BaselineParams, 'method' | 'lam' | 'max_iter'>> & {
  wavenumber_range?: Bounds;
};

export interface Recipe {
  region: Region;
  despike_method: 'none' | 'ml' | 'modz';
  despike_params?: Required<DespikeParams>;
  level: 'norm' | 'base' | 'bkg_base';
  background?: { bg_type: 'as' | 'fs'; scale: 'auto' | number };
  baseline?: Baseline;
}

export interface RowRequest {
  row_id: string;
  revision: number;
  source: PointSource | AverageSource;
  recipe: Recipe;
  expected_source_digest?: string;
  expected_native_digest?: string;
}

export interface RowResult {
  row_id: string;
  revision: number;
  source_digest: string;
  result_digest: string;
  native_digest: string;
  defaults: { modz: Required<DespikeParams>; baseline: Baseline };
  selection: Partial<AverageResult> & Record<string, unknown>;
  label: string;
  axis: {
    quantity: 'raman_shift' | 'wavelength';
    unit: 'cm-1' | 'nm';
    break_before: number[];
    median_spacing: number | null;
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
  steps: {
    operation: string;
    status: string;
    parameters: Record<string, unknown>;
    results: Record<string, unknown>;
  }[];
  provenance: SpectrumProvenance;
  warnings: string[];
  synthetic: boolean;
}

export interface ComparisonRow {
  paletteSlot: number;
  keepOwn?: boolean;
  request: RowRequest;
  result: RowResult;
  scan: ComparisonScan['scan'];
}

export interface ExportRequest {
  revision: number;
  rows: { request: RowRequest; result_digest: string }[];
  display: {
    active_id: string;
    palette_slots: Record<string, number>;
    keep_own_settings: string[];
    x_limits?: Bounds;
  };
  outputs: { format: 'svg' }[];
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
    rows: { id: string; label: string; offset: number; width_pt: number }[];
  };
  preview_svg: string;
  warnings: string[];
}
