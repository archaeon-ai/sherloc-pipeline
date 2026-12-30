import type { ScanDetail, ScanPoint, SpectrumProvenance } from './types';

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

export interface Recipe {
  region: 'R1';
  despike_method: 'none' | 'ml';
  level: 'norm';
}

export interface RowRequest {
  row_id: string;
  revision: number;
  source: PointSource;
  recipe: Recipe;
  expected_source_digest?: string;
}

export interface RowResult {
  row_id: string;
  revision: number;
  source_digest: string;
  result_digest: string;
  selection: Record<string, unknown>;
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
  request: RowRequest;
  result: RowResult;
  scan: ComparisonScan['scan'];
}

export interface ExportRequest {
  revision: number;
  rows: { request: RowRequest; result_digest: string }[];
  display: { active_id: string; palette_slots: Record<string, number> };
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
