// ============================================================
// Map Mode TypeScript interfaces
// Matches MAP_MODE_SPEC.md wire format
// ============================================================

// --- Point Geometry ---

export interface PointSet {
  scan_id: string;
  source: 'sherloc' | 'pixl' | string;
  coordinate_source: 'aci_pixel' | 'scanner_workspace_transformed' | string;
  points: DisplayPoint[];
  voronoi: VoronoiGeometry | null;
}

export interface DisplayPoint {
  index: number;
  x: number; // ACI pixel
  y: number; // ACI pixel
}

export interface VoronoiGeometry {
  vertices: [number, number][];
  regions: number[][];
  boundary: [number, number][];
  edge_mask: boolean[];
}

// --- Scalar Layers ---

export interface ScalarLayer {
  id: string;
  point_set_id: string;
  label: string;
  domain: string;
  class_id: string | null;
  value_type: string;
  values: LayerValue[];
  colormap: ColormapConfig;
  opacity: number;
  visible: boolean;
}

export interface LayerValue {
  value: number | null;
  status: 'measured' | 'below_threshold' | 'missing' | 'masked' | 'not_measured' | 'not_assessed';
  hydration?: MapDomainResult;
  uncertainty: number | null;
  metadata: Record<string, unknown>;
}

export interface ColormapConfig {
  type: 'sequential' | 'mono_channel';
  name: string; // 'viridis', 'red', 'green', 'blue'
  range: [number, number];
}

// --- Display Modes ---

export type GeometryMode = 'voronoi' | 'ring' | 'combined';

export type DisplayMode =
  | { type: 'all_domains' }
  | { type: 'domain'; domain: string }
  | { type: 'class'; domain: string; class_id: string }
  | { type: 'rgb_mix'; channels: RGBChannelAssignment };

export interface RGBChannelAssignment {
  red: LayerRef | null;
  green: LayerRef | null;
  blue: LayerRef | null;
}

export interface LayerRef {
  domain: string;
  class_id: string | null;
  value_type: string;
}

// --- WebSocket Messages ---

export interface WSJobStarted {
  type: 'job_started';
  seq: number;
  job_id: string;
  n_points: number;
  domains: string[];
  voronoi: VoronoiGeometry | null;
}

export interface MapDomainResult {
  status: string;
  peaks: WSPeakResult[];
  reason?: string;
  screened?: boolean;
}

export interface WSPointFitted {
  type: 'point_fitted';
  seq: number;
  point_index: number;
  x: number;
  y: number;
  results: Record<string, MapDomainResult>;
  /** Authoritative server-side fitted count at the time this point completed. */
  fitted?: number;
}

export interface WSPeakResult {
  /** Set on a mineral or organic band whose SNR was below 3 before rounding. */
  below_threshold?: boolean;
  center_cm1?: number;
  center_nm?: number;
  snr: number;
  assignment: string;
  fwhm_cm1?: number;
  fwhm_nm?: number;
}

/**
 * A per-point result retained server-side, from
 * `GET /api/map/jobs/{job_id}/results`.
 *
 * Same shape as the `point_fitted` frame minus the stream envelope, so a
 * recovered point is ingested through exactly the same path as a streamed
 * one.
 */
export interface MapJobFitPoint {
  point_index: number;
  x: number;
  y: number;
  results: Record<string, MapDomainResult>;
}

/** Full payload of `GET /api/map/jobs/{job_id}/results`. */
export interface MapJobResults {
  job_id: string;
  status: string;
  fitted: number;
  total: number;
  /** True when the job outgrew the server's retention ceiling. */
  truncated: boolean;
  points: MapJobFitPoint[];
}

export interface WSProgress {
  type: 'progress';
  seq: number;
  fitted: number;
  total: number;
  pct: number;
  elapsed_s: number;
  eta_s: number;
}

export interface WSLog {
  type: 'log';
  seq: number;
  point_index: number;
  message: string;
}

// The three terminal frames below carry the name the server actually
// sends (`complete` / `error` / `cancelled`) alongside the longer form
// the client has always also accepted. The union previously listed only
// the long form, which made the real branches unreachable to the type
// checker — and those branches are what tells a reconnecting client the
// job is over rather than dropped.
export interface WSJobComplete {
  type: 'job_complete' | 'complete';
  seq: number;
  summary: {
    total_points: number;
    detections: Record<string, number>;
    elapsed_s: number;
  };
}

export interface WSJobFailed {
  type: 'job_failed' | 'error';
  seq: number;
  error: string;
  partial_results?: number;
}

/**
 * Terminal acknowledgement of a cancel.
 *
 * Normally emitted by the fitting thread once it has stopped — carrying a
 * `seq` like every other streamed frame, and landing behind the last point
 * that thread retained. The client fetches the server's retained results
 * as soon as it sees this, so that ordering is what stops the point the
 * job was fitting when the cancel landed from being lost (issue #6).
 *
 * The WebSocket handler synthesises it (without a `seq`) in two cases: the
 * job had not started, so nothing was in flight; or the fitting thread did
 * not stop inside the drain window. `results_final` is false only in that
 * second case — the retained results may still be one point short.
 */
export interface WSJobCancelled {
  type: 'job_cancelled' | 'cancelled';
  seq?: number;
  job_id?: string;
  fitted?: number;
  total?: number;
  results_final?: boolean;
}

export interface WSHeartbeat {
  type: 'heartbeat';
  status?: string;
  fitted?: number;
  total?: number;
  queue_position?: number;
  elapsed_s?: number;
  since_last_message_s?: number;
  stalled?: boolean;
  timed_out?: boolean;
}

export type WSServerMessage =
  | WSJobStarted
  | WSPointFitted
  | WSProgress
  | WSLog
  | WSJobComplete
  | WSJobFailed
  | WSHeartbeat
  | { type: 'job_queued'; seq: number }
  | WSJobCancelled
  | { type: 'point_fitted_batch'; seq: number; points: WSPointFitted[] }
  | { type: 'ping' };

// --- Classification ---

export interface ClassificationRule {
  domain: string;
  class_id: string;
  label: string;
  center: number;        // cm-1 for Raman, nm for fluorescence
  range: number;         // half-width for peak matching
  snr_threshold: number; // default: 3.0
  disabled: boolean;
}

export interface ClassificationProfile {
  name: string;
  rules: ClassificationRule[];
}

// --- Transform State ---

export interface Transform {
  x: number;
  y: number;
  scale: number;
}
