// ============================================================
// Typed API client for SHERLOC Web API v1.0.0
// ============================================================

import type {
  ComparisonReference,
  NativeReference,
  ReferencePage,
  ReferenceQuery,
  ScanListResponse,
  ScanDetailResponse,
  ScanPointsResponse,
  SpectrumResponse,
  AnomalousPixelsResponse,
  BaselineRequest,
  BaselineResponse,
  FitRequest,
  FitResponse,
  StoredBandsResponse,
  ConfigResponse,
  HealthResponse,
  PdsAvailableResponse,
  PdsDownloadRequest,
  PdsDownloadResponse,
  ScanFilterParams,
  SpectrumParams,
  SubsetRequest,
  DespikeRequest,
  DespikeResponse,
  BackgroundRequest,
  BackgroundResponse,
  AccessModeResponse,
} from './types';

import type { ComparisonScan, ExportRequest, Proof, RowRequest, RowResult } from './compareTypes';
import { bootstrapAuthReady, getSession } from './auth';
import { get } from 'svelte/store';
import { appConfig, clearSessionState, processingNotice, sessionGeneration, sessionRequests } from './stores';
import type { DisplayPoint, MapJobResults, VoronoiGeometry } from './types/map';
import type { MapJobStatus } from './mapProgress';

const API_BASE = '/api';

export class ApiError extends Error {
  constructor(
    public status: number,
    public errorClass: string,
    public detail?: string,
  ) {
    super(`${errorClass}${detail ? ': ' + detail : ''}`);
    this.name = 'ApiError';
  }
}

// The fixed texts of a refused reference and what each takes away. The last one is this
// page's own check: the release asked for is not the one in force.
const referenceRefusals = new Map<string, 'library' | 'release' | 'trace'>([
  ['References are disabled','library'], ['Comparison references unavailable','library'],
  ['Reference release unavailable','release'], ['Reference trace unavailable','trace'],
  ['Reference file unavailable','trace'], ['Library unavailable','release'],
]);

/** What a 404 about a reference covers. Undefined for any other failure, as a missing scan or point. */
export function referenceRefusal(cause: unknown) {
  return cause instanceof ApiError && cause.status === 404
    ? referenceRefusals.get((cause.detail ?? '').replace(/\.$/,'')) : undefined;
}

/**
 * Thrown by protected helpers (fetchAciImage, getMapLayers) when no
 * authenticated session exists at request time. Distinct from ApiError
 * so call sites can render an "auth required" UI state instead of an
 * "operation failed" banner.
 */
export class AuthRequiredError extends Error {
  constructor() {
    super('Authenticated session required');
    this.name = 'AuthRequiredError';
  }
}

/**
 * Gate protected requests. Awaits the auth-bootstrap settlement (so the
 * initial silent-SSO has a chance to mint a token), then verifies the
 * session is authenticated for auth0 mode. cf-access + dev modes pass
 * through (isAuthenticated() returns true in those modes).
 *
 * Throws AuthRequiredError BEFORE any network request when:
 *   - bootstrap settled with no session at all, OR
 *   - auth0 mode but isAuthenticated() === false.
 */
async function ensureAuthenticated(generation: number): Promise<void> {
  await bootstrapAuthReady;
  if (generation !== sessionGeneration) throw new AuthRequiredError();
  const session = getSession();
  if (session === null) {
    clearSessionState();
    throw new AuthRequiredError();
  }
  if (session.mode === 'auth0') {
    const authenticated = await session.isAuthenticated();
    if (generation !== sessionGeneration) throw new AuthRequiredError();
    if (!authenticated) {
      clearSessionState();
      throw new AuthRequiredError();
    }
  }
}

/**
 * Resolve an Authorization header for the active auth backend.
 * Returns an empty object in cf-access mode (no header needed),
 * before bootstrapAuth() resolves, or whenever getToken() returns "".
 */
async function authHeaders(): Promise<Record<string, string>> {
  const session = getSession();
  if (session === null || session.mode !== 'auth0') return {};
  const token = await session.getToken();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

async function withSessionRequest<T>(
  generation: number,
  request: (headers: Record<string, string>, signal: AbortSignal) => Promise<T>,
  cancel?: AbortSignal | null,
): Promise<T> {
  if (generation !== sessionGeneration) throw new AuthRequiredError();
  const headers = await authHeaders();
  if (generation !== sessionGeneration) throw new AuthRequiredError();
  const controller = new AbortController();
  cancel?.throwIfAborted();
  const abort = () => controller.abort();
  cancel?.addEventListener('abort', abort, { once: true });
  sessionRequests.add(controller);
  try {
    return await request(headers, controller.signal);
  } catch (error) {
    if (generation !== sessionGeneration && !(error instanceof ApiError)) throw new AuthRequiredError();
    throw error;
  } finally {
    cancel?.removeEventListener('abort', abort);
    sessionRequests.delete(controller);
  }
}

function invalidateSessionOnAuthFailure(res: Response): void {
  if (res.status === 401 || (
    res.status === 403 && res.headers.get('X-Sherloc-Auth-Failure') === 'authorization'
  )) clearSessionState();
}

async function fetchJson<T>(
  path: string, init?: RequestInit, generation = sessionGeneration, responseType: 'json' | 'blob' = 'json',
): Promise<T> {
  return withSessionRequest(generation, async (headers, signal) => {
    const request = () => fetch(`${API_BASE}${path}`, {
      ...init,
      signal,
      headers: {
        'Content-Type': 'application/json',
        ...headers,
        ...init?.headers,
      },
    });
    let res = await request();
    if (generation !== sessionGeneration) throw new AuthRequiredError();
    if (res.status === 429 && (path.startsWith('/process/') || path.startsWith('/compare/'))) {
      const retryAfter = res.headers.get('Retry-After');
      const seconds = retryAfter?.trim() ? Number(retryAfter) : NaN;
      const delay = Number.isFinite(seconds) && seconds >= 0
        ? Math.min(60, Math.max(1, Math.ceil(seconds))) : 5;
      const notice = { message: `Server busy, retrying in ${delay} s` };
      processingNotice.set(notice);
      try {
        await new Promise<void>(resolve => {
          const finish = () => {
            clearTimeout(timer);
            signal.removeEventListener('abort',finish);
            resolve();
          };
          const timer = setTimeout(finish,delay * 1000);
          if (path.startsWith('/compare/')) {
            signal.addEventListener('abort',finish,{ once:true });
            if (signal.aborted) finish();
          }
        });
        if (generation !== sessionGeneration) throw new AuthRequiredError();
        signal.throwIfAborted();
        res = await request();
      } finally {
        processingNotice.update(current => current === notice ? null : current);
      }
    }
    if (generation !== sessionGeneration) throw new AuthRequiredError();
    if (!res.ok) {
      invalidateSessionOnAuthFailure(res);
      let errorClass = `HTTP ${res.status}`;
      let detail: string | undefined;
      try {
        const body = await res.json();
        errorClass = body.error || errorClass;
        detail = Array.isArray(body.detail) && path.startsWith('/compare/')
          ? body.detail.map((item: { msg: string }) => item.msg).join('. ')
          : body.detail;
      } catch {
        // response body was not JSON
      }
      throw new ApiError(res.status, errorClass, detail);
    }
    const data = responseType === 'blob'
      ? { status: res.status, length: res.headers.get('Content-Length'), blob: await res.blob() }
      : await res.json();
    if (generation !== sessionGeneration) throw new AuthRequiredError();
    return data;
  }, init?.signal);
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
function buildQuery(params: any): string {
  const parts: string[] = [];
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== null && value !== '') {
      parts.push(`${encodeURIComponent(key)}=${encodeURIComponent(String(value))}`);
    }
  }
  return parts.length > 0 ? `?${parts.join('&')}` : '';
}

// --- Scans ---

export async function getScans(params: ScanFilterParams = {}, signal?: AbortSignal): Promise<ScanListResponse> {
  const query = buildQuery(params);
  return fetchJson<ScanListResponse>('/scans' + query, signal ? { signal } : undefined);
}

export async function getScan(scanId: string): Promise<ScanDetailResponse> {
  return fetchJson<ScanDetailResponse>(`/scans/${scanId}`);
}

export async function getScanPoints(scanId: string): Promise<ScanPointsResponse> {
  return fetchJson<ScanPointsResponse>(`/scans/${scanId}/points`);
}

// --- Spectra ---

export async function getAverageSpectrum(
  scanId: string,
  params: SpectrumParams = {},
): Promise<SpectrumResponse> {
  const query = buildQuery(params);
  return fetchJson<SpectrumResponse>(`/spectra/${scanId}/average${query}`);
}

/**
 * Authenticated fetch of a single point's spectrum. Calls
 * `ensureAuthenticated()` so callers can branch on AuthRequiredError vs
 * ApiError (same contract as `getMapLayers` / `getMapData`); without the
 * gate, raw-cookie fetches collapsed every auth failure into a generic
 * "Failed to load point spectrum" red banner (issue #17).
 *
 * Caller-facing failure modes:
 *   - AuthRequiredError → render "Log in to view spectrum" placeholder.
 *   - ApiError          → render "Failed to load spectrum" placeholder.
 */
export async function getPointSpectrum(
  scanId: string,
  idx: number,
  params: SpectrumParams = {},
): Promise<SpectrumResponse> {
  const generation = sessionGeneration;
  await ensureAuthenticated(generation);
  if (generation !== sessionGeneration) throw new AuthRequiredError();
  const query = buildQuery(params);
  return fetchJson<SpectrumResponse>(`/spectra/${scanId}/point/${idx}${query}`, undefined, generation);
}

export async function postSubsetAverage(
  scanId: string,
  body: SubsetRequest,
): Promise<SpectrumResponse> {
  return fetchJson<SpectrumResponse>(`/spectra/${scanId}/subset`, {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

// --- Spectra: anomalous pixel annotation ---

/**
 * Client-side cache of the static anomalous pixel list, keyed by region. The endpoint
 * serves a fixed asset that never changes at runtime, so we fetch once per
 * region view and reuse. The cache holds the in-flight promise so concurrent
 * callers for the same region share a single request.
 */
const anomalousPixelCache = new Map<string, Promise<AnomalousPixelsResponse>>();

/**
 * Fetch the anomalous pixels (Jakubek et al. 2025, Supplemental Tables S3 and S4)
 * in the requested region, with served positions and supplemental table identifiers.
 */
export async function getAnomalousPixels(region: string): Promise<AnomalousPixelsResponse> {
  const cached = anomalousPixelCache.get(region);
  if (cached) return cached;
  const req = fetchJson<AnomalousPixelsResponse>(`/spectra/anomalous-pixels${buildQuery({ region })}`);
  anomalousPixelCache.set(region, req);
  // Drop a rejected promise so a transient failure can be retried.
  req.catch(() => anomalousPixelCache.delete(region));
  return req;
}

// --- Processing ---

export async function postBaseline(body: BaselineRequest): Promise<BaselineResponse> {
  return fetchJson<BaselineResponse>('/process/baseline', {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

export async function postFit(body: FitRequest): Promise<FitResponse> {
  return fetchJson<FitResponse>('/process/fit', {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

export async function getStoredBands(scanId: string, pointIndex: number): Promise<StoredBandsResponse> {
  return fetchJson<StoredBandsResponse>(
    `/scans/${encodeURIComponent(scanId)}/points/${pointIndex}/stored-bands`,
  );
}

// --- Config ---

export async function getConfig(): Promise<ConfigResponse> {
  return fetchJson<ConfigResponse>('/config');
}

// --- Health ---

export async function getHealth(): Promise<HealthResponse> {
  return fetchJson<HealthResponse>('/health');
}

// --- PDS ---

export async function getPdsAvailableSols(): Promise<PdsAvailableResponse> {
  // Catalog endpoint returns {available_sols: [{sol}], total_available, already_ingested}
  // Map to the frontend PdsAvailableResponse shape
  const raw = await fetchJson<Record<string, unknown>>('/pds/catalog');
  const availSols = (raw.available_sols as Array<{ sol: number }>) ?? [];
  return {
    schema_version: (raw.schema_version as string) ?? '1.0.0',
    sols: availSols.map((s) => ({ sol: s.sol, n_scans: 0, data_volume_mb: null, pds_url: '' })),
    total: (raw.total_available as number) ?? availSols.length,
    already_ingested: (raw.already_ingested as number[]) ?? [],
  };
}

export async function postPdsDownload(body: PdsDownloadRequest): Promise<PdsDownloadResponse> {
  return fetchJson<PdsDownloadResponse>('/pds/download', {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

// --- Processing: Despike ---

export async function postDespike(body: DespikeRequest): Promise<DespikeResponse> {
  return fetchJson<DespikeResponse>('/process/despike', {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

// --- Processing: Background ---

export async function postBackground(body: BackgroundRequest): Promise<BackgroundResponse> {
  return fetchJson<BackgroundResponse>('/process/background', {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

// --- Config: Access Mode ---

export async function getAccessMode(): Promise<AccessModeResponse> {
  return fetchJson<AccessModeResponse>('/config/access-mode');
}

// --- Images: ACI ---

/**
 * @deprecated Use `fetchAciImage()` — `getAciImageUrl()` returns a raw URL
 * intended for `<img src>` consumption, but browser-native image fetches do
 * NOT attach `Authorization: Bearer` headers, so the request lands at the
 * SHERLOC backend anonymous and `phase-platform-auth` returns 401 under
 * Auth0 Bearer-token mode. Kept for any external
 * caller not migrated yet; remove once all call sites use `fetchAciImage`.
 */
export function getAciImageUrl(scanId: string, colorized = false): string {
  const params = new URLSearchParams();
  if (colorized) params.set('colorized', 'true');
  params.set('_v', '4'); // cache-bust: serve base ACI not angle-range overlay
  return `${API_BASE}/images/${scanId}/aci?${params.toString()}`;
}

export interface AciFetchOpts {
  colorized?: boolean;
  enhanced?: boolean;
  upscale?: number;
}

/**
 * Authenticated fetch of an ACI image. Returns a decoded HTMLImageElement
 * suitable for canvas rendering. The blob URL backing the image is revoked
 * after onload; the HTMLImageElement retains its decoded bitmap.
 *
 * Throws:
 *   - AuthRequiredError if no authenticated session (no network request made).
 *   - ApiError on backend non-2xx response.
 *
 * Caller-facing failure modes:
 *   - AuthRequiredError → render "Log in to view ACI" placeholder.
 *   - ApiError → render "Failed to load ACI image" placeholder.
 */
export async function fetchAciImage(
  scanId: string,
  opts: AciFetchOpts = {},
): Promise<HTMLImageElement> {
  const generation = sessionGeneration;
  await ensureAuthenticated(generation);
  if (generation !== sessionGeneration) throw new AuthRequiredError();
  const params = new URLSearchParams();
  if (opts.colorized) params.set('colorized', 'true');
  if (opts.enhanced) params.set('enhanced', 'true');
  if (opts.upscale && opts.upscale > 1) params.set('upscale', String(opts.upscale));
  params.set('_v', '4');
  const url = `${API_BASE}/images/${encodeURIComponent(scanId)}/aci?${params.toString()}`;

  return withSessionRequest(generation, async (headers, signal) => {
    const res = await fetch(url, { headers, signal });
    if (generation !== sessionGeneration) throw new AuthRequiredError();
    if (!res.ok) {
      invalidateSessionOnAuthFailure(res);
      throw new ApiError(res.status, `HTTP ${res.status}`);
    }
    const blob = await res.blob();
    if (generation !== sessionGeneration) throw new AuthRequiredError();
    const blobUrl = URL.createObjectURL(blob);
    try {
      const img = new Image();
      await new Promise<void>((resolve, reject) => {
        img.onload = () => resolve();
        img.onerror = () => reject(new Error('Image decode failed'));
        img.src = blobUrl;
      });
      if (generation !== sessionGeneration) throw new AuthRequiredError();
      return img;
    } finally {
      URL.revokeObjectURL(blobUrl);
    }
  });
}

// --- Map: layers ---

/**
 * Map-layers response from `/api/map/layers/{scan_id}`. The backend route
 * lives in `routes/map.py`; this interface captures the fields consumed
 * by `MapMode.svelte` (point_set, base_images, available_layers,
 * coordinate_source). Unknown fields pass through as the raw shape; the
 * call site narrows as needed.
 */
export interface MapLayersResponse {
  coordinate_source?: string;
  point_set?: {
    points: DisplayPoint[];
    voronoi: VoronoiGeometry | null;
  };
  // Point set resolved against the colorized ACI variant (issue #8), present
  // only when a colorized ACI exists. MapMode passes it to MapCanvas, which
  // selects it while the colorized base image is active so the overlay stays
  // registered on the cropped colorized image.
  point_set_colorized?: {
    points: DisplayPoint[];
    voronoi: VoronoiGeometry | null;
  } | null;
  base_images?: Array<{ type: string; url: string }>;
  available_layers?: Record<string, Record<string, { n_detections: number; classes: string[] }>>;
  // Future fields tolerated.
  [key: string]: unknown;
}

/**
 * Authenticated fetch of map-layer metadata for a scan. Replaces the raw
 * `fetch('/api/map/layers/...')` pattern in `MapMode.svelte` which bypassed
 * the auth-attaching wrapper and produced 401s under Auth0 Bearer-token mode.
 *
 * Throws AuthRequiredError or ApiError per the same contract as `fetchAciImage`.
 */
export async function getMapLayers(scanId: string): Promise<MapLayersResponse> {
  const generation = sessionGeneration;
  await ensureAuthenticated(generation);
  if (generation !== sessionGeneration) throw new AuthRequiredError();
  return fetchJson<MapLayersResponse>(`/map/layers/${encodeURIComponent(scanId)}`, undefined, generation);
}

/**
 * Single point in a map-data response (per-domain or per-class SNR / center / etc.).
 * Loose enough to absorb future fields without breaking callers.
 */
export interface MapDataPoint {
  index: number;
  value: number | null;
  status: string;
  assignment?: string | null;
  center_cm1?: number | null;
  center_nm?: number | null;
}

export interface MapDataResponse {
  points: MapDataPoint[];
  [key: string]: unknown;
}

/**
 * Authenticated fetch of per-domain or per-class map layer data. Used by
 * `MapMode.svelte loadLayerData()` to populate the canvas overlay values
 * after the user picks a display mode. Replaces a raw `fetch()` that
 * skipped Bearer auth.
 */
export async function getMapData(
  scanId: string,
  domain: string,
  valueType: string,
  classId?: string,
): Promise<MapDataResponse> {
  const generation = sessionGeneration;
  await ensureAuthenticated(generation);
  if (generation !== sessionGeneration) throw new AuthRequiredError();
  const params = new URLSearchParams();
  params.set('domain', domain);
  params.set('value_type', valueType);
  if (classId) params.set('class_id', classId);
  return fetchJson<MapDataResponse>(
    `/map/data/${encodeURIComponent(scanId)}?${params.toString()}`, undefined, generation,
  );
}

export interface MapFitResponse {
  job_id: string;
  n_points: number;
  ws_url: string;
  [key: string]: unknown;
}

/**
 * Authenticated POST to start a SHERLOC fit job for one or more domains
 * on a scan. Returns the job descriptor that the caller uses to open the
 * fit-progress WebSocket. Replaces a raw `fetch()` POST that skipped
 * Bearer auth.
 */
export async function startMapFit(
  scanId: string,
  domains: string[],
): Promise<MapFitResponse> {
  const generation = sessionGeneration;
  await ensureAuthenticated(generation);
  if (generation !== sessionGeneration) throw new AuthRequiredError();
  return fetchJson<MapFitResponse>(`/map/fit`, {
    method: 'POST',
    body: JSON.stringify({ scan_id: scanId, domains }),
  }, generation);
}

/**
 * Authenticated read of a map fit job's status — the REST fallback used
 * when the fit WebSocket is unavailable. Carries the same liveness signals
 * as the WS heartbeat frame (status incl. `queued`, fitted/total, queue
 * position, stall flag) so a client without a socket still knows whether a
 * silent job is waiting its turn or genuinely slow (issue #6).
 */
export async function getMapJobStatus(jobId: string): Promise<MapJobStatus> {
  const generation = sessionGeneration;
  await ensureAuthenticated(generation);
  if (generation !== sessionGeneration) throw new AuthRequiredError();
  return fetchJson<MapJobStatus>(`/map/jobs/${encodeURIComponent(jobId)}`, undefined, generation);
}

/**
 * Per-point fit results the server still holds for a job.
 *
 * Recovery path after a dropped fit stream: map fitting streams results
 * and never writes them to `fitted_peaks`, so a point missed while the
 * socket was down cannot be recovered by reloading the map from the
 * database — that returns an earlier pipeline run's peaks (issue #6).
 */
export async function getMapJobResults(jobId: string): Promise<MapJobResults> {
  const generation = sessionGeneration;
  await ensureAuthenticated(generation);
  if (generation !== sessionGeneration) throw new AuthRequiredError();
  return fetchJson<MapJobResults>(`/map/jobs/${encodeURIComponent(jobId)}/results`, undefined, generation);
}

export interface JobStatus {
  job_id: string;
  status: string;
  [key: string]: unknown;
}

/**
 * Authenticated fetch of job status. Replaces the raw `fetch()` in
 * `lib/websocket.ts` which produced 401s under Auth0 Bearer-token mode.
 */
export async function getJobStatus(jobId: string): Promise<JobStatus> {
  const generation = sessionGeneration;
  await ensureAuthenticated(generation);
  if (generation !== sessionGeneration) throw new AuthRequiredError();
  return fetchJson<JobStatus>(`/jobs/${encodeURIComponent(jobId)}`, undefined, generation);
}

/**
 * Authenticated POST to fetch the average spectrum for a subset of points.
 * Replaces the raw `fetch()` in `MapSpectrumPanel.svelte`.
 *
 * Caller passes the request body shape as-is; backend Pydantic model
 * validates. Loose typing here lets the caller migrate without forcing
 * a TS-level body schema change.
 */
export async function postSpectraSubset<T = unknown>(
  scanId: string,
  body: unknown,
): Promise<T> {
  const generation = sessionGeneration;
  await ensureAuthenticated(generation);
  if (generation !== sessionGeneration) throw new AuthRequiredError();
  return fetchJson<T>(`/spectra/${encodeURIComponent(scanId)}/subset`, {
    method: 'POST',
    body: JSON.stringify(body),
  }, generation);
}

// Compare submits only selectors and recipes, including for proof and download.
async function comparisonRequest<T>(
  path: string, signal: AbortSignal, body?: object, responseType: 'json' | 'blob' = 'json',
): Promise<T> {
  const generation = sessionGeneration;
  await ensureAuthenticated(generation);
  signal.throwIfAborted();
  const init = body ? { method: 'POST', body: JSON.stringify(body), signal } : { signal };
  return fetchJson<T>('/compare/' + path, init, generation, responseType);
}

export function getComparisonScan(id: string, signal: AbortSignal) {
  return comparisonRequest<ComparisonScan>('scans/' + encodeURIComponent(id), signal);
}

export async function resolveComparisonRow(row: RowRequest, signal: AbortSignal) {
  if (row.source.kind==='reference') requireRelease(row.source.release_id);
  const resolved = await comparisonRequest<RowResult>('row', signal, row);
  if (row.source.kind==='reference') requireRelease(row.source.release_id);
  return resolved;
}

function checkReferenceReleases(body: ExportRequest) {
  for (const {request} of body.rows) {
    if (request.source.kind === 'reference') requireRelease(request.source.release_id);
  }
}

export async function proofComparison(body: ExportRequest, signal: AbortSignal) {
  checkReferenceReleases(body);
  return comparisonRequest<Proof>('export', signal, { ...body, mode: 'proof' });
}

// The end record must close the file, its directory must name exactly these entries, and the
// entries must fill the file one after the other, each with its bytes and a header of its own that
// states the same checksum and sizes.
async function holdsEntries(file: Blob, names: string[]) {
  if (file.size < 22) return false;
  const read = async (from: number, size: number) => new DataView(await file.slice(from, from + size).arrayBuffer());
  const nameAt = (view: DataView, at: number, size: number) =>
    new TextDecoder().decode(new Uint8Array(view.buffer).slice(at, at + size));
  const end = await read(file.size - 22, 22);
  const count = end.getUint16(10, true);
  const length = end.getUint32(12, true);
  const start = end.getUint32(16, true);
  if (end.getUint32(0, true) !== 0x06054b50 || start + length !== file.size - 22) return false;
  const directory = await read(start, length);
  const found: string[] = [];
  let at = 0;
  let next = 0;
  while (at + 46 <= length && directory.getUint32(at, true) === 0x02014b50) {
    const size = directory.getUint16(at + 28, true);
    const name = nameAt(directory, at + 46, size);
    if (directory.getUint32(at + 42, true) !== next || next + 30 + size > start) return false;
    const local = await read(next, 30 + size);
    if (local.getUint32(0, true) !== 0x04034b50 || local.getUint16(26, true) !== size
      || nameAt(local, 30, size) !== name || [20, 24].some(i => !directory.getUint32(at + i, true))
      || [0, 4, 8].some(i => local.getUint32(14 + i, true) !== directory.getUint32(at + 16 + i, true))) return false;
    next += 30 + size + local.getUint16(28, true) + directory.getUint32(at + 20, true);
    found.push(name);
    at += 46 + size + directory.getUint16(at + 30, true) + directory.getUint16(at + 32, true);
  }
  return at === length && next === start && found.length === count
    && JSON.stringify(found.sort()) === JSON.stringify([...names].sort());
}

export async function downloadComparison(body: ExportRequest, digest: string, signal: AbortSignal) {
  checkReferenceReleases(body);
  const reply = await comparisonRequest<{ status: number; length: string | null; blob: Blob }>(
    'export', signal, { ...body, mode: 'download', expected_proof_digest: digest }, 'blob',
  );
  const file = reply.blob;
  const names = ['spectra.csv', 'metadata.json', ...body.outputs.map(o => 'figure.' + o.format)];
  if (reply.status !== 200 || file.type.split(';')[0] !== 'application/zip'
    || (reply.length !== null && Number(reply.length) !== file.size)
    || !await holdsEntries(file, names)) {
    throw new ApiError(502,'incomplete_export','Incomplete comparison download.');
  }
  return file;
}

export function comparisonRelease(config: ConfigResponse | null) {
  const id = config?.reference_release_id;
  return config?.access_mode === 'internal' && config.tier === 'team'
    && config.capabilities?.comparison === true && config.capabilities.references
    && id && /^[a-f0-9]{64}$/.test(id) ? id : null;
}

function requireRelease(id: string) {
  if (!id || comparisonRelease(get(appConfig)) !== id) throw new ApiError(404,'disabled','Library unavailable.');
}

function eligibleReference(item: ComparisonReference, release: string) {
  const raman = item.modality === 'raman' && item.x_quantity === 'raman_shift' && item.x_unit === 'cm-1';
  const nm = item.modality === 'fluorescence' && item.x_quantity === 'wavelength' && item.x_unit === 'nm';
  return item.release_id === release && /^[a-f0-9]{64}$/.test(item.trace_revision_id)
    && item.rights_status === 'known' && item.evidence?.numeric_export === true
    && item.evidence.citation_export === true && item.evidence.saturated !== true
    && (item.column_role === 'measurement' || item.column_role === 'source_mean')
    && item.point_count > 0 && item.point_count <= 16384 && (raman || nm);
}

async function libraryRead<T>(release: string, path: string, signal: AbortSignal) {
  requireRelease(release);
  const generation = sessionGeneration;
  await ensureAuthenticated(generation);
  signal.throwIfAborted();
  requireRelease(release);
  const response = await fetchJson<T>('/references'+path,{ signal },generation);
  signal.throwIfAborted();
  requireRelease(release);
  return response;
}

// One search reads at most this many pages without a permitted result.
const EMPTY_PAGES = 20;

export async function searchComparisonReferences(query: ReferenceQuery, signal: AbortSignal): Promise<ReferencePage> {
  let cursor = query.cursor;
  const seen = new Set<string>();
  // The bounded catalog page can be empty after the permission check.
  for (let read = 1; ; read++) {
    if (cursor) seen.add(cursor);
    const path = buildQuery({ ...query, comparison:1, cursor });
    const page = await libraryRead<ReferencePage>(query.release_id,path,signal);
    if (page.items.some(r => r.modality !== query.modality || !eligibleReference(r,query.release_id))
        || (page.next_cursor && seen.has(page.next_cursor))) {
      throw new ApiError(409,'changed','Reference release unavailable.');
    }
    if (page.items.length || !page.next_cursor || read === EMPTY_PAGES) return page;
    cursor = page.next_cursor;
  }
}

export async function getComparisonReference(release: string, id: string, signal: AbortSignal): Promise<NativeReference> {
  if (!/^[a-f0-9]{64}$/.test(id)) throw new ApiError(404,'unavailable','Reference trace unavailable.');
  const path = '/' + id + buildQuery({release_id:release,comparison:1});
  const result = await libraryRead<NativeReference>(release,path,signal);
  if (!eligibleReference(result,release) || result.trace_revision_id !== id ||
    ![result.x,result.y].every(v => Array.isArray(v) && v.length === result.point_count && v.every(Number.isFinite))) {
    throw new ApiError(409,'changed','Reference trace unavailable.');
  }
  return result;
}
