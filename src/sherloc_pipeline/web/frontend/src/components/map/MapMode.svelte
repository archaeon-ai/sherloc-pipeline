<script lang="ts">
  import { onMount, onDestroy } from 'svelte';
  import { get } from 'svelte/store';
  import { comparisonHref, mapSelection } from '../../lib/compareLink';
  import { accessMode, navigate, comparisonEnabled, comparisonLaunch } from '../../lib/stores';
  import MapCanvas from './MapCanvas.svelte';
  import HydrationDetails from './HydrationDetails.svelte';
  import { hydrationValue } from '../../lib/mapHydration';
  import FitControls from './FitControls.svelte';
  import MapControls from './MapControls.svelte';
  import MapProgressPanel from './MapProgressPanel.svelte';
  import ClassificationEditor from './ClassificationEditor.svelte';
  import MapSpectrumPanel from './MapSpectrumPanel.svelte';
  import { MapWebSocket } from '../../lib/mapWebSocket';
  import { classLabel, classUnit, defaultCenters, matchRule } from '../../lib/classRules';
  import { DOMAIN_CLASSES } from '../../lib/mapClasses';
  import {
    MapProgressTracker,
    MapJobPoller,
    isTerminalJobStatus,
    jobLivenessNote,
    selectMissedResults,
  } from '../../lib/mapProgress';
  import type { MapJobLiveness } from '../../lib/mapProgress';
  import {
    mapPointSet,
    mapLayers,
    mapFitJob,
    mapLogEntries,
    mapDisplayMode,
    mapGeometryMode,
    mapOverlayOpacity,
    mapShowPointPositions,
    mapSavedTransform,
    mapFittedResultsCache,
    mapActiveProfile,
    mapScanId,
    resetMapState,
  } from '../../lib/stores/mapStore';
  import type {
    PointSet,
    ScalarLayer,
    LayerValue,
    WSPeakResult,
    WSPointFitted,
    ClassificationRule,
    ClassificationProfile,
  } from '../../lib/types/map';
  import {
    AuthRequiredError,
    fetchAciImage,
    getMapData,
    getMapJobResults,
    getMapJobStatus,
    getMapLayers,
    getScan,
    startMapFit,
  } from '../../lib/api';

  export let scanId: string;

  let mapCanvas: MapCanvas;
  let ws: MapWebSocket | null = null;
  let aciImage: HTMLImageElement | null = null;
  let colorizedAciImage: HTMLImageElement | null = null;
  let mapLoadGeneration = 0; // stale-load guard for rapid scan switches
  let destroyed = false;
  let mapAuthRequired = false;
  let aciLoading = false;
  let brightness = 1.0;
  let contrast = 1.0;
  let showClassEditor = false;
  let scanLabel = '';
  let loadError = '';

  // Deferred layer loading: store available_layers metadata from initial fetch,
  // but only load actual scalar values when the user selects a display mode.
  let availableLayers: Record<string, Record<string, { n_detections: number; classes: string[] }>> | null = null;
  let layerDataLoaded = false;

  // --- Layer ownership model (spec §2.1) ---
  type LayerSource = 'init' | 'live_fit' | 'profile';
  let layerSource: LayerSource = 'init';
  let sourceGeneration = 0;

  // --- Fitting result caches (synced with stores for persistence) ---
  let fittedResultsCache: WSPointFitted[] = [];
  let pendingBuffer: WSPointFitted[] = [];
  let flushScheduled = false;
  let pointIndexMap: Map<number, number> = new Map();

  // --- Active classification profile (synced with store) ---
  let activeProfile: ClassificationProfile | null = null;

  // Sync local vars from stores on init
  function restoreFromStores(): void {
    fittedResultsCache = [...$mapFittedResultsCache];
    activeProfile = $mapActiveProfile;
  }

  // Persist local vars to stores (called after mutations)
  function persistToStores(): void {
    mapFittedResultsCache.set(fittedResultsCache);
    mapActiveProfile.set(activeProfile);
  }

  // --- Inline spectrum viewer state ---
  let spectrumMode: 'empty' | 'class_average' | 'single_point' = 'empty';
  let spectrumClassInfo: { domain: string; class_id: string; label: string } | null = null;
  let spectrumPointIndex: number | null = null;

  // Store subscriptions
  let pointSet: PointSet | null = null;
  $: if ($comparisonEnabled) {
    const point = pointSet?.points.some(p => p.index === spectrumPointIndex)
      ? spectrumPointIndex : null;
    comparisonLaunch.set({
      page: 'map', scanId, busy: false, href: comparisonHref(mapSelection(scanId, spectrumMode, point)),
    });
  }
  // Colorized-variant point set (issue #8), mirroring colorizedAciImage's
  // lifecycle: fetched alongside it in the layers fetch and cleared on each
  // scan load. MapCanvas selects it while the colorized image is active so
  // the overlay stays registered on the cropped colorized ACI.
  let pointSetColorized: PointSet | null = null;
  let layers: ScalarLayer[] = [];

  const unsubPointSet = mapPointSet.subscribe((v) => (pointSet = v));
  const unsubLayers = mapLayers.subscribe((v) => (layers = v));

  // Watch display mode changes: load layer data on first non-default selection
  // Also drives inline spectrum viewer
  let unsubDisplayMode = () => {};
  onMount(() => {
    // Svelte subscriptions emit their current value synchronously. Defer this
    // one until the component is fully initialized for a retained class selection.
    unsubDisplayMode = mapDisplayMode.subscribe((mode) => {
      // Deferred DB layer loading (only when layerSource is 'init')
      if (availableLayers && !layerDataLoaded && layerSource === 'init' && mode.type !== 'all_domains') {
        layerDataLoaded = true;
        loadLayerData(availableLayers);
      }

      // Drive spectrum viewer panel
      if (mode.type === 'class' && 'class_id' in mode) {
        const label = layers.find((l) => l.domain === mode.domain && l.class_id === mode.class_id)?.label
          ?? classLabel(mode.class_id);
        spectrumClassInfo = { domain: mode.domain, class_id: mode.class_id, label };
        spectrumMode = 'class_average';
        spectrumPointIndex = null;
      } else {
        spectrumClassInfo = null;
        if (spectrumMode === 'class_average') {
          spectrumMode = 'empty';
        }
        // Keep single_point mode if user clicked a point
      }
    });
  });

  onMount(async () => {
    const isReturning = $mapScanId === scanId && $mapPointSet !== null;

    if (!isReturning) {
      resetMapState();
      mapScanId.set(scanId);
    } else {
      // Restore local state from stores
      restoreFromStores();
      // Rebuild pointIndexMap from existing pointSet
      if ($mapPointSet) {
        pointIndexMap = new Map($mapPointSet.points.map((p, i) => [p.index, i]));
      }
      // Restore layerDataLoaded if layers have values
      if ($mapLayers.some((l) => l.values.length > 0)) {
        layerDataLoaded = true;
      }
    }

    // Authenticated ACI image fetch.
    // Stale-load guard via mapLoadGeneration; rapid scan switches discard
    // older decoded images before they reach `aciImage`.
    // Clear prior-scan refs BEFORE awaiting the new fetch so MapCanvas
    // doesn't keep rendering scan-A's image while scan-B is loading or
    // auth-error-stating.
    aciImage = null;
    colorizedAciImage = null;
    pointSetColorized = null;
    const gen = ++mapLoadGeneration;
    mapAuthRequired = false;
    aciLoading = true;
    try {
      const img = await fetchAciImage(scanId, {});
      if (gen === mapLoadGeneration) aciImage = img;
    } catch (e) {
      if (gen !== mapLoadGeneration) return;
      if (e instanceof AuthRequiredError) {
        mapAuthRequired = true;
        loadError = '';
        aciLoading = false;
        return;
      }
      // Non-auth fetch error: surface as load error but allow map-layers
      // metadata fetch below to proceed (it may have its own success path).
      console.error('Failed to fetch ACI image:', e);
      loadError = 'Failed to load ACI image';
    } finally {
      if (gen === mapLoadGeneration) aciLoading = false;
    }

    if (gen !== mapLoadGeneration) return;

    // Fetch scan info for label. Auth-attaching via getScan() helper —
    // raw `fetch('/api/scans/...')` would skip Bearer and 401 under Auth0.
    try {
      const data = await getScan(scanId);
      if (gen !== mapLoadGeneration) return;
      const scan = data.scan;
      scanLabel = `${scan.target ?? 'Unknown'} Sol ${scan.sol_number} ${scan.scan_name}`;
    } catch {
      // non-critical (incl. AuthRequiredError — the auth-required state is
      // already surfaced via the ACI fetch failure above)
    }

    if (gen !== mapLoadGeneration) return;

    // Skip layer fetch on return — stores already have everything
    if (isReturning) return;

    // Fetch available map layers (authenticated via getMapLayers wrapper).
    try {
      const data = await getMapLayers(scanId);
      if (gen !== mapLoadGeneration) return; // stale (scan switched mid-flight)
      // Always accept geometry (source-agnostic)
      mapPointSet.set({
        scan_id: scanId,
        source: 'sherloc',
        coordinate_source: data.coordinate_source ?? 'aci_pixel',
        points: data.point_set?.points ?? [],
        voronoi: data.point_set?.voronoi ?? null,
      });
      // Colorized point set (issue #8): aligned to the cropped colorized ACI.
      // Set before the image fetch so a slow/failed image fetch doesn't strand
      // the coords; MapCanvas only uses it once useColorized + colorizedAciImage
      // are both live.
      if (data.point_set_colorized) {
        pointSetColorized = {
          scan_id: scanId,
          source: 'sherloc',
          coordinate_source: data.coordinate_source ?? 'aci_pixel',
          points: data.point_set_colorized.points ?? [],
          voronoi: data.point_set_colorized.voronoi ?? null,
        };
      }
      const colorizedEntry = (data.base_images ?? []).find(
        (b) => b.type === 'aci_colorized',
      );
      if (colorizedEntry) {
        // Lazy-fetch colorized variant via authenticated path.
        try {
          const cimg = await fetchAciImage(scanId, { colorized: true });
          if (gen === mapLoadGeneration) colorizedAciImage = cimg;
        } catch (e) {
          // Colorized fetch failure is non-fatal; grayscale still works.
          if (!(e instanceof AuthRequiredError)) {
            console.warn('Colorized ACI fetch failed:', e);
          }
        }
      }
      // Only build layers from DB if layerSource is still 'init'
      // (user may have started fitting before this fetch returned)
      if (data.available_layers && layerSource === 'init') {
        availableLayers = data.available_layers;
        buildLayersFromAvailable(data.available_layers);
        // Do NOT auto-load layer data here — show clean ACI first.
        // Data loads on demand when user selects a display mode.
      }
    } catch (e) {
      if (gen !== mapLoadGeneration) return;
      if (e instanceof AuthRequiredError) {
        mapAuthRequired = true;
        loadError = '';
      } else if ((e as { status?: number })?.status === 404) {
        // No map data yet -- just show ACI
        loadError = '';
      } else {
        console.error('Failed to load map layers:', e);
        loadError = 'Failed to load map layers';
      }
    }
  });

  onDestroy(() => {
    comparisonLaunch.set(null);
    destroyed = true;
    mapLoadGeneration += 1;
    sourceGeneration += 1;
    pendingBuffer = [];
    ws?.close();
    stopFitPolling();
    // Persist local state to stores (don't reset — enables return)
    persistToStores();
    if (mapCanvas) {
      mapSavedTransform.set(mapCanvas.getTransform?.() ?? null);
    }
    unsubPointSet();
    unsubLayers();
    unsubDisplayMode();
  });

  // Domain sort order: minerals, organics, hydration, fluorescence last
  const DOMAIN_ORDER: Record<string, number> = {
    minerals: 0, organics: 1, hydration: 2, fluorescence: 3,
  };

  function layerCenter(domain: string, cls: string) {
    const rule = activeProfile?.rules.find((r) => r.domain === domain && r.class_id === cls);
    return rule?.center ?? defaultCenters.get(cls)?.center;
  }

  function buildLayersFromAvailable(
    available: Record<string, Record<string, { n_detections: number; classes: string[] }>>,
  ): void {
    // Build layers from DB-available classes only.
    const newLayers: ScalarLayer[] = [];
    let idx = 0;

    // Collect all (domain, class) pairs then sort
    const allEntries: { domain: string; cls: string }[] = [];
    for (const [_source, domains] of Object.entries(available)) {
      for (const [domain, info] of Object.entries(domains)) {
        for (const cls of info.classes) {
          if (cls === 'unidentified') continue; // skip unidentified
          allEntries.push({ domain, cls });
        }
      }
    }

    // Sort: by domain order, then by center within domain
    allEntries.sort((a, b) => {
      const da = DOMAIN_ORDER[a.domain] ?? 99;
      const db = DOMAIN_ORDER[b.domain] ?? 99;
      if (da !== db) return da - db;
      const ca = layerCenter(a.domain, a.cls) ?? 0;
      const cb = layerCenter(b.domain, b.cls) ?? 0;
      return ca - cb;
    });

    for (const entry of allEntries) {
      newLayers.push({
        id: `${entry.domain}:${entry.cls}:snr:${idx}`,
        point_set_id: scanId,
        label: classLabel(entry.cls, layerCenter(entry.domain, entry.cls)),
        domain: entry.domain,
        class_id: entry.cls,
        value_type: 'snr',
        values: [],
        colormap: { type: 'sequential', name: 'viridis', range: [0, 20] },
        opacity: 0.7,
        visible: true,
      });
      idx++;
    }

    // Add domain-level "all" layers
    const seenDomains = new Set(allEntries.map((e) => e.domain));
    for (const domain of seenDomains) {
      newLayers.push({
        id: `${domain}:all:snr:${idx}`,
        point_set_id: scanId,
        label: `All ${domain}`,
        domain,
        class_id: null,
        value_type: 'snr',
        values: [],
        colormap: { type: 'sequential', name: 'viridis', range: [0, 20] },
        opacity: 0.7,
        visible: false,
      });
      idx++;
    }

    mapLayers.set(newLayers);
  }

  async function loadLayerData(
    available: Record<string, Record<string, { n_detections: number; classes: string[] }>>,
  ): Promise<void> {
    const capturedGen = sourceGeneration;
    type ApiPoint = {
      index: number;
      value: number | null;
      status: string;
      assignment?: string | null;
      center_cm1?: number | null;
      center_nm?: number | null;
    };

    // Fetch data per class (not just per domain) so each class gets its own
    // values independent of which class has the highest SNR at a given point.
    for (const [_source, domains] of Object.entries(available)) {
      for (const [domain, info] of Object.entries(domains)) {
        if (info.n_detections === 0) continue;

        // Fetch domain-level "all" (no class_id filter — returns max SNR peak per point).
        // Auth-attaching via getMapData() — raw fetch skipped Bearer.
        try {
          const data = await getMapData(scanId, domain, 'snr');
          if (sourceGeneration !== capturedGen) return; // stale
          const apiPoints: ApiPoint[] = (data.points ?? []) as unknown as ApiPoint[];
          updateLayerValues(domain, null, apiPoints);
        } catch (e) {
          if (e instanceof AuthRequiredError) {
            // The auth-required state was surfaced earlier in onMount() via
            // mapAuthRequired; no separate UI hook needed here.
            return;
          }
          console.warn(`Failed to load domain data for ${domain}:`, e);
        }

        // Fetch per-class data
        for (const cls of info.classes) {
          if (sourceGeneration !== capturedGen) return; // stale
          try {
            const data = await getMapData(scanId, domain, 'snr', cls);
            if (sourceGeneration !== capturedGen) return; // stale
            const apiPoints: ApiPoint[] = (data.points ?? []) as unknown as ApiPoint[];
            updateLayerValues(domain, cls, apiPoints);
          } catch (e) {
            if (e instanceof AuthRequiredError) return;
            console.warn(`Failed to load class data for ${domain}/${cls}:`, e);
          }
        }
      }
    }
  }

  function updateLayerValues(
    domain: string,
    classId: string | null,
    apiPoints: Array<{ index: number; value: number | null; status: string; assignment?: string | null; center_cm1?: number | null; center_nm?: number | null }>,
  ): void {
    mapLayers.update((currentLayers) => {
      return currentLayers.map((layer) => {
        if (layer.domain !== domain) return layer;
        if (layer.class_id !== classId) return layer;

        const measuredValues = apiPoints
          .filter((p) => p.status === 'measured' && p.value != null)
          .map((p) => p.value as number);
        const vmin = measuredValues.length > 0 ? Math.min(...measuredValues) : 0;
        const vmax = measuredValues.length > 0 ? Math.max(...measuredValues) : 1;

        const values = apiPoints.map((p) => ({
          value: p.value,
          status: p.status as 'measured' | 'below_threshold' | 'missing' | 'masked',
          uncertainty: null,
          metadata: {
            assignment: p.assignment,
            center_cm1: p.center_cm1,
            center_nm: p.center_nm,
          },
        }));

        return {
          ...layer,
          values,
          colormap: { ...layer.colormap, range: [vmin, vmax] as [number, number] },
        };
      });
    });
  }

  // --- Layer initialization for live fitting (spec §3.1.1) ---

  function makeEmptyValue(): LayerValue {
    return { value: null, status: 'missing', uncertainty: null, metadata: {} };
  }

  function ensureFittingLayers(domains: string[]): void {
    if (!pointSet) return;
    const nPoints = pointSet.points.length;

    // Transition layer ownership to live_fit
    layerSource = 'live_fit';
    sourceGeneration++;
    layerDataLoaded = true; // block deferred DB fetch

    // Build point index map
    pointIndexMap = new Map(pointSet.points.map((p, i) => [p.index, i]));

    pendingBuffer = [];
    flushScheduled = false;

    // Build layers for requested domains, preserve others
    const existingNonFitted = layers.filter((l) => !domains.includes(l.domain));
    const newLayers: ScalarLayer[] = [...existingNonFitted];
    let idx = existingNonFitted.length;

    // Collect entries, sort, then build
    const entries: { domain: string; cls: string }[] = [];
    for (const domain of domains) {
      const classes = DOMAIN_CLASSES[domain] ?? [];
      for (const cls of classes) {
        entries.push({ domain, cls });
      }
    }
    entries.sort((a, b) => {
      const da = DOMAIN_ORDER[a.domain] ?? 99;
      const db = DOMAIN_ORDER[b.domain] ?? 99;
      if (da !== db) return da - db;
      const ca = layerCenter(a.domain, a.cls) ?? 0;
      const cb = layerCenter(b.domain, b.cls) ?? 0;
      return ca - cb;
    });

    for (const entry of entries) {
      newLayers.push({
        id: `${entry.domain}:${entry.cls}:snr:${idx}`,
        point_set_id: scanId,
        label: classLabel(entry.cls, layerCenter(entry.domain, entry.cls)),
        domain: entry.domain,
        class_id: entry.cls,
        value_type: 'snr',
        values: Array.from({ length: nPoints }, makeEmptyValue),
        colormap: { type: 'sequential', name: 'viridis', range: [0, 30] },
        opacity: 0.7,
        visible: true,
      });
      idx++;
    }

    // Add domain-level "all" layers
    for (const domain of domains) {
      newLayers.push({
        id: `${domain}:all:snr:${idx}`,
        point_set_id: scanId,
        label: `All ${domain}`,
        domain,
        class_id: null,
        value_type: 'snr',
        values: Array.from({ length: nPoints }, makeEmptyValue),
        colormap: { type: 'sequential', name: 'viridis', range: [0, 30] },
        opacity: 0.7,
        visible: false,
      });
      idx++;
    }

    mapLayers.set(newLayers);

    // Auto-switch display mode so results are visible
    if ($mapDisplayMode.type === 'all_domains') {
      mapDisplayMode.set({ type: 'domain', domain: domains[0] });
    }
  }

  // --- Profile-aware ingest (spec §3.1.2) ---

  function reclassifyWSResult(
    msg: WSPointFitted,
    rules: ClassificationRule[],
  ): WSPointFitted {
    const newResults: WSPointFitted['results'] = {};

    for (const [domain, domainResult] of Object.entries(msg.results)) {
      const domainRules = rules.filter((r) => r.domain === domain);
      const mineralOrganic = domain === 'minerals' || domain === 'organics';
      const reaches = (p: WSPeakResult) => {
        const threshold = domainRules.find((r) => r.class_id === p.assignment)?.snr_threshold ?? 3;
        // An SNR just below 3 is shown as 3.00. The server marks that band.
        return p.snr >= threshold && !(p.below_threshold && threshold >= 3);
      };
      const newPeaks = domainResult.peaks.map((peak) => {
        const center = peak.center_cm1 ?? peak.center_nm ?? 0;
        const matchingRule = matchRule(domain, center, domainRules);
        return { ...peak, assignment: matchingRule ? matchingRule.class_id : 'unidentified' };
      });

      // Recompute domain status (spec §3.3.4)
      const identified = newPeaks.filter((p) => {
        return p.assignment !== 'unidentified' && reaches(p);
      });
      const subThreshold = newPeaks.filter((p) => {
        return p.assignment !== 'unidentified' && !reaches(p);
      });

      let status: string;
      if (identified.length > 0) status = 'measured';
      else if (subThreshold.length > 0) status = 'below_threshold';
      else status = 'missing';

      // Keep the distinction between weak bands, no band, and missing coverage.
      if (domain === 'hydration' && domainResult.status !== 'measured') status = domainResult.status;
      // Without a retained band there is nothing to classify.
      if (mineralOrganic && !newPeaks.length) status = domainResult.status;
      newResults[domain] = {
        ...domainResult, status,
        peaks: mineralOrganic
          ? newPeaks.map((p) => ({ ...p, below_threshold: !reaches(p) }))
          : newPeaks,
      };
    }

    return { ...msg, results: newResults };
  }

  function ingestPointFitted(msg: WSPointFitted): void {
    // Cache raw message (immutable) — store persisted on destroy
    fittedResultsCache.push(msg);

    // Apply active profile if set
    const effective = activeProfile
      ? reclassifyWSResult(msg, activeProfile.rules)
      : msg;

    pendingBuffer.push(effective);

    // Schedule rAF-based flush
    if (!flushScheduled) {
      flushScheduled = true;
      requestAnimationFrame(flushPending);
    }
  }

  function flushPending(): void {
    flushScheduled = false;
    if (destroyed || pendingBuffer.length === 0) return;

    const batch = pendingBuffer;
    pendingBuffer = [];

    mapLayers.update((currentLayers) => {
      // Collect domains present in this batch
      const batchDomains = new Set<string>();
      for (const msg of batch) {
        for (const domain of Object.keys(msg.results)) {
          batchDomains.add(domain);
        }
      }

      return currentLayers.map((layer) => {
        if (!batchDomains.has(layer.domain)) return layer;

        // Clone values array
        const values = [...layer.values];

        for (const msg of batch) {
          const domainResult = msg.results[layer.domain];
          if (!domainResult) continue;

          const arrayIndex = pointIndexMap.get(msg.point_index);
          if (arrayIndex === undefined) continue;

          const isWeak = (p: WSPeakResult) =>
            (layer.domain === 'minerals' || layer.domain === 'organics')
            && (domainResult.status === 'below_threshold' || !!p.below_threshold);
          if (layer.domain === 'hydration') {
            values[arrayIndex] = hydrationValue(domainResult, layer.class_id);
          } else if (layer.class_id === null) {
            // Domain "all" layer: best SNR among identified peaks, those that reached the threshold first.
            // An unidentified band can make the point measured; it does not raise a weak identified one.
            const identifiedPeaks = domainResult.peaks.filter(
              (p) => p.assignment !== 'unidentified',
            );
            const strongPeaks = identifiedPeaks.filter((p) => !isWeak(p));
            const bestPeak = (strongPeaks.length ? strongPeaks : identifiedPeaks).reduce<typeof domainResult.peaks[0] | null>(
              (best, p) => (!best || p.snr > best.snr ? p : best),
              null,
            );
            values[arrayIndex] = {
              value: bestPeak ? bestPeak.snr : null,
              status: bestPeak && isWeak(bestPeak)
                ? 'below_threshold'
                : (domainResult.status as LayerValue['status']) || 'missing',
              uncertainty: null,
              metadata: bestPeak
                ? { assignment: bestPeak.assignment, center_cm1: bestPeak.center_cm1, center_nm: bestPeak.center_nm }
                : {},
            };
          } else {
            // Class-specific layer
            // Weak bands stay in the list. Prefer one that reached the threshold.
            const classPeaks = domainResult.peaks.filter((p) => p.assignment === layer.class_id);
            const peak = classPeaks.find((p) => !isWeak(p)) ?? classPeaks[0];
            if (peak) {
              const weak = isWeak(peak);
              values[arrayIndex] = {
                value: peak.snr,
                status: weak ? 'below_threshold' : 'measured',
                uncertainty: null,
                metadata: { assignment: peak.assignment, center_cm1: peak.center_cm1, center_nm: peak.center_nm },
              };
            } else if (domainResult.status === 'below_threshold') {
              values[arrayIndex] = {
                value: null,
                status: 'below_threshold',
                uncertainty: null,
                metadata: {},
              };
            }
            // else: leave as 'missing' (initial value)
          }
        }

        return { ...layer, values };
      });
    });
  }

  function recalcColormapRanges(): void {
    mapLayers.update((currentLayers) =>
      currentLayers.map((layer) => {
        const measured = layer.values.filter(
          (v) => v.status === 'measured' && v.value != null,
        );
        if (measured.length === 0) return layer;
        const vals = measured.map((v) => v.value as number);
        const vmin = Math.min(...vals);
        const vmax = Math.max(...vals);
        return {
          ...layer,
          colormap: { ...layer.colormap, range: [vmin, Math.max(vmax, vmin + 1)] as [number, number] },
        };
      }),
    );
  }

  function buildLayersFromProfile(rules: ClassificationRule[]): void {
    if (!pointSet) return;
    const nPoints = pointSet.points.length;
    const enabledRules = rules.filter((r) => !r.disabled);

    const newLayers: ScalarLayer[] = [];
    let idx = 0;

    // Group by domain, sort
    const entries = [...enabledRules].sort((a, b) => {
      const da = DOMAIN_ORDER[a.domain] ?? 99;
      const db = DOMAIN_ORDER[b.domain] ?? 99;
      if (da !== db) return da - db;
      return a.center - b.center;
    });

    for (const rule of entries) {
      newLayers.push({
        id: `${rule.domain}:${rule.class_id}:snr:${idx}`,
        point_set_id: scanId,
        label: classLabel(rule.class_id, rule.center, classUnit(rule.domain)),
        domain: rule.domain,
        class_id: rule.class_id,
        value_type: 'snr',
        values: Array.from({ length: nPoints }, makeEmptyValue),
        colormap: { type: 'sequential', name: 'viridis', range: [0, 30] },
        opacity: 0.7,
        visible: true,
      });
      idx++;
    }

    // Add domain-level "all" layers
    const seenDomains = new Set(enabledRules.map((r) => r.domain));
    for (const domain of seenDomains) {
      newLayers.push({
        id: `${domain}:all:snr:${idx}`,
        point_set_id: scanId,
        label: `All ${domain}`,
        domain,
        class_id: null,
        value_type: 'snr',
        values: Array.from({ length: nPoints }, makeEmptyValue),
        colormap: { type: 'sequential', name: 'viridis', range: [0, 30] },
        opacity: 0.7,
        visible: false,
      });
      idx++;
    }

    mapLayers.set(newLayers);
  }

  function handleProfileApply(e: CustomEvent<{ profile: ClassificationProfile }>) {
    const { profile } = e.detail;
    if (fittedResultsCache.length === 0) return;

    activeProfile = profile;
    layerSource = 'profile';
    sourceGeneration++;

    // Build layers from profile rules
    buildLayersFromProfile(profile.rules);

    // Re-ingest all cached results through the profile
    for (const msg of fittedResultsCache) {
      const effective = reclassifyWSResult(msg, profile.rules);
      pendingBuffer.push(effective);
    }
    flushPending();
    recalcColormapRanges();
  }

  // Last liveness-derived log line, so a repeating condition (queued,
  // stalled) is reported once instead of on every heartbeat / poll.
  let lastHeartbeatNote = '';

  // Reconciles the per-point stream against the server's own fitted count
  // (see mapProgress.ts) — a client connecting mid-job receives both.
  const fitProgress = new MapProgressTracker();

  // REST fallback, started only if the fit WebSocket drops before the job
  // reaches a terminal state.
  let fitPoller: MapJobPoller | null = null;

  function noteLiveness(msg: MapJobLiveness): void {
    const note = jobLivenessNote(msg);
    if (note && note !== lastHeartbeatNote) {
      lastHeartbeatNote = note;
      mapLogEntries.update((logs) => [...logs.slice(-499), note]);
    }
  }

  /** Apply a liveness payload (WS heartbeat or REST poll) to the job store. */
  function applyLiveness(msg: MapJobLiveness): void {
    if (destroyed) return;
    const status = msg.status;
    if (status === 'queued' || status === 'running') {
      fitProgress.noteServerCount(msg.fitted);
      mapFitJob.update((j) =>
        j
          ? {
              ...j,
              status,
              fitted: fitProgress.fitted,
              total: msg.total || j.total,
            }
          : j,
      );
    }
    noteLiveness(msg);
  }

  function stopFitPolling(): void {
    fitPoller?.stop();
    fitPoller = null;
  }

  function logFit(line: string): void {
    if (destroyed) return;
    mapLogEntries.update((logs) => [...logs.slice(-499), line]);
  }

  /**
   * Said when the server reports a stopped job whose fitting thread had
   * not finished winding down.
   *
   * The thread notices a cancel between points and finishes the one it is
   * on, so the results read at that moment can be one point short. Both
   * terminal channels — the socket's acknowledgement and the REST poll —
   * wait for it, and both give up eventually; this is what they say when
   * they do, because a quietly incomplete map reads as a measured one.
   */
  const RESULTS_NOT_SETTLED_NOTE =
    'The fit had not finished winding down when its results were read — the point it was working on may be missing from the map.';

  /**
   * Fetch and ingest the per-point results this client missed.
   *
   * Fitting streams its results and never writes them to `fitted_peaks`,
   * so a frame lost to a dropped socket exists only in the server's
   * retention store. Reloading the map from `/api/map/layers` instead —
   * which is what this used to do — showed whatever peaks an *earlier*
   * pipeline run had written, and replaced the live results this client
   * had already received with them.
   *
   * Points already seen are skipped by identity, so this is safe to call
   * whenever the client suspects a gap: on any terminal status, whether
   * observed on the socket or by polling, and when a resumed socket
   * delivered fewer points than the server fitted (the replay buffer is
   * bounded and can wrap).
   */
  async function recoverMissedResults(jobId: string): Promise<void> {
    if (destroyed || !jobId) return;
    try {
      const data = await getMapJobResults(jobId);
      if (destroyed) return;
      // A newer fit may have taken ownership of the layers while this
      // request was in flight; its points are not this job's to write.
      if (get(mapFitJob)?.jobId !== jobId) return;
      const missed = selectMissedResults(data.points, fitProgress);
      for (const pt of missed) {
        ingestPointFitted({ type: 'point_fitted', seq: -1, ...pt });
      }
      const recovered = missed.length;
      if (recovered > 0) {
        flushPending();
        recalcColormapRanges();
        mapFitJob.update((j) => (j ? { ...j, fitted: fitProgress.fitted } : j));
        logFit(
          `Recovered ${recovered} result${recovered === 1 ? '' : 's'} the fit stream did not deliver.`,
        );
      }
      if (data.truncated) {
        logFit(
          'The server could not retain every point of this fit — the map may be incomplete. Re-run the fit to fill it in.',
        );
      }
    } catch (err) {
      if (destroyed) return;
      // Say so rather than quietly reloading the database view, which
      // would look like recovery while showing a different run's peaks.
      console.warn('Map fit result recovery failed:', err);
      logFit(
        'Could not recover the results the fit stream did not deliver — the server no longer holds them. Re-run the fit to see the full map.',
      );
    }
  }

  /**
   * Settle a job that has just reached a terminal status on the socket.
   *
   * Every terminal status recovers, not only "complete". A cancel closes
   * the socket as soon as it is acknowledged, so any per-point frame that
   * had not been forwarded by then is never sent; a failure can land the
   * same way when a reconnect has already outrun the bounded replay
   * buffer. Those points were fitted before the job stopped — they are
   * real measurements the server still retains, and dropping them leaves
   * blank map points that look unmeasured.
   *
   * `expectedPoints` is the server's own count of what the job produced,
   * which only the completion frame carries. When this client already
   * holds that many there is nothing missing, so no request is made.
   */
  function settleTerminalFit(jobId: string, expectedPoints?: number): void {
    flushPending();
    recalcColormapRanges();
    if (expectedPoints !== undefined && fitProgress.pointsReceived >= expectedPoints) {
      return;
    }
    void recoverMissedResults(jobId);
  }

  /**
   * Fall back to REST polling when the fit WebSocket closes on a job that
   * has not finished and cannot be re-established. Without this the
   * progress panel simply froze — the symptom issue #6 is about — because
   * nothing else reports server-side state. Per-point results stop
   * streaming, so the ones missed are fetched from the server's retention
   * store once the job reaches a terminal status.
   */
  function startFitPolling(jobId: string, disconnected = true): void {
    if (!jobId || fitPoller) return;
    if (disconnected) logFit('Fit stream disconnected — falling back to status polling.');
    fitPoller = new MapJobPoller(jobId, getMapJobStatus, {
      onStatus: (s) => applyLiveness(s),
      onTerminal: (s) => {
        fitPoller = null;
        mapFitJob.update((j) =>
          j
            ? {
                ...j,
                status: s.status as typeof j.status,
                fitted: Math.max(j.fitted, s.fitted ?? 0),
              }
            : j,
        );
        // Partial results from a cancelled or failed job are still valid
        // measurements, so recover on every terminal status, not only on
        // "complete".
        if (s.status === 'complete') {
          logFit('Fit complete — recovering the results missed while disconnected.');
        }
        // The poller waits for the fitting thread to wind down before it
        // reports a job terminal; this only fires when that wait ran out.
        if (s.results_final === false) logFit(RESULTS_NOT_SETTLED_NOTE);
        void recoverMissedResults(jobId);
      },
      onError: (err) => {
        console.warn('Map fit status poll failed:', err);
      },
      onGiveUp: (err) => {
        // Repeated failures mean this client can no longer observe the job
        // at all. Say that, rather than leaving the panel reporting a
        // progress it is no longer receiving.
        fitPoller = null;
        console.warn('Map fit status polling abandoned:', err);
        mapLogEntries.update((logs) => [
          ...logs.slice(-499),
          'Lost contact with the fit job. It may still be running on the server — reload to check.',
        ]);
        mapFitJob.update((j) => (j ? { ...j, status: 'failed' } : j));
      },
    });
    fitPoller.start();
  }

  async function handleStartFit(e: CustomEvent<{ domains: string[] }>) {
    const { domains } = e.detail;
    try {
      // Auth-attaching POST via startMapFit() — raw fetch skipped Bearer
      // and produced 401 under Auth0.
      let data: import('../../lib/api').MapFitResponse;
      try {
        data = await startMapFit(scanId, domains);
        if (destroyed) return;
      } catch (err) {
        if (err instanceof AuthRequiredError) {
          mapAuthRequired = true;
          return;
        }
        throw err;
      }

      // Only a new fit clears point results. A profile reset needs them
      // to restore the original bands and their measurement status.
      fittedResultsCache = [];
      ensureFittingLayers(domains);

      mapFitJob.set({
        jobId: data.job_id,
        status: 'queued',
        fitted: 0,
        total: data.n_points,
        etaSeconds: 0,
      });
      mapLogEntries.set([]);
      lastHeartbeatNote = '';
      fitProgress.reset();
      stopFitPolling();

      // Public mode refuses WebSockets before the handshake completes.
      if (get(accessMode) === 'public') {
        startFitPolling(data.job_id, false);
        return;
      }

      // Connect WebSocket
      ws = new MapWebSocket(data.ws_url, {
          onJobStarted: (msg) => {
            mapFitJob.update((j) =>
              j ? { ...j, status: 'running' } : j,
            );
            if (msg.voronoi) {
              mapPointSet.update((ps) =>
                ps ? { ...ps, voronoi: msg.voronoi } : ps,
              );
            }
          },
          onPointFitted: (msg: WSPointFitted) => {
            // Counted by point identity, not by arrival: a client that
            // connects mid-job is handed the backlog it missed on top of a
            // status frame that already counted those same points.
            const isNew = fitProgress.notePoint(msg.point_index, msg.fitted);
            mapFitJob.update((j) =>
              j ? { ...j, fitted: fitProgress.fitted } : j,
            );
            // Feed results into mapLayers via the ingest pipeline. A
            // re-delivered point carries the same result, so skip it rather
            // than duplicating it in the results cache.
            if (isNew) ingestPointFitted(msg);
          },
          onProgress: (msg) => {
            fitProgress.noteServerCount(msg.fitted);
            mapFitJob.update((j) =>
              j
                ? {
                    ...j,
                    fitted: fitProgress.fitted,
                    total: msg.total,
                    etaSeconds: msg.eta_s,
                  }
                : j,
            );
          },
          onLog: (msg) => {
            logFit(msg.message);
          },
          onComplete: (msg) => {
            fitProgress.noteServerCount(msg.summary.total_points);
            mapFitJob.update((j) =>
              j
                ? {
                    ...j,
                    status: 'complete',
                    fitted: fitProgress.fitted,
                  }
                : j,
            );
            // A resumed socket replays from a bounded ring buffer, so a
            // long outage can still leave holes. Fill them from the
            // server's retention store rather than showing a map with
            // missing points and no sign that anything is absent.
            settleTerminalFit(data.job_id, msg.summary.total_points);
          },
          onFailed: (msg) => {
            mapFitJob.update((j) =>
              j ? { ...j, status: 'failed' } : j,
            );
            logFit(`ERROR: ${msg.error}`);
            // Whatever the job fitted before it failed still stands.
            settleTerminalFit(data.job_id);
          },
          onCancelled: (msg) => {
            mapFitJob.update((j) =>
              j ? { ...j, status: 'cancelled' } : j,
            );
            // The server holds this acknowledgement until the fitting
            // thread stops, so everything it fitted is retained by the
            // time it arrives. The flag is false only when it gave up
            // waiting.
            if (msg?.results_final === false) logFit(RESULTS_NOT_SETTLED_NOTE);
            settleTerminalFit(data.job_id);
          },
        onHeartbeat: (msg) => {
          // Server-side liveness frame, sent every 30s of silence and once
          // on connect. Without it a job waiting behind another scan's fit
          // (the map executor runs one job at a time) is indistinguishable
          // from a frozen UI.
          applyLiveness(msg);
        },
        onReconnecting: (attempt, maxAttempts) => {
          // The socket can close while the job is still running (proxy
          // idle timeout, the handler's own 30-minute cap, a flaky link).
          // The client resumes from its last sequence number, so the
          // stream picks up where it left off instead of restarting.
          logFit(
            `Fit stream dropped — reconnecting (attempt ${attempt}/${maxAttempts}).`,
          );
        },
        onReconnected: () => {
          logFit('Fit stream reconnected.');
        },
        onDisconnect: () => {
          // Reconnection has been abandoned (or was never wanted).
          // Leaving the panel untouched here reproduces exactly the stall
          // this change is meant to remove, so hand over to the REST
          // fallback until the job terminates.
          const job = get(mapFitJob);
          if (job && !isTerminalJobStatus(job.status)) {
            startFitPolling(job.jobId);
          }
        },
      });
    } catch (e) {
      if (destroyed) return;
      // ApiError from startMapFit (non-2xx) or any other failure during
      // job-create / WS init. AuthRequiredError was already caught inline.
      const detail = (e as { detail?: string; message?: string })?.detail
        ?? (e as Error)?.message
        ?? String(e);
      console.error('Failed to start fitting:', e);
      mapFitJob.set({ jobId: '', status: 'failed', fitted: 0, total: 0, etaSeconds: 0 });
      mapLogEntries.update((logs) => [...logs, `Fitting error: ${detail}`]);
    }
  }

  function handleCancelFit() {
    // Cancel travels over the fit socket only. While the socket is down —
    // in polling mode, or between reconnect attempts — it cannot reach the
    // server, so say so rather than leaving the button silently inert:
    // reporting state honestly is the point of this change.
    if (!fitPoller && ws?.sendCancel()) return;
    logFit('Cannot cancel: the fit stream is disconnected. The job continues on the server.');
  }

  async function refreshLayers() {
    // Transition back to DB-owned layers
    layerSource = 'init';
    sourceGeneration++;
    activeProfile = null;
    const capturedGen = sourceGeneration;
    // Note: fittedResultsCache is preserved (editor can re-apply profile)

    try {
      const data = await getMapLayers(scanId);
      // Guard against stale response
      if (sourceGeneration !== capturedGen) return;

      if (data.point_set) {
        mapPointSet.set({
          scan_id: scanId,
          source: 'sherloc',
          coordinate_source: data.coordinate_source ?? 'aci_pixel',
          points: data.point_set.points,
          voronoi: data.point_set.voronoi,
        });
      }
      if (data.available_layers && layerSource === 'init') {
        availableLayers = data.available_layers;
        buildLayersFromAvailable(data.available_layers);
        layerDataLoaded = true;
        await loadLayerData(data.available_layers);
      }
    } catch (e) {
      // AuthRequiredError or any other fetch failure: log and skip the
      // refresh. The map-layers panel will surface the error via its
      // existing UI state if the call site cares.
      console.error('Failed to refresh layers:', e);
    }
  }

  function handlePointClick(e: CustomEvent<{ pointIndex: number }>) {
    spectrumMode = 'single_point';
    spectrumPointIndex = e.detail.pointIndex;
  }

  function handleBackToAverage() {
    if (spectrumClassInfo) {
      spectrumMode = 'class_average';
      spectrumPointIndex = null;
    } else {
      spectrumMode = 'empty';
      spectrumPointIndex = null;
    }
  }
</script>

<div class="page-container map-page">
  <!-- Breadcrumb -->
  <div class="breadcrumb">
    <button class="btn-link" on:click={() => navigate('#/')}>Scans</button>
    <span class="breadcrumb-sep">/</span>
    <button class="btn-link" on:click={() => navigate(`#/scan/${scanId}/workbench`)}>
      {scanLabel || scanId}
    </button>
    <span class="breadcrumb-sep">/</span>
    <span>Map Mode</span>
  </div>

  {#if mapAuthRequired}
    <div class="error-banner">Log in to view map data and ACI image.</div>
  {:else if loadError}
    <div class="error-banner">{loadError}</div>
  {/if}

  <div class="map-layout">
    <!-- Sidebar -->
    <div class="map-sidebar">
      <!-- Scan info card -->
      <div class="sidebar-card">
        <div class="card-header">Scan</div>
        <div class="card-body">
          <div class="scan-info mono">{scanLabel || scanId}</div>
          {#if pointSet}
            <div class="scan-stat">{pointSet.points.length} points</div>
          {/if}
        </div>
      </div>

      <HydrationDetails {layers} points={pointSet?.points ?? []} selected={spectrumPointIndex} />

      <!-- Display controls -->
      <div class="sidebar-card">
        <div class="card-header">Display</div>
        <div class="card-body">
          <MapControls />

          <div class="brightness-controls">
            <label class="slider-label">
              Brightness: {brightness.toFixed(1)}
              <input
                type="range"
                min="0.2"
                max="3.0"
                step="0.1"
                bind:value={brightness}
              />
            </label>
            <label class="slider-label">
              Contrast: {contrast.toFixed(1)}
              <input
                type="range"
                min="0.2"
                max="3.0"
                step="0.1"
                bind:value={contrast}
              />
            </label>
          </div>
        </div>
      </div>

      <!-- Fit controls -->
      <div class="sidebar-card">
        <div class="card-header">Fitting</div>
        <div class="card-body">
          <FitControls
            {scanId}
            on:startFit={handleStartFit}
            on:cancelFit={handleCancelFit}
          />
        </div>
      </div>

      <!-- Classification editor toggle -->
      <div class="sidebar-card">
        <button
          class="card-header toggle-header"
          on:click={() => (showClassEditor = !showClassEditor)}
        >
          <span>Classification</span>
          <span class="toggle-icon">{showClassEditor ? '-' : '+'}</span>
        </button>
        {#if showClassEditor}
          <div class="card-body">
            <ClassificationEditor
              hasFittedData={fittedResultsCache.length > 0}
              on:profileApply={handleProfileApply}
              on:profileReset={() => {
                if (fittedResultsCache.length === 0) return;
                activeProfile = null;
                layerSource = 'live_fit';
                sourceGeneration++;
                // Rebuild default layers and re-ingest from cache
                const domains = [...new Set(fittedResultsCache.flatMap((m) => Object.keys(m.results)))];
                ensureFittingLayers(domains);
                for (const msg of fittedResultsCache) {
                  pendingBuffer.push(msg);
                }
                flushPending();
                recalcColormapRanges();
              }}
            />
          </div>
        {/if}
      </div>
    </div>

    <!-- Main area -->
    <div class="map-main">
      <div class="canvas-area">
        <MapCanvas
          bind:this={mapCanvas}
          {scanId}
          {pointSet}
          {pointSetColorized}
          {layers}
          geometryMode={$mapGeometryMode}
          displayMode={$mapDisplayMode}
          overlayOpacity={$mapOverlayOpacity}
          showPointPositions={$mapShowPointPositions}
          initialTransform={$mapSavedTransform}
          {brightness}
          {contrast}
          {aciImage}
          {colorizedAciImage}
          {aciLoading}
          on:pointClick={handlePointClick}
        />
      </div>

      <div class="bottom-panel">
        <div class="progress-col">
          <MapProgressPanel />
        </div>
        <div class="spectrum-col">
          <MapSpectrumPanel
            {scanId}
            mode={spectrumMode}
            classInfo={spectrumClassInfo}
            pointIndex={spectrumPointIndex}
            on:backToAverage={handleBackToAverage}
            on:openWorkbench={() => {
              if (spectrumPointIndex != null) {
                navigate(`#/scan/${scanId}/workbench?point=${spectrumPointIndex}`);
              } else {
                navigate(`#/scan/${scanId}/workbench`);
              }
            }}
          />
        </div>
      </div>
    </div>
  </div>
</div>

<style>
  .map-page {
    display: flex;
    flex-direction: column;
    height: calc(100vh - 48px);
    overflow: hidden;
  }

  .breadcrumb {
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 8px 0;
    font-size: 0.85rem;
    color: var(--color-text-secondary);
    flex-shrink: 0;
  }

  .breadcrumb-sep {
    color: var(--color-text-tertiary);
  }

  .btn-link {
    background: none;
    border: none;
    color: var(--color-primary);
    padding: 0;
    cursor: pointer;
    font-size: inherit;
  }

  .btn-link:hover {
    text-decoration: underline;
  }

  .error-banner {
    background: var(--color-error-light, #fef2f2);
    color: var(--color-error, #dc2626);
    padding: 8px 12px;
    border-radius: var(--radius-md);
    font-size: 0.85rem;
    margin-bottom: 8px;
    flex-shrink: 0;
  }

  .map-layout {
    display: grid;
    grid-template-columns: 320px minmax(0, 1fr);
    gap: 12px;
    flex: 1;
    min-height: 0;
    overflow: auto;
  }

  @media (max-width: 900px) {
    .map-page {
      height: auto;
      overflow: visible;
    }

    .map-layout {
      grid-template-columns: minmax(0, 1fr);
      grid-template-rows: auto auto;
    }
  }

  /* Sidebar */
  .map-sidebar {
    display: flex;
    flex-direction: column;
    gap: 8px;
    overflow-y: auto;
    padding-bottom: 16px;
  }

  .sidebar-card {
    background: var(--color-surface);
    border: 1px solid var(--color-border);
    border-radius: var(--radius-md);
    overflow: visible;
  }

  .card-header {
    padding: 8px 12px;
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--color-text);
    background: var(--color-background);
    border-bottom: 1px solid var(--color-border);
  }

  .toggle-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    width: 100%;
    cursor: pointer;
    border: none;
    border-radius: 0;
  }

  .toggle-header:hover {
    background: var(--color-primary-light, rgba(59, 130, 246, 0.06));
  }

  .toggle-icon {
    font-family: var(--font-mono);
    font-size: 1rem;
    color: var(--color-text-tertiary);
  }

  .card-body {
    padding: 10px 12px;
  }

  .scan-info {
    font-size: 0.82rem;
    color: var(--color-text);
    word-break: break-all;
  }

  .scan-stat {
    font-size: 0.78rem;
    color: var(--color-text-secondary);
    margin-top: 2px;
  }

  .brightness-controls {
    display: flex;
    flex-direction: column;
    gap: 6px;
    margin-top: 10px;
    padding-top: 10px;
    border-top: 1px solid var(--color-border);
  }


  .slider-label {
    display: flex;
    flex-direction: column;
    gap: 2px;
    font-size: 0.78rem;
    color: var(--color-text-secondary);
    margin-bottom: 0;
  }

  .slider-label input[type='range'] {
    width: 100%;
  }

  /* Main area — fills the grid cell, same height as sidebar */
  .map-main {
    display: flex;
    flex-direction: column;
    min-height: min-content;
    gap: 8px;
  }

  .canvas-area {
    flex: 1;
    min-height: 302px;
    border-radius: var(--radius-md);
    overflow: hidden;
    border: 1px solid var(--color-border);
  }

  .bottom-panel {
    min-height: 340px;
    display: flex;
    flex-direction: column;
    gap: 4px;
    flex-shrink: 0;
  }

  .progress-col {
    flex-shrink: 0;
  }

  .spectrum-col {
    /* Keep the compact plot, axis and export controls below the full log. */
    flex: 1 0 auto;
    min-height: min-content;
  }
</style>
