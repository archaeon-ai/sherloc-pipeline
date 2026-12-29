<script lang="ts">
  import { onMount, onDestroy } from 'svelte';
  import { get } from 'svelte/store';
  import {
    currentHash,
    parsedRoute,
    accessMode,
    accessModeResolved,
    features,
    comparisonEnabled,
    navigate,
  } from './lib/stores';
  import { clearComparison } from './lib/compareStore';
  import { getAccessMode } from './lib/api';
  import Navigation from './components/Navigation.svelte';
  import Compare from './components/compare/Compare.svelte';
  import ScanBrowser from './components/ScanBrowser.svelte';
  import ScanResolver from './components/ScanResolver.svelte';
  import FittingWorkspace from './components/FittingWorkspace.svelte';
  import BaselineWorkspace from './components/BaselineWorkspace.svelte';
  import ProcessingWorkbench from './components/ProcessingWorkbench.svelte';
  import PdsBrowser from './components/PdsBrowser.svelte';
  import MapMode from './components/map/MapMode.svelte';

  // Reset before child components mount. ScanBrowser must not restore a saved
  // filtered hash until the startup access-mode redirect has been decided.
  accessModeResolved.set(false);

  $: route = $parsedRoute;

  // Issue #21 — when the PDS Browser feature is env-disabled, any
  // hash-route landing on `#/pds` (direct paste, bookmark, stale tab)
  // bounces synchronously back to the default route. `navigate()`
  // updates both `window.location.hash` and the `currentHash` store
  // in one step, so the `parsedRoute` derived store re-computes
  // before the next render — no transient soft-404 frame.
  $: if (route.page === 'pds' && !$features.pds_browser) {
    navigate('#/');
  }

  $: if (!$comparisonEnabled && $currentHash.split('?')[0] === '#/compare') {
    navigate('#/');
  }

  function onHashChange() {
    currentHash.set(window.location.hash || '#/');
  }

  let destroyed = false;
  let pageCached = false;

  function hideComparison(event: PageTransitionEvent) {
    if ($comparisonEnabled && event.persisted) {
      pageCached = true;
      clearComparison();
    }
  }

  function restorePage(event: PageTransitionEvent) {
    if ($comparisonEnabled && event.persisted) window.location.reload();
  }

  onMount(async () => {
    window.addEventListener('hashchange', onHashChange);
    window.addEventListener('pagehide', hideComparison);
    window.addEventListener('pageshow', restorePage);
    // Set initial hash
    if (!window.location.hash) {
      window.location.hash = '#/';
    }
    onHashChange();

    // Fetch access mode
    try {
      const mode = await getAccessMode();
      if (destroyed) return;
      accessMode.set(mode.access_mode);
      // In public mode default to PDS browser — UNLESS PDS is feature-hidden
      // (issue #21 prod gate). Then fall through to the default route (Scans).
      if (
        mode.access_mode === 'public'
        && get(features).pds_browser
        && (!window.location.hash || window.location.hash === '#/')
      ) {
        navigate('#/pds');
      }
    } catch {
      // ignore — default to internal
    } finally {
      if (!destroyed) accessModeResolved.set(true);
    }
  });

  onDestroy(() => {
    destroyed = true;
    window.removeEventListener('hashchange', onHashChange);
    window.removeEventListener('pagehide', hideComparison);
    window.removeEventListener('pageshow', restorePage);
  });
</script>

<Navigation />

<main>
  {#if route.page === 'browser'}
    <ScanBrowser />
  {:else if route.page === 'compare'}
    {#if !pageCached}<Compare />{/if}
  {:else if route.page === 'open'}
    {#key $currentHash}
      <ScanResolver queryParams={route.queryParams ?? {}} />
    {/key}
  {:else if route.page === 'workbench' && route.scanId}
    {#key JSON.stringify([route.scanId, route.queryParams?.point, route.queryParams?.points, route.queryParams?.domain])}
      <ProcessingWorkbench scanId={route.scanId} queryParams={route.queryParams ?? {}} />
    {/key}
  {:else if route.page === 'fit' && route.scanId}
    {#key route.scanId}
      <FittingWorkspace scanId={route.scanId} />
    {/key}
  {:else if route.page === 'baseline' && route.scanId}
    {#key route.scanId}
      <BaselineWorkspace scanId={route.scanId} />
    {/key}
  {:else if route.page === 'map' && route.scanId}
    {#key route.scanId}
      <MapMode scanId={route.scanId} />
    {/key}
  {:else if route.page === 'pds' && $features.pds_browser}
    <PdsBrowser />
  {:else}
    <div class="page-container">
      <div class="empty-state">Page not found</div>
    </div>
  {/if}
</main>

<style>
  main {
    flex: 1;
  }
</style>
