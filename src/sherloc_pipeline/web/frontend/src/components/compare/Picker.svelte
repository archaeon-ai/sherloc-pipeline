<script lang="ts">
  import { createEventDispatcher, onMount, tick } from 'svelte';
  import { ApiError, comparisonRelease, getComparisonScan, getScans, resolveComparisonRow, searchComparisonReferences } from '../../lib/api';
  import { addSelections, clearComparison, comparison, discardRefusedReference, editGroup, takeInitialFilters } from '../../lib/compareStore';
  import {
    maxRows, pageSize, parsePoints, pointSelection, searchParams, selectionKey, selections, updateGroup,
    defaultAverage, groupSelections, matchingIds, needsReview, validAverage,
    type Filters, type Mode, type Pending, type Selection,
  } from '../../lib/compareSelection';
  import type { Average, ComparisonRow, ComparisonScan, GroupOption, Region, RowResult } from '../../lib/compareTypes';
  import { appConfig, processingNotice, sessionGeneration } from '../../lib/stores';
  import type { ScanListItem } from '../../lib/types';
  import { combinedSelection, editMembers, maskChoice, type Cleaning } from '../../lib/compareGroups';
  import { referenceKey, referenceLevels, referenceSelection, type ReferenceChoice } from '../../lib/compareReferences';
  import LibrarySearch from './LibrarySearch.svelte';
  import GroupOptions from './GroupOptions.svelte';
  import GroupDetails from './GroupDetails.svelte';
  import LinkedSelections from './LinkedSelections.svelte';
  import Dialog from './Dialog.svelte';
  import AverageControls from './AverageControls.svelte';
  import AverageSummary from './AverageSummary.svelte';
  import Preview from './Preview.svelte';

  export let launch = '';
  export let editing: ComparisonRow | undefined = undefined;
  const original = editing?.request.source;
  let combining = !!editing;
  let groupOption: GroupOption = original?.kind === 'group' ? original.option : 'all_points';
  let groupAverage = original?.kind === 'group' ? original.average ?? defaultAverage : defaultAverage;
  let cleaning: Cleaning | undefined = editing ? (editing.request.recipe.despike_method === 'ml' ? 'ml' : 'none') : undefined;
  let lastGroup = '';

  let library = false;
  let references: ReferenceChoice[] = [];
  let release: string | null = null;
  let libraryProbe: AbortController | undefined;
  $: void checkLibrary(!editing ? comparisonRelease($appConfig) : null);

  async function checkLibrary(candidate: string | null) {
    libraryProbe?.abort();
    release = null;
    if (!candidate) return;
    libraryProbe = new AbortController();
    const { signal } = libraryProbe;
    // A configured read release can lack a comparison export projection.
    // Require one authorized result before exposing the library tab.
    try {
      for (const modality of ['raman','fluorescence'] as const) {
        const page = await searchComparisonReferences({ release_id:candidate, modality, limit:25 },signal);
        if (!current(signal)) return;
        if (page.items.length) {
          release = candidate;
          return;
        }
      }
    } catch (e) {
      discardRefusedReference({ kind:'reference',release_id:candidate },e);
      if (current(signal)) release = null;
    }
  }
  $: if (!release || references.some(choice => choice.item.release_id !== release)) {
    library = false;
    if (references.length) references = [];
  }

  function toggleReference(choice: ReferenceChoice) {
    if (disabled || !release || release !== choice.item.release_id) return;
    resetError();
    const selected = references.some(r => r.item.trace_revision_id === choice.item.trace_revision_id);
    references = selected ? references.filter(r => r.item.trace_revision_id !== choice.item.trace_revision_id)
      : [...references,choice];
  }

  function referenceLevel(choice: ReferenceChoice) {
    if (disabled || !release || release !== choice.item.release_id) return;
    resetError();
    references = references.map(r => r.item.trace_revision_id === choice.item.trace_revision_id ? choice : r);
  }

  let resolving = !!launch;
  let blocked = !!launch;
  let initialized = false;
  const dispatch = createEventDispatcher<{ close: void; openFile: void }>();
  const generation = sessionGeneration;
  let region: Region = $comparison.rows[0]?.request.recipe.region ?? 'R1';
  let filters = takeInitialFilters();
  if (editing?.scan) {
    filters.target = editing.scan.target || '';
    filters.type = editing.scan.scan_type || '';
  }
  let targetField: HTMLInputElement;
  let scans: ScanListItem[] = [];
  let expanded: ComparisonScan | null = null;
  let groups: Pending[] = editing ? editMembers(editing) : [];
  let mode: Mode = 'each';
  let within = defaultAverage;
  let bulk: { ids: string[]; filters: Filters } | null = null;
  let collecting: AbortController | null = null;
  let inspected: Record<string, Pick<RowResult,
    'result_digest' | 'source_digest' | 'selection' | 'warnings' | 'path'>> = {};
  let reviewNeeded = false;
  let pointField = '';
  let pointError = '';
  let editedLink: number | undefined; // linkIndex of the group in the open editor
  let total = 0;
  let offset = 0;
  let loading = false;
  let adding = false;
  let error = '';
  let retry: (() => void) | null = null;
  let browsing: AbortController | undefined;
  let addingRows: AbortController | undefined;
  let previewing: AbortController | undefined;
  let checking: AbortController | undefined;
  let filterTimer: ReturnType<typeof setTimeout>;
  let previewTimer: ReturnType<typeof setTimeout>;
  let previewItem: Selection | null = null;
  let preview: RowResult | null = null;
  let previewError = '';
  let previewRevision = 0;

  $: active = groups.find(g => !g.bulk && g.scan.id === expanded?.scan.id && g.linkIndex === editedLink);
  $: points = active?.indices ?? [];
  $: disabled = adding || !!collecting || resolving;

  $: selectedScans = groups.filter(g => g.mode === 'scan');
  $: pointCount = groups.reduce((sum, g) => sum + (g.mode === 'scan' ? g.scan.n_points : g.indices.length), 0);
  $: quantityLocked = !!$comparison.rows.length || !!groups.length || !!references.length || disabled;
  $: combined = combining ? combinedSelection(selectedScans, region, groupOption, groupAverage, cleaning) : null;
  $: combinedKey = combined ? selectionKey(combined) : '';
  $: evidence = combinedKey ? inspected[combinedKey] : undefined;
  $: items = [...selections(groups, region, combined), ...references.map(referenceSelection)];
  $: invalid = blocked || !!pointError || (combining && (!combined || !evidence))
    || groups.some(g => g.mode !== 'each' && !(combining && g.mode === 'scan') && !validAverage(g.average));
  $: inspectGroup(combinedKey, combined);

  function inspectGroup(key: string, item: Selection | null) {
    if (key === lastGroup) return;
    lastGroup = key;
    checking?.abort();
    if (item) {
      resetError();
      delete inspected[key];
      inspected = { ...inspected };
      inspect(item);
    } else if (previewItem?.source.kind === 'group') inspect(null);
  }

  function toggleGroup() {
    combining = !combining;
    if (combining) {
      cleaning = maskChoice(selectedScans);
      groupAverage = selectedScans[0]?.average ?? defaultAverage;
      leaveScan();
      expanded = null;
      inspect(null);
    } else {
      inspect(null);
      resetError();
    }
  }

  function memberAverage(item: Pending, average: Average) {
    groups = groups.map(g => g === item ? { ...g, average } : g);
  }

  async function toggleMember(id: string) {
    const member = selectedScans.find(g => g.scan.id === id);
    if (member) {
      remove(member);
      return;
    }
    const controller = new AbortController();
    collecting = controller;
    resetError();
    try {
      const { scan } = await getComparisonScan(id, controller.signal);
      if (current(controller.signal) && scan.id === id) {
        groups = [...groups, { scan, mode:'scan', indices:[], average: groupAverage }];
      }
    } catch (e) {
      if (current(controller.signal)) failure(e);
    } finally {
      if (collecting === controller) collecting = null;
    }
  }

  function initialize() {
    if (initialized) return;
    initialized = true;
    void list(0);
    void tick().then(() => targetField?.focus());
  }

  function linkedStatus(change: { busy: boolean; blocked: boolean; ready: boolean }) {
    resolving = change.busy;
    blocked = change.blocked;
    if (change.ready) initialize();
  }

  function edit(group?: Pending) {
    editedLink = group?.linkIndex;
    mode = group?.mode ?? 'each';
    pointField = group?.indices.join(', ') ?? '';
    pointError = '';
  }

  function stage(group: Pending) {
    if (region !== 'R1') {
      error = 'The linked selection requires Raman.';
      return;
    }
    const incoming = groupSelections(group, region);
    const keys = new Set(selections(groups, region).map(selectionKey));
    if (incoming.every(item => keys.has(selectionKey(item)))) return;
    if (group.mode === 'each') {
      group.indices = group.indices.filter(i => !keys.has(selectionKey(pointSelection(group.scan, i, region))));
    }
    groups = [...groups, group].sort((a, b) => (a.linkIndex ?? Infinity) - (b.linkIndex ?? Infinity));
    inspect(groupSelections(group, region).at(-1) ?? null);
    if (expanded?.scan.id === group.scan.id && !active) edit(group);
  }

  onMount(() => {
    if (!launch) initialize();
    return () => {
      clearTimeout(filterTimer);
      clearTimeout(previewTimer);
      browsing?.abort();
      libraryProbe?.abort();
      previewing?.abort();
      addingRows?.abort();
      collecting?.abort();
      checking?.abort();
    };
  });

  function current(signal: AbortSignal) {
    return !signal.aborted && generation === sessionGeneration;
  }

  function failure(cause: unknown, action?: () => void) {
    if (cause instanceof ApiError && [401, 403].includes(cause.status)) {
      clearComparison();
      groups = [];
      references = [];
      bulk = null;
      inspected = {};
      expanded = null;
      inspect(null);
    }
    error = cause instanceof ApiError ? cause.detail || 'Spectrum unavailable'
      : cause instanceof Error && cause.message ? cause.message : 'Spectrum unavailable';
    retry = action ?? null;
  }

  function resetError() {
    reviewNeeded = false;
    retry = null;
    error = '';
  }

  // Leaving a scan whose point input is malformed drops the selection being edited.
  function leaveScan() {
    if (pointError && active) remove(active);
    pointError = '';
  }

  function scheduleSearch() {
    clearTimeout(filterTimer);
    browsing?.abort();
    leaveScan();
    expanded = null;
    scans = [];
    loading = true;
    resetError();
    filterTimer = setTimeout(() => list(0), 250);
  }

  async function list(next: number) {
    clearTimeout(filterTimer);
    browsing?.abort();
    browsing = new AbortController();
    const { signal } = browsing;
    resetError();
    loading = true;
    leaveScan();
    expanded = null;
    scans = [];
    try {
      const params = searchParams(filters, next);
      const page = await getScans(params, signal);
      if (!current(signal)) return;
      scans = page.scans;
      offset = next;
      total = page.total;
    } catch (e) {
      if (current(signal)) {
        total = offset = 0;
        failure(e, e instanceof ApiError ? () => list(next) : undefined);
      }
    } finally {
      if (current(signal)) loading = false;
    }
  }

  async function expand(id: string) {
    browsing?.abort();
    browsing = new AbortController();
    const { signal } = browsing;
    const close = expanded?.scan.id === id;
    leaveScan();
    expanded = null;
    resetError();
    if (close) return;
    loading = true;
    try {
      const detail = await getComparisonScan(id, signal);
      if (!current(signal) || detail.scan.id !== id) return;
      expanded = detail;
      edit(groups.find(group => !group.bulk && group.scan.id === id));
    } catch (e) {
      if (current(signal)) failure(e, () => expand(id));
    } finally {
      if (current(signal)) loading = false;
    }
  }

  // The combined selection as staged now. The reactive one can be a step behind.
  function unchecked() {
    const group = combining
      ? combinedSelection(groups.filter(g => g.mode === 'scan'), region, groupOption, groupAverage, cleaning) : null;
    const key = group ? selectionKey(group) : '';
    return key && key === lastGroup && !inspected[key] ? group : null;
  }

  // Add waits for this check. Showing something else, or nothing, must not end it.
  async function checkGroup(item: Selection) {
    checking?.abort();
    checking = new AbortController();
    const { signal } = checking;
    const revision = ++previewRevision;
    try {
      const result = await resolveComparisonRow({
        row_id: 'preview', revision, source: item.source, recipe: item.recipe,
      }, signal);
      if (current(signal)) remember(item, result);
    } catch (e) {
      if (current(signal)) failure(e, () => checkGroup(item));
    }
  }

  function inspect(item: Selection | null, immediate = false) {
    clearTimeout(previewTimer);
    previewing?.abort();
    const group = item?.source.kind === 'group' ? null : unchecked();
    if (group) void checkGroup(group);
    previewItem = item;
    preview = null;
    previewError = '';
    if (!item) return;
    const controller = new AbortController();
    previewing = controller;
    const revision = ++previewRevision;
    const row_id = 'preview';
    previewTimer = setTimeout(async () => {
      try {
        const result = await resolveComparisonRow({
          row_id, revision, source: item.source, recipe: item.recipe,
        }, controller.signal);
        if (!current(controller.signal) || revision !== previewRevision) return;
        if (result.revision !== revision || result.row_id !== row_id) throw new Error();
        preview = result;
        remember(item, result);
      } catch (e) {
        if (!current(controller.signal)) return;
        if (e instanceof ApiError && [401,403].includes(e.status)) failure(e);
        else previewError = e instanceof ApiError && e.detail ? e.detail : 'Spectrum unavailable';
      }
    }, immediate ? 0 : 250);
  }

  function setPoints(indices: number[], keepText = false) {
    if (!expanded) return;
    resetError();
    pointError = '';
    if (!keepText) pointField = indices.join(', ');
    const draft = { scan: expanded.scan, indices, mode, average: active?.average ?? defaultAverage, linkIndex: editedLink };
    groups = updateGroup(groups, draft);
    inspect(groupSelections(draft, region).at(-1) ?? null);
  }

  function editPoints(value: string) {
    if (!expanded) return;
    pointField = value;
    try {
      setPoints(parsePoints(value, new Set(expanded.points.map(p => p.point_index))), true);
    } catch (e) {
      pointError = (e as Error).message;
      inspect(null);
    }
  }

  function toggle(index: number) {
    setPoints(points.includes(index) ? points.filter(p => p !== index) : [...points, index]);
  }

  function changeMode(next: Mode) {
    mode = next;
    setPoints(points);
  }

  function changeAverage(group: Pending, average: Average) {
    resetError();
    const changed = { ...group, average };
    groups = updateGroup(groups, changed);
    inspect(validAverage(average) ? groupSelections(changed, region)[0] : null);
  }

  function changeWithin(average: Average) {
    resetError();
    within = average;
    groups = groups.map(g => g.bulk ? { ...g, average } : g);
    const last = groups.filter(g => g.bulk).at(-1);
    inspect(last && validAverage(average) ? groupSelections(last, region)[0] : null);
  }

  function remove(group: Pending) {
    const edited = group === active;
    groups = groups.filter(g => g !== group);
    if (previewItem?.scan?.id === group.scan.id) inspect(null);
    if (edited) edit(groups.find(g => !g.bulk && g.scan.id === group.scan.id));
    if (!groups.some(g => g.bulk)) bulk = null;
    resetError();
  }

  async function selectAll() {
    resetError();
    inspect(null);
    if (bulk) {
      groups = groups.filter(g => !g.bulk);
      combining = false;
      bulk = null;
      return;
    }
    if (pointError) {
      leaveScan();
      expanded = null;
    }
    const query = { ...filters };
    const controller = new AbortController();
    collecting = controller;
    const { signal } = controller;
    try {
      const ids = await matchingIds(query, signal, getScans);
      if (!current(signal)) return;
      if (ids.length !== total || scans.some((s,i) => s.id !== ids[offset+i])) {
        throw new Error('Matching scans changed. Review the selection.');
      }
      const staged: Pending[] = [];
      const wanted = ids.filter(id => !groups.some(g => g.scan.id === id && g.mode === 'scan'));
      for (let i = 0; i < wanted.length; i += 2) {
        const details = await Promise.all(wanted.slice(i,i+2).map(id => getComparisonScan(id, signal)));
        if (!current(signal)) return;
        for (const { scan } of details) {
          if (scan.id !== wanted[staged.length]) throw new Error('Matching scans changed. Review the selection.');
          staged.push({ scan, indices: [], mode: 'scan', average: within, bulk: true });
        }
      }
      const chosen = [...groups, ...staged];
      const together = combining
        ? combinedSelection(chosen.filter(g => g.mode === 'scan'), region, groupOption, groupAverage, cleaning) : null;
      const keys = new Set([
        ...$comparison.rows.map(row => selectionKey(row.request)),
        ...selections(chosen, region, together).map(selectionKey),
        ...references.map(referenceSelection).map(selectionKey),
      ]);
      if (keys.size > maxRows) throw new Error('Select at most ' + maxRows + ' spectra.');
      if (staged.length) {
        bulk = { ids, filters: query };
        groups = [...groups, ...staged];
        expanded = null;
        pointError = '';
        inspect(groupSelections(staged[staged.length-1], region)[0]);
      }
    } catch (e) {
      if (current(signal)) failure(e, selectAll);
      controller.abort();
    } finally {
      if (collecting === controller) collecting = null;
    }
  }

  function remember(item: Selection, result: RowResult) {
    const { result_digest, source_digest, selection, warnings, path } = result;
    inspected = {
      ...inspected,
      [selectionKey(item)]: { result_digest, source_digest, selection, warnings, path },
    };
  }

  function review(pending: { item: Selection; result: RowResult }[]) {
    for (const { item, result } of pending) {
      if (needsReview(result) && inspected[selectionKey(item)]?.result_digest !== result.result_digest) {
        reviewNeeded = true;
        remember(item, result);
      }
    }
    return !reviewNeeded;
  }

  async function add() {
    if (!items.length || disabled || invalid) return;
    resetError();
    addingRows?.abort();
    addingRows = new AbortController();
    const { signal } = addingRows;
    adding = true;
    // A preview is evidence of the inspected input. Resolve again on Add,
    // requiring the same source, without posting or copying any preview array.
    const inputs = items.map(item => ({
      ...item, expectedSourceDigest: inspected[selectionKey(item)]?.source_digest ?? item.expectedSourceDigest,
      membershipReviewed: inspected[selectionKey(item)]?.selection?.membership_incomplete,
    }));
    clearTimeout(previewTimer);
    previewing?.abort();
    browsing?.abort();
    clearTimeout(filterTimer);
    loading = false;
    try {
      if (bulk) {
        const ids = await matchingIds(bulk.filters, signal, getScans);
        if (!current(signal)) return;
        if (JSON.stringify(ids) !== JSON.stringify(bulk.ids)) {
          throw new Error('Matching scans changed. Review the selection.');
        }
      }
      if (editing) {
        await editGroup(editing, inputs[0], signal, resolveComparisonRow);
        if (current(signal)) dispatch('close');
        return;
      }
      const accepted = await addSelections(inputs, signal, resolveComparisonRow, review);
      if (accepted === false) {
        if (!preview) inspect(null);
        return;
      }
      if (current(signal)) dispatch('close');
    } catch (e) {
      if (current(signal)) {
        if (e instanceof ApiError && e.status === 409) inspected = {};
        failure(e, add);
        if (previewItem && (!preview || (e instanceof ApiError && e.status === 409))) inspect(previewItem);
      }
    } finally {
      if (current(signal)) adding = false;
    }
  }
</script>

<Dialog title={editing ? 'Edit scans' : 'Add spectra'} on:cancel={() => dispatch('close')}>
  <svelte:fragment slot="heading">
    {#if release}
      <div class="choices">
        <button aria-pressed={!library} {disabled} on:click={() => library = false}>Scans</button>
        <button aria-pressed={library} disabled={disabled || blocked} on:click={() => library = true}>Library</button>
      </div>
    {:else}<span class="tab">Scans</span>{/if}
    <div class="choices quantity">
      <button disabled={quantityLocked} aria-pressed={region === 'R1'} on:click={() => region = 'R1'}>Raman</button>
      <button disabled={quantityLocked} aria-pressed={region === 'R123'} on:click={() => region = 'R123'}>Fluorescence</button>
    </div>
  </svelte:fragment>
  <div class="picker">
    {#if library && release}
      <LibrarySearch releaseId={release} modality={region==='R1' ? 'raman' : 'fluorescence'}
        selected={references} selectable {disabled} on:toggle={e => toggleReference(e.detail)}
        on:change={e => referenceLevel(e.detail)} />
    {/if}
    <section aria-label="Scans" hidden={library}>
      {#if launch}
        <LinkedSelections {launch} on:stage={e => stage(e.detail)} on:status={e => linkedStatus(e.detail)} />
      {/if}
      <form class="filters" on:submit|preventDefault={() => list(0)} on:input={scheduleSearch}>
        <label>Target<input placeholder="All targets" type="search" bind:this={targetField}
            bind:value={filters.target} {disabled} /></label>
        <label>Scan name<input placeholder="Exact name" type="search" bind:value={filters.name} {disabled} /></label>
        <label>Sol from<input placeholder="Any" inputmode="numeric" bind:value={filters.from} {disabled} /></label>
        <label>Sol to<input placeholder="Any" inputmode="numeric" bind:value={filters.to} {disabled} /></label>
        <label>Type
          <select bind:value={filters.type} {disabled} on:change={scheduleSearch}>
            <option value="">All</option>
            <option value="detail">Detail</option>
            <option value="survey">Survey</option>
            <option value="line">Line</option>
            <option value="HDR">HDR</option>
          </select>
        </label>
        <button type="submit" hidden {disabled}>Search</button>
      </form>
      <div class="summary">
        {#if !editing}<label><input type="checkbox" checked={!!bulk} disabled={disabled || loading || (!total && !bulk)}
            on:change={selectAll} /> Select {bulk?.ids.length ?? total} {(bulk?.ids.length ?? total) === 1 ? 'scan' : 'scans'}</label>{/if}
        <span aria-live="polite">{loading ? 'Pending' : total + (total === 1 ? ' result' : ' results')}</span>
      </div>
      <div class:limited={combining}>
      <div class="columns headings">
        <span></span><span>Sol</span><span>Target</span><span>Scan</span><span>Type</span><span>Points</span>
      </div>
      {#each scans as item (item.id)}
        {@const open = expanded?.scan.id === item.id}
        {@const count = groups.find(g => !g.bulk && g.scan.id === item.id)?.indices.length ?? 0}
        {@const whole = selectedScans.some(g => g.scan.id === item.id)}
        <button class="columns scan" class:open aria-expanded={open}
          {disabled} on:click={() => combining ? toggleMember(item.id) : expand(item.id)}>
          <span aria-hidden="true">{whole ? '✓' : open ? '⌄' : '›'}</span>
          <span>{item.sol_number}</span><span>{item.target || 'Unnamed target'}</span>
          <span>{item.scan_name}</span><span>{item.scan_type || '—'}</span>
          <span>{#if count}<span class="badge">{count} selected</span>{/if}{item.n_points}</span>
        </button>
        {#if open && expanded}
          <div class="expanded">
            <div class="mode">
              <div class="choices">
                <button aria-pressed={mode === 'each'} {disabled} on:click={() => changeMode('each')}>Each point</button>
                <button aria-pressed={mode === 'subset'} {disabled} on:click={() => changeMode('subset')}>Point average</button>
                <button aria-pressed={mode === 'scan'}
                  disabled={disabled || groups.some(g => g.bulk && g.scan.id === item.id)}
                  on:click={() => changeMode('scan')}>Scan average</button>
              </div>
              {#if mode !== 'scan'}
              <label>Points
                <input value={pointField} aria-invalid={!!pointError} aria-describedby="indices" {disabled}
                  on:input={e => editPoints(e.currentTarget.value)} />
              </label>
              {/if}
            </div>
            {#if mode !== 'scan'}
            <div class="points">
              {#each expanded.points as point}
                <button class="btn-secondary" aria-pressed={points.includes(point.point_index)}
                  aria-label={'Point ' + point.point_index} {disabled}
                  on:click={() => toggle(point.point_index)}>{point.point_index}</button>
              {/each}
            </div>
            {/if}
            <div class="details">
              {#if mode !== 'scan'}<span id="indices">Enter point indices or ranges, for example 0, 4–6, 9.</span>{/if}
              <span>Class {item.scan_class} &nbsp; / &nbsp; Product role {expanded.scan.product_role || '—'}</span>
              <span>{expanded.scan.data_source || '—'} &nbsp; / &nbsp; ID {item.id}</span>
            </div>
            {#if pointError}<p role="alert">{pointError}</p>{/if}
          </div>
        {/if}
      {/each}
      </div>
      <div class="paging">
        <span>Page {Math.floor(offset / pageSize) + 1} of {Math.max(1, Math.ceil(total / pageSize))}</span>
        <button class="btn-secondary btn-sm" disabled={loading || disabled || !offset}
          on:click={() => list(offset - pageSize)}>Previous</button>
        <button class="btn-secondary btn-sm" disabled={loading || disabled || offset + pageSize >= total}
          on:click={() => list(offset + pageSize)}>Next</button>
      </div>
      {#if combining}
        {#if evidence?.warnings.length}
          <div class="warning" aria-live="polite">{evidence.warnings.join(' ')}</div>
        {/if}
        <GroupOptions scans={selectedScans} bind:option={groupOption} bind:average={groupAverage}
          bind:cleaning {disabled} on:remove={e => remove(e.detail)}
          on:member={e => memberAverage(e.detail.scan, e.detail.average)} />
      {:else if bulk}
        <div class="within">
          <strong>Within each scan</strong>
          <AverageControls value={within} {disabled} on:change={e => changeWithin(e.detail)} />
        </div>
      {/if}
    </section>
    <aside aria-label="Selected">
      <h3>Selected <span class="badge" aria-live="polite">{items.length} {items.length === 1 ? 'spectrum' : 'spectra'}</span></h3>
      {#if !editing && (selectedScans.length >= 2 || combining)}
        <label class="combine"><input type="checkbox" checked={combining} {disabled} on:change={toggleGroup} />Average scans</label>
      {/if}
      {#if combining}
        <div class="card card-body group">
          <strong>{selectedScans[0]?.scan.target || 'Unnamed target'} · {selectedScans.length} scans</strong>
          {#if evidence}
            <GroupDetails info={evidence.selection} />
          {:else if combined && !previewError}<p>Pending</p>{/if}
        </div>
      {/if}
      {#each groups.filter(g => !combining || g.mode !== 'scan') as group (group.scan.id + (group.bulk ? '-bulk' : '') + (group.linkIndex ?? ''))}
        {@const item = groupSelections(group, region)[0]}
        <div class="card card-body" class:bulk={group.bulk} class:linked={group.linkIndex !== undefined}>
          <button class="remove" {disabled} aria-label={'Remove selection for sol ' + group.scan.sol_number}
            on:click={() => remove(group)}>×</button>
          <strong>{group.scan.target || 'Unnamed target'}</strong>
          <p>Sol {group.scan.sol_number} &nbsp; / &nbsp; {group.scan.scan_name}</p>
          {#if group.linkIndex !== undefined && inspected[selectionKey(item)]?.path}
            <p>Starting level · {inspected[selectionKey(item)].path.join(' → ')}</p>
          {/if}
          {#if group.mode === 'each'}
          <div class="chosen">Points
            {#each group.indices as index}
              <button {disabled} aria-label={'Preview point ' + index + ' on sol ' + group.scan.sol_number}
                on:click={() => inspect(pointSelection(group.scan, index, region))}>{index}</button>
            {/each}
          </div>
          {:else}
            <button class="inspect" {disabled} on:click={() => inspect(item)}>
              {group.mode === 'scan' ? 'Scan average · ' + group.scan.n_points + ' points' : 'Points ' + group.indices.join(', ')}
            </button>
            {#if !group.bulk}
              <AverageControls value={group.average} {disabled} on:change={e => changeAverage(group, e.detail)} />
            {/if}
            {#if inspected[selectionKey(item)]}
              <div class="evidence"><AverageSummary result={inspected[selectionKey(item)]} preview /></div>
            {/if}
          {/if}
        </div>
      {/each}
      {#each references as choice (choice.item.trace_revision_id)}
        {@const item = choice.item}
        <div class="card card-body reference">
          <button class="remove" {disabled} aria-label={'Remove '+item.sample_name+' '+referenceKey(item)}
            on:click={() => toggleReference(choice)}>×</button>
          <strong>{item.sample_name}</strong>
          <p>{item.instrument || 'Unstated'} &nbsp;/&nbsp; {item.sample_form || 'Unstated'} &nbsp;/&nbsp; {referenceKey(item)}</p>
          <p class="basis">{referenceLevels[choice.level]}</p>
        </div>
      {/each}
      {#if groups.some(g => g.linkIndex !== undefined)}<p>No fit or display settings are transferred.</p>
      {:else if groups.length && !references.length && groups.every(g => g.mode === 'each')}<p>Each point will be a separate curve.</p>{/if}
      {#if previewItem && !library}
        {@const previewName = previewItem.source.kind === 'point' ? 'Point preview' : 'Average preview'}
        <section class="card preview" aria-label={previewName} aria-live="polite">
          <div class="card-header">
            <strong>{previewName}</strong>
            <span>{#if previewItem.source.kind === 'group'}{selectedScans.length} scans{:else}Sol {previewItem.scan?.sol_number}{/if}{#if previewItem.source.kind === 'point'} &nbsp; / &nbsp; Point {previewItem.source.point_index}{/if}
              {#if preview} &nbsp; / &nbsp; {preview.path.join(' → ')}{/if}</span>
          </div>
          {#if previewError}
            <div class="card-body">
              <span role="alert">{previewError}</span>
              <button class="btn-secondary btn-sm" {disabled} on:click={() => inspect(previewItem, true)}>Retry</button>
            </div>
          {:else if preview}
            {#key preview}<Preview result={preview} />{/key}
          {:else}
            <div class="card-body">Pending</div>
          {/if}
        </section>
      {/if}
    </aside>
  </div>
  <svelte:fragment slot="footer">
    <div class="status" aria-live="polite">
      {#if !editing && !launch && !items.length && !disabled && !error}
        <button class="open-file" on:click={() => dispatch('openFile')}>Open a comparison file</button>
      {/if}
      {#if error}
        <span role="alert">{error}</span>
        {#if retry}<button class="btn-secondary btn-sm" on:click={retry}>Retry</button>{/if}
      {:else if reviewNeeded}
        Review the contributing points and trimming before adding.
      {:else if disabled}
        {$processingNotice?.message ?? 'Pending'}
      {:else if items.length}
        {@const count = new Set(groups.map(g => g.scan.id)).size}
        {#if groups.some(g => g.scan.synthetic)}Synthetic {count === 1 ? 'sample' : 'samples'} &nbsp; · &nbsp; {/if}
        {#if count}{pointCount} {pointCount === 1 ? 'point' : 'points'} from {count} {count === 1 ? 'scan' : 'scans'}{/if}
        {#if references.length}{count ? ' · ' : ''}{references.length} {references.length === 1 ? 'reference' : 'references'}{/if}
      {/if}
    </div>
    <button class="btn-secondary" on:click={() => dispatch('close')}>Cancel</button>
    <button class="btn-primary" on:click={add} disabled={disabled || !items.length || invalid}>
      {editing ? 'Apply' : 'Add ' + items.length}
    </button>
  </svelte:fragment>
</Dialog>

<style>
  .open-file { background: none; color: #1d4ed8; font-size: 0.86rem; padding: 5px 0; }
  .reference p { margin-top: 6px; }
  .reference .basis { color: #1d4ed8; }
  .picker { display: grid; grid-template-columns: minmax(0, 2.04fr) minmax(300px, 1fr); min-height: min(72vh, 660px); }
  .tab { background: var(--color-primary); color: white; padding: 5px 19px; border-radius: 5px; font-weight: 600; font-size: 0.85rem; }
  .quantity { margin-left: auto; margin-right: 10px; color: #475569; font-size: 0.9rem; }
  section[aria-label=Scans], aside { padding: 22px; min-width: 0; }
  aside { background: var(--color-background); border-left: 1px solid var(--color-border); }
  h3 { font-size: 1rem; margin-bottom: 16px; }
  h3 span { margin-left: 10px; color: #1d4ed8; background: var(--color-primary-light); }
  .columns { display: grid; grid-template-columns: 14px 9% 1fr 1.1fr 11% 16%; gap: 8px; padding: 11px 10px; font-size: 0.85rem; text-align: left; align-items: center; }
  .columns span { overflow-wrap: anywhere; min-width: 0; }
  .columns span:last-child { text-align: right; }
  .summary, .headings, .paging, p, .mode, .chosen, .status { color: #475569; font-size: 0.85rem; }
  .headings { font-weight: 600; background: var(--color-background); }
  .summary { display: flex; align-items: center; justify-content: space-between; margin-bottom: 12px; }
  .summary label { display: flex; align-items: center; gap: 8px; cursor: pointer; }
  .summary input { width: 16px; height: 16px; margin: 0; accent-color: var(--color-primary); }
  .choices { display: flex; flex-wrap: wrap; gap: 2px; border: 1px solid var(--color-border); border-radius: 6px; background: #f1f5f9; padding: 2px; }
  .choices button { font-size: 0.83rem; padding: 6px 12px; background: transparent; color: #475569; }
  .quantity button[aria-pressed=true] { opacity: 1; }
  .choices button[aria-pressed=true] { background: var(--color-primary); color: white; font-weight: 600; }
  .inspect { margin-top: 8px; padding: 0; background: transparent; color: #1d4ed8; font-size: 0.85rem; }
  .combine { display: flex; align-items: center; gap: 8px; margin-bottom: 10px; font-size: 0.92rem; cursor: pointer; }
  .combine input { margin: 0; width: 16px; height: 16px; accent-color: var(--color-primary); }
  .group { display: grid; gap: 8px; }
  .warning { padding: 10px 12px; margin-top: 12px; line-height: 1.6; color: #92400e; background: #fffbeb; border-radius: 4px; font-size: 0.82rem; }
  .within { margin-top: 20px; max-width: 380px; }
  .evidence { margin-top: 10px; }
  .scan { color: var(--color-text); background: white; border-radius: 0; width: 100%; border-bottom: 1px solid var(--color-border); min-height: 40px; font-weight: 400; }
  .scan > span:first-child, .scan > span:nth-child(4) { color: #1d4ed8; }
  .scan > span:first-child { font-size: 1.1rem; }
  .scan span:nth-child(5) { text-transform: capitalize; }
  .scan:hover:not(:disabled), .scan.open { background: #eff6ff; }
  .scan > span:last-child { display: flex; gap: 6px; align-items: center; justify-content: flex-end; }
  .scan .badge { color: #1d4ed8; background: var(--color-primary-light); padding: 2px 6px; font-size: 0.74rem; }
  .filters { display: grid; grid-template-columns: 1.6fr 1.5fr 0.8fr 0.8fr 1.2fr; gap: 10px; margin-bottom: 12px; }
  label { min-width: 0; margin: 0; color: #475569; font-size: 0.82rem; }
  label input, label select { width: 100%; margin-top: 4px; min-width: 0; height: 33px; background: white; border: 1px solid var(--color-border-strong); border-radius: 5px; padding: 6px 8px; font: inherit; color: var(--color-text); }
  .mode label { display: flex; gap: 10px; align-items: center; }
  .mode input { width: 160px; margin-top: 0; font-family: var(--font-mono); }
  .details { display: flex; flex-wrap: wrap; gap: 4px 12px; justify-content: space-between; color: #52637a; font-size: 0.79rem; margin-top: 10px; overflow-wrap: anywhere; }
  .linked { background: #eff6ff; border-color: #bfdbfe; }
  .bulk { padding-block: 10px; }
  .bulk p, .bulk .inspect { margin-top: 4px; }
  .card + .card { margin-top: 10px; }
  .preview { margin-top: 16px; overflow: hidden; }
  .preview .card-header { padding: 10px 13px; display: flex; gap: 6px; justify-content: space-between; align-items: baseline; flex-wrap: wrap; font-size: 0.85rem; }
  .preview .card-header span { font-size: 0.79rem; color: #475569; font-weight: 400; }
  @media (min-width: 1025px) {
    aside { position: sticky; align-self: start; top: 0; max-height: calc(92vh - 130px); min-height: min(72vh, 660px); overflow: auto; }
  }
  @media (max-width: 715px) {
    .filters { grid-template-columns: repeat(2, minmax(0,1fr)); }
    .columns { font-size: 0.78rem; grid-template-columns: 10px minmax(32px,11%) minmax(0,1fr) minmax(0,1.1fr) minmax(39px,13%) 42px; padding-inline: 2px; gap: 4px; }
    .scan .badge { display: none; }
    .quantity { margin-right: 0; }
  }
  @media (max-width: 520px) {
    .quantity { order: 1; margin-left: 0; }
    .tab { margin-right: auto; }
    .scan > span:nth-child(4) { overflow-wrap: anywhere; }
  }
  .expanded { border-left: 3px solid var(--color-primary); padding: 12px 16px 16px; background: #f8faff; }
  .points, .mode, .paging, .chosen { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .mode { justify-content: space-between; margin-bottom: 12px; }
  .points button, .chosen button { font-family: var(--font-mono); font-size: 0.85rem; min-width: 33px; padding: 7px 8px; }
  .points button[aria-pressed=true] { background: var(--color-primary); color: white; border-color: var(--color-primary); }
  .chosen button { background: #eff6ff; color: #1d4ed8; min-width: 24px; padding: 3px 7px; border-radius: 4px; }
  .paging, p, .chosen { margin-top: 12px; }
  .limited { max-height: 195px; overflow-y: auto; }
  .limited .headings { position: sticky; top: 0; }
  .paging span, .status { margin-right: auto; }
  .remove { background: transparent; color: #475569; float: right; padding: 0 2px; font-size: 1.1rem; }
  aside, .status { overflow-wrap: anywhere; }
  [role=alert] { color: var(--color-error); }
  @media (max-width: 1024px) {
    .picker { display: block; }
    aside { border-left: 0; border-top: 1px solid var(--color-border); }
    section[aria-label=Scans], aside { padding: 14px; }
  }
</style>
