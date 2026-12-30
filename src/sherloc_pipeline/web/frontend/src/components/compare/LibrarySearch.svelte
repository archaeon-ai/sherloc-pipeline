<script lang="ts">
  import { createEventDispatcher, onDestroy } from 'svelte';
  import { searchComparisonReferences } from '../../lib/api';
  import { discardRefusedReference } from '../../lib/compareStore';
  import { sessionGeneration } from '../../lib/stores';
  import type { ComparisonReference, ReferenceModality, ReferenceQuery, ReferenceRole } from '../../lib/types';
  import type { ReferenceLevel as Level } from '../../lib/types';
  import { referenceKey, type ReferenceChoice } from '../../lib/compareReferences';
  import ReferenceLevel from './ReferenceLevel.svelte';
  import ReferenceDetails from './ReferenceDetails.svelte';

  export let releaseId: string;
  export let modality: ReferenceModality;
  export let selected: ReferenceChoice[] = [];
  export let selectable = false;
  export let disabled = false;
  const dispatch = createEventDispatcher<{ toggle:ReferenceChoice; change:ReferenceChoice }>();
  let levels: Record<string,Level> = {};
  function change(item: ComparisonReference, level: Level) {
    levels = { ...levels, [item.trace_revision_id]:level };
    dispatch('change',{item,level});
  }
  function toggle(item: ComparisonReference, level: Level) {
    expanded=item.trace_revision_id;
    dispatch('toggle',{item,level});
  }

  const generation = sessionGeneration;
  let sample = '';
  let instrument = '';
  let form = '';
  let role: ReferenceRole | '' = '';
  let pending = false;
  let error = false;
  let expanded = '';
  let items: ComparisonReference[] = [];
  let instruments: string[] = [], forms: string[] = [];
  let cursor: string | undefined;
  let next: string | null = null;
  let history: (string | undefined)[] = [];
  let timer: ReturnType<typeof setTimeout>;
  let controller: AbortController | undefined;

  function current(signal: AbortSignal) {
    return !signal.aborted && sessionGeneration === generation;
  }

  function schedule(query: ReferenceQuery) {
    controller?.abort();
    clearTimeout(timer);
    cursor = undefined;
    next = null;
    history = [];
    items = [];
    expanded = '';
    error = false;
    pending = true;
    timer = setTimeout(() => load(query),250);
  }

  async function load(query: ReferenceQuery, after?: string) {
    controller?.abort();
    controller = new AbortController();
    const { signal } = controller;
    pending = true;
    error = false;
    cursor = after;
    items = [];
    next = null;
    try {
      const page = await searchComparisonReferences({...query,cursor},signal);
      if (!current(signal)) return;
      items = page.items;
      expanded = items.length === 1 ? items[0].trace_revision_id : '';
      next = page.next_cursor;
      instruments = [...new Set([...instruments,...items.flatMap(r => r.instrument ? [r.instrument] : [])])].sort();
      forms = [...new Set([...forms,...items.flatMap(r => r.sample_form ? [r.sample_form] : [])])].sort();
    } catch (e) {
      discardRefusedReference({ kind:'reference',release_id:query.release_id },e);
      if (current(signal)) error = true;
    } finally {
      if (current(signal)) pending = false;
    }
  }

  function forward() {
    if (!next || pending) return;
    history = [...history,cursor];
    void load(query,next);
  }

  function previous() {
    if (!history.length || pending) return;
    const target = history.at(-1);
    history = history.slice(0,-1);
    void load(query,target);
  }

  $: query = {
    release_id:releaseId,modality,limit:25,q:sample.trim(),instrument:instrument.trim(),
    form:form.trim(),role:role || undefined,
  };
  $: schedule(query);
  onDestroy(() => { clearTimeout(timer); controller?.abort(); });
</script>

<section aria-label="Library">
  <div class="filters">
    <label>Sample<input type="search" maxlength="160" bind:value={sample} /></label>
    <label>Instrument<input list="comparison-instruments" maxlength="160" placeholder="All" bind:value={instrument} /></label>
    <datalist id="comparison-instruments">
      {#each instruments as option}<option value={option}></option>{/each}
    </datalist>
    <label>Form<input list="comparison-forms" maxlength="160" placeholder="All" bind:value={form} /></label>
    <datalist id="comparison-forms">
      {#each forms as option}<option value={option}></option>{/each}
    </datalist>
    <label>Source
      <select bind:value={role}>
        <option value="">Either</option>
        <option value="source_mean">Mean</option>
        <option value="measurement">Individual</option>
      </select>
    </label>
  </div>
  <div class="summary" aria-live="polite">
    {#if pending}<span>Pending</span>
    {:else if error}<span role="alert">Unavailable</span><button class="btn-secondary btn-sm" on:click={() => load(query,cursor)}>Retry</button>
    {:else}<strong>{items.length} compatible {items.length === 1 ? 'result' : 'results'}</strong>{/if}
    <span>{modality === 'raman' ? 'Raman shift (cm⁻¹)' : 'Wavelength (nm)'}</span>
  </div>
  {#each items as item (item.trace_revision_id)}
    {@const open = expanded === item.trace_revision_id}
    {@const choice = selected.find(r => r.item.trace_revision_id === item.trace_revision_id)}
    {@const level = choice?.level ?? levels[item.trace_revision_id] ?? 'supplied'}
    <div class="record" class:open>
      <div class="heading">
      {#if selectable}
        <input type="checkbox" aria-label={'Select '+item.sample_name+' '+referenceKey(item)}
          checked={!!choice} {disabled} on:change={() => toggle(item,level)} />
      {/if}
      <button class="entry" aria-expanded={open} on:click={() => expanded = open ? '' : item.trace_revision_id}>
        <strong>{item.sample_name}</strong>
        <span>{item.instrument || 'Unstated'} &nbsp;/&nbsp; {item.sample_form || 'Unstated'} &nbsp;/&nbsp;
          {item.column_role === 'source_mean' ? 'Mean' : 'Individual'}</span>
        <span class="mono">{item.file_id}:{item.trace_index}</span>
      </button>
      </div>
      {#if open}
        <ReferenceDetails {item} />
        {#if selectable}
          <div class="level">
            <ReferenceLevel {item} value={level} {disabled} on:change={e => change(item,e.detail)} />
            <p>Instrument settings and processing may differ from the sample's.</p>
          </div>
        {/if}
      {/if}
    </div>
  {/each}
  {#if history.length || next}
    <div class="paging">
      <button class="btn-secondary btn-sm" disabled={pending || !history.length} on:click={previous}>Previous</button>
      <button class="btn-secondary btn-sm" disabled={pending || !next} on:click={forward}>Next</button>
    </div>
  {/if}
</section>

<style>
  section { padding: 22px; min-width: 0; }
  .filters { display: grid; grid-template-columns: 1.45fr 1.15fr 1fr 1fr; gap: 12px; }
  label { color: #475569; font-size: 0.84rem; font-weight: 600; min-width: 0; margin: 0; }
  input, select { width: 100%; min-width: 0; font-size: 0.86rem; padding: 7px 10px; margin-top: 6px; }
  input::placeholder { color: #475569; opacity: 1; }
  .summary, .paging { display: flex; gap: 10px; align-items: center; color: #475569; font-size: 0.88rem; }
  .summary { margin: 18px 0 12px; }
  .summary span:last-child { margin-left: auto; }
  strong { color: var(--color-text); }
  .record { border: 1px solid var(--color-border); margin-top: 7px; border-radius: 7px; }
  .record.open { border-color: #93c5fd; }
  .heading { display: flex; align-items: center; gap: 0; }
  .heading input { width: 17px; height: 17px; margin: 0 0 0 14px; accent-color: var(--color-primary); flex: none; }
  .open .heading { background: #eff6ff; border-radius: 7px; }
  .level { padding: 12px 16px; border-top: 1px solid var(--color-border); }
  .level p { margin-top: 10px; font-size: 0.82rem; color: #475569; }
  .entry { min-width: 0; display: grid; width: 100%; grid-template-columns: 1fr 1.85fr auto; gap: 12px; text-align: left;
    padding: 12px 16px; align-items: center; color: #475569; background: white; font-size: 0.86rem; font-weight: 400; overflow-wrap: anywhere; }
  .entry strong { font-size: 0.95rem; }
  .entry:hover, .entry[aria-expanded=true] { background: #eff6ff; }
  .mono { font-family: var(--font-mono); }
  .paging { justify-content: flex-end; margin-top: 16px; }
  [role=alert] { color: #92400e; }
  @media(max-width: 700px) {
    section { padding: 14px; }
    .filters { grid-template-columns: repeat(2,minmax(0,1fr)); }
    .entry { grid-template-columns: minmax(0,1fr) auto; padding: 10px; gap: 5px; }
    .entry span:nth-child(2) { grid-row: 2; grid-column: 1/-1; }
  }
</style>
