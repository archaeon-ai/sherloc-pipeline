<script lang="ts">
  import { createEventDispatcher, onMount } from 'svelte';
  import { ApiError } from '../../lib/api';
  import { parseComparisonLink, resolveComparisonLink, type LinkItem } from '../../lib/compareLink';
  import type { Pending } from '../../lib/compareSelection';
  import type { ScanListItem } from '../../lib/types';
  import { sessionGeneration } from '../../lib/stores';

  export let launch: string;
  const dispatch = createEventDispatcher<{
    stage: Pending;
    status: { busy: boolean; blocked: boolean; ready: boolean };
  }>();
  const generation = sessionGeneration;
  const controller = new AbortController();
  const signal = controller.signal;
  type Issue = { position: number; matches?: ScanListItem[]; message?: string };
  let items: LinkItem[] = [];
  let issues: Issue[] = [];
  let busy = true;

  function current() {
    return !signal.aborted && generation === sessionGeneration;
  }

  function status(loading: boolean) {
    busy = loading;
    dispatch('status', { busy, blocked: !!issues.length, ready: !busy && (!!items.length || !issues.length) });
  }

  function remove(position: number) {
    issues = issues.filter(issue => issue.position !== position);
    status(false);
  }

  async function resolve(position: number, choice?: string) {
    let issue: Issue | undefined;
    try {
      const value = await resolveComparisonLink(items[position], signal, choice);
      if (!current()) return;
      if ('matches' in value) issue = { position, matches: value.matches };
      else dispatch('stage', { ...value.pending, linkIndex: position });
    } catch (e) {
      if (!current()) return;
      const message = e instanceof Error && !(e instanceof ApiError)
        ? e.message : 'Scan unavailable in this tier.';
      issue = { position, message };
    }
    issues = issues.filter(previous => previous.position !== position);
    if (issue) issues = [...issues, issue];
  }

  async function choose(position: number, id?: string) {
    status(true);
    await resolve(position, id);
    if (current()) status(false);
  }

  async function start() {
    try {
      items = parseComparisonLink(launch);
    } catch (e) {
      issues = [{ position: -1, message: (e as Error).message }];
    }
    for (let i = 0; i < items.length && current(); i++) await resolve(i);
    if (current()) status(false);
  }

  onMount(() => {
    void start();
    return () => controller.abort();
  });
</script>

{#if busy}<p role="status">Looking up scan…</p>{/if}
{#each issues as issue (issue.position)}
  <div class="issue">
    <button class="remove" aria-label="Remove unavailable selection"
      disabled={busy} on:click={() => remove(issue.position)}>×</button>
    {#if issue.matches}
      <p>More than one scan matches this name and sol. Choose a scan to open.</p>
      {#each issue.matches as scan (scan.id)}
        <button class="btn-secondary" disabled={busy} on:click={() => choose(issue.position, scan.id)}>
          {scan.target || 'Unnamed target'} · {scan.scan_name} · Sol {scan.sol_number}
          · {scan.n_points} points · {scan.scan_class} · {scan.scan_type || '—'}
          <br />{scan.scan_id} · ID {scan.id}
        </button>
      {/each}
    {:else}
      <p role="alert">{issue.message}</p>
      {#if issue.position >= 0}
        <button class="btn-secondary btn-sm" disabled={busy} on:click={() => choose(issue.position)}>Retry</button>
      {/if}
    {/if}
  </div>
{/each}

<style>
  .issue { padding: 10px 14px; margin-bottom: 12px; border-radius: 6px; background: #fffbeb; color: #92400e; }
  .issue p { font-size: 0.9rem; }
  .remove { float: right; padding: 0 4px; background: none; font-size: 1.2rem; }
  .btn-secondary { margin-top: 8px; text-align: left; overflow-wrap: anywhere; }
</style>
