import { writable } from 'svelte/store';
import type { ComparisonRow, ExportRequest } from './compareTypes';

export interface Comparison {
  revision: number;
  rows: ComparisonRow[];
  activeId: string;
}

function empty(): Comparison {
  return { revision: 0, rows: [], activeId: '' };
}

// Retained across page navigation in this tab, cleared at the session boundary.
export const comparison = writable<Comparison>(empty());

export function clearComparison() {
  comparison.set(empty());
}

export function exportRequest(state: Comparison): ExportRequest {
  return {
    revision: state.revision,
    rows: state.rows.map(({ request, result }) => ({
      request: { ...request, expected_source_digest: result.source_digest },
      result_digest: result.result_digest,
    })),
    display: { active_id: state.activeId },
    outputs: [{ format: 'svg' }],
  };
}
