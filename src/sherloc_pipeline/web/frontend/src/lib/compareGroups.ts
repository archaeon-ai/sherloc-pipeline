import { defaultAverage, groupSelections, selectionKey, validAverage, type Pending, type Selection } from './compareSelection';
import type { Average, ComparisonRow, GroupOption, GroupSource, Region, RowResult } from './compareTypes';

export const optionLabels = { all_points: 'All points', scan_averages: 'Mean of scan averages' };
export const methodLabels = { mean: 'Mean', median: 'Median', trim_mean: 'Trimmed mean' };
export type Cleaning = 'ml' | 'none';

export function maskChoice(scans: Pending[]): Cleaning | undefined {
  const methods = new Set(scans.map(s => s.scan.ml_mask_count && s.scan.data_source !== 'pds4' ? 'ml' : 'none'));
  return methods.size === 1 ? methods.values().next().value : undefined;
}

export function combinedSelection(
  scans: Pending[], region: Region, option: GroupOption, average: Average, cleaning?: Cleaning,
): Selection | null {
  if (scans.length < 2 || !cleaning || !scans.every(g => g.mode === 'scan')) return null;
  const memberScans = scans.map(({ scan }) => scan);
  let source: GroupSource;
  if (option === 'all_points') {
    if (!validAverage(average)) return null;
    source = { kind: 'group', option, members: memberScans.map(({ id }) => ({ id })), average };
  } else {
    if (!scans.every(g => validAverage(g.average))) return null;
    source = {
      kind: 'group', option,
      members: scans.map(g => ({ kind: 'scan', id: g.scan.id, average: g.average })),
    };
  }
  return {
    scan: memberScans[0], memberScans, source,
    recipe: { region, despike_method: cleaning, level: 'norm' },
  };
}

export function stagedGroups(groups: Pending[], region: Region, combined: Selection | null) {
  const items = new Map<string,Selection>();
  for (const group of groups) {
    const entry = combined && group.mode === 'scan' ? [combined] : groupSelections(group,region);
    for (const selection of entry) items.set(selectionKey(selection), selection);
  }
  return [...items.values()];
}

export function editMembers(row: ComparisonRow): Pending[] {
  const { source } = row.request;
  if (source.kind !== 'group' || !row.memberScans) return [];
  return row.memberScans.map((scan,i) => ({
    scan, indices: [], mode: 'scan',
    average: source.option === 'all_points' ? source.average : source.members[i]?.average ?? defaultAverage,
  }));
}

export function groupMethod(info: RowResult['selection']): string {
  if (!info.option) return '';
  const methods = info.average ? [info.average.method] : info.members?.map(m => m.average!.method) ?? [];
  const labels = [...new Set(methods)].map(key => methodLabels[key]);
  return [optionLabels[info.option], ...labels].join(' · ');
}

export function memberText(info: RowResult['selection']): string[] {
  return info.members?.map(member => [
    'Sol ' + member.sol, member.scan_name, member.n_used + ' points',
    ...(member.average ? [methodLabels[member.average.method]] : []),
    member.shots_per_point === null ? 'Shots unavailable' : member.shots_per_point + ' shots per point',
  ].join(' · ')) ?? [];
}
