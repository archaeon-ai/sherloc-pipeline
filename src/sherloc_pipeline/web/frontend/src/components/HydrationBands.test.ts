import { fireEvent, render, screen, within } from '@testing-library/svelte';
import { expect, it } from 'vitest';
import type { Peak } from '../lib/types';
import PeakTable from './PeakTable.svelte';

it('keeps the batch decision beside the right O-H band after sorting', async () => {
  const peaks = [3600, 3200].map((center_cm1) => ({
    center_cm1, fwhm_cm1: 60, amplitude: 32, snr: 9, fit_modality: 'hydration', quality: 'pass',
  } as Peak));
  const hydrationBands = [
    { center_cm1: 3600, kept: false, reasons: ['O-H not measured'] },
    { center_cm1: 3200, kept: true, reasons: [] },
  ];
  const { rerender } = render(PeakTable, { props: { peaks, hydrationBands } });
  const decision = (center: string) => within(screen.getByText(center).closest('tr')!);
  for (let i = 0; i < 2; i++) {
    expect(decision('3600.0').getByText('Would reject')).toHaveAttribute('title', 'O-H not measured');
    expect(decision('3600.0').getByText('pass')).toBeVisible();
    expect(decision('3200.0').getByText('Would store')).toBeVisible();
    expect(decision('3200.0').getByText('Would store')).toHaveClass('badge-info');
    expect(decision('3600.0').getByText('Would reject')).toHaveClass('badge-warning');
    await fireEvent.click(screen.getAllByRole('columnheader')[0]);
  }
  await rerender({ peaks, hydrationBands: undefined });
  expect(screen.getByText('Quality')).toBeVisible();
  expect(screen.queryByText('Would reject')).toBeNull();
});

it('limits the higher-contrast labels to O-H batch decisions', () => {
  const peak = {
    center_cm1: 3400, fwhm_cm1: 120, amplitude: 40, snr: 8,
    fit_modality: 'hydration', quality: 'review', mineral_assignment: 'OH_stretch',
  } as Peak;
  const band = { center_cm1: 3400, kept: true, reasons: [] };
  render(PeakTable, { props: { peaks: [peak], hydrationBands: [band] } });
  expect(screen.getByText('Would store')).toHaveClass('batch-decision');
  expect(screen.getByText('review')).not.toHaveClass('batch-decision');
  expect(screen.getByText('OH_stretch')).not.toHaveClass('batch-decision');
});
