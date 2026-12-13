import { describe, expect, it, vi, beforeEach } from 'vitest';
import { render, waitFor } from '@testing-library/svelte';
import type { StoredBandsResponse } from '../lib/types';

const { getStoredBands } = vi.hoisted(() => ({ getStoredBands: vi.fn() }));
vi.mock('../lib/api', async (orig) => ({ ...(await orig<typeof import('../lib/api')>()), getStoredBands }));

import StoredBandsPanel from './StoredBandsPanel.svelte';

const RESPONSE: StoredBandsResponse = {
  schema_version: '1.0.0', scan_id: 'scan-1', point_index: 4, display_min_snr: 3, assessment_recorded: false,
  note: 'The store does not record whether a domain was assessed at a point.',
  bands: [{
    fit_modality: 'hydration', center_cm1: 3400, amplitude: 10, fwhm_cm1: 200, area: null, snr: 4,
    fit_quality: 0.6, mineral_assignment: 'OH_str', kept_by: 'both', aicc_gain: 12, step_p: 0.001,
    fwhm_at_cap: false, cr_mask_review: false, shown: true,
  }],
};

describe('StoredBandsPanel', () => {
  beforeEach(() => getStoredBands.mockReset());

  it('lists the stored bands, names the assessment gap and draws the linked domain', async () => {
    getStoredBands.mockResolvedValue(RESPONSE);
    const x = Array.from({ length: 300 }, (_, i) => 2500 + i * 5);
    const { getByTestId, container } = render(StoredBandsPanel, {
      props: { scanId: 'scan-1', pointIdx: 4, wavenumber: x, intensity: x.map(() => 100), linkDomain: 'hydration' },
    });
    await waitFor(() => expect(getByTestId('stored-bands-panel').textContent).toContain('hydration: 1 stored band'));
    const text = getByTestId('stored-bands-panel').textContent!;
    expect(getStoredBands).toHaveBeenCalledWith('scan-1', 4);
    expect(text).toContain('kept by AICc and F-test');
    expect(text).toContain('does not record whether a domain was assessed');
    expect(text).toContain('minerals: 0 stored bands');
    expect((container.querySelector('#sb-draw') as HTMLSelectElement).value).toBe('hydration');
  });

  it('shows nothing on an average view', () => {
    const { queryByTestId } = render(StoredBandsPanel, { props: { scanId: 'scan-1', pointIdx: null } });
    expect(queryByTestId('stored-bands-panel')).toBeNull();
    expect(getStoredBands).not.toHaveBeenCalled();
  });
});
