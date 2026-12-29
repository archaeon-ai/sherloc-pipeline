import { expect, it } from 'vitest';
import { parsePoints, scanFilters, searchParams } from './compareSelection';

it('preserves zero and first occurrence order across overlapping inclusive ranges', () => {
  const points = new Set([0, 1, 2, 4, 5, 6, 9]);
  expect(parsePoints('0 , 4 – 6, 9, 5, 0-2', points)).toEqual([0, 4, 5, 6, 9, 1, 2]);
  expect(parsePoints('2–2, 0', points)).toEqual([2, 0]);
  expect(parsePoints(' ', points)).toEqual([]);
});

it.each(['0,', ',0', '0,,1', '4-1', '3', '1-4', '2.0', '0-', '-1', '1e3', '0-9007199254740993'])(
  'rejects malformed or unavailable input %s', text => {
    expect(() => parsePoints(text, new Set([0,1,2,4,5,6]))).toThrow();
  },
);

it('checks sparse endpoints before expanding a range', () => {
  expect(() => parsePoints('0-2000000000', new Set([0, 2000000000]))).toThrow(/unavailable/);
});

it('inherits only target, sol and type and uses exact names and stable paging', () => {
  const filters = scanFilters({ target: 'Synthetic_A%', sol: '0', scan_type: 'detail', offset: '100',
    scan_class: 'primary', has_fitted_peaks: 'true', scan_name: 'not inherited' });
  expect(searchParams({ ...filters, name: 'Name + A' }, 50)).toEqual({
    sol_from: 0, sol_to: 0, target: 'Synthetic_A%', literal_target: true, scan_type: 'detail',
    scan_name: 'Name + A', offset: 50, limit: 50, sort_by: 'sol', sort_order: 'asc',
  });
  for (const from of ['2', 'x', '-1', '0.5']) {
    expect(() => searchParams({ ...filters, from }, 0)).toThrow(/Sol/);
  }
});
