// Rounding a ratio up to the cutoff would contradict the fit decision.
export function hydrationRatio(value: number | null, threshold: number): string {
  if (value === null) return 'unavailable';
  const rounded = value.toFixed(2);
  return value < threshold && Number(rounded) >= threshold ? `< ${threshold}` : rounded;
}
