<script lang="ts">
  import { createEventDispatcher } from 'svelte';
  import { comparison, setFormat } from '../../lib/compareStore';
  import { stack } from '../../lib/compareDisplay';
  import { colorOf, palette, rowLabels, strokes, lineNames, stroke } from '../../lib/compareFormat';
  import type { AxisOptions, ComparisonRow, FigureOptions, FormatDraft, Pattern } from '../../lib/compareTypes';
  import AxisControls from './AxisControls.svelte';

  export let row: ComparisonRow;
  export let draft: FormatDraft | undefined = undefined;
  const dispatch = createEventDispatcher<{ close: void }>();
  const original = $comparison;
  const frame = original.options ?? {};
  const raman = row.request.recipe.region === 'R1';
  const autoStep = stroke(row.paletteSlot,original.mode);
  const index = original.rows.indexOf(row);
  const current = stack(original.rows,original.xRange,original.mode,original.match,frame);
  const otherNames = current.labels.filter((_,i) => i !== index);
  const traceWidth = row.result.defaults?.figure?.trace_width_pt;
  const legendMode = frame.legend_content ?? 'auto';
  let name = row.style?.name ?? row.result.label;
  let color = colorOf(row);
  let colorEdited = !!row.style?.color;
  let scale = current.scales[index] ?? 1;
  let line: Pattern | 'auto' = row.style?.line ?? 'auto';
  let width = row.style?.width_pt ?? traceWidth;
  let x: AxisOptions = {
    ...frame.x_axis,
    ...(original.xRange ? { minimum:original.xRange[0], maximum:original.xRange[1] } : {}),
  };
  let y: AxisOptions = { ...frame.y_axis };
  let reverse = !!frame.reverse_x;
  let legend = frame.legend_position !== 'off';
  let position = legend ? frame.legend_position ?? 'below' : 'below';
  let content = legendMode === 'auto' && original.rows.length <= 6 ? 'names' : legendMode;
  let contentEdited = legendMode !== 'auto';
  let grid = frame.grid ?? 'off';
  let gridLine = frame.grid_line ?? 'solid';
  let failed = false;

  function choose(value: string) {
    color = value;
    colorEdited = true;
  }

  function proposal(label: string, hex: string | undefined, pattern: Pattern | 'auto',
                    points: number | undefined, gain: number, options: FigureOptions): FormatDraft {
    const style = {
      name: label.trim() === row.result.label ? undefined : label.trim(),
      color: hex?.toUpperCase(),
      line: pattern !== 'auto' ? pattern : undefined,
      width_pt: points === traceWidth ? undefined : points,
    };
    const displayScale = original.match || gain === 1 ? undefined : gain;
    const rows = original.rows.map(r => r === row ? { ...row, style, displayScale } : r);
    // Giving up a typed name can free the plain label of another row, which keeps the name it has.
    const labels = rowLabels(rows);
    return { rows:rows.map((r,i) => i === index || labels[i] === current.labels[i] ? r
      : { ...r, style:{ ...r.style, name:current.labels[i] } }), options };
  }

  $: validColor = /^#[\da-f]{6}$/i.test(color);
  $: validScale = Number.isFinite(scale) && scale > 0;
  $: draft = proposal(name, colorEdited ? color : undefined, line, width, scale, {
    x_axis:{...x}, y_axis:{...y}, reverse_x:reverse, grid, grid_line:gridLine,
    legend_position:legend ? position : 'off', legend_content:contentEdited ? content : 'auto',
  });
  $: view = stack(draft.rows,undefined,original.mode,original.match,draft.options);
  $: taken = !!draft.rows[index].style?.name && otherNames.includes(name.trim());
  $: valid = validScale && validColor && !taken && view.valid && !view.hidden && !view.absent.length
    && (traceWidth == null || width != null) && !!name.trim();

  function apply() {
    if (!valid || !draft) return;
    failed = !setFormat(draft);
    if (!failed) dispatch('close');
  }
</script>

<section class="card format">
  <div class="card-header">
    <h2>Format</h2>
    <span>{row.result.label}</span>
    <button class="close" aria-label="Close" on:click={() => dispatch('close')}>×</button>
  </div>
  <form on:submit|preventDefault={apply} on:input={() => failed = false}>
    <div class="style">
      <label>Name<input type="text" required maxlength="160" bind:value={name} /></label>
      <div>
        <label for="compare-color">Color</label>
        <div class="color">
          <input id="compare-color" type="text" maxlength="7" required pattern={"#[A-Fa-f0-9]{6}"}
            value={color} on:input={e => choose(e.currentTarget.value)} />
          <input aria-label="Color well" type="color" value={validColor ? color.toLowerCase() : colorOf(row)}
            on:input={e => choose(e.currentTarget.value.toUpperCase())} />
        </div>
      </div>
      <div class="colors">
        {#each palette as hex}
          <button type="button" aria-label={hex} title={hex} style:background={hex}
            aria-pressed={color.toUpperCase() === hex} on:click={() => choose(hex)}></button>
        {/each}
      </div>
      <label class="gain">Display scale
        <input type="number" required step="any" bind:value={scale} disabled={!!original.match} />
      </label>
      <label>Line
        <select bind:value={line}>
          <option value="auto">Auto · {lineNames[autoStep]}</option>
          {#each strokes as option}<option value={option}>{lineNames[option]}</option>{/each}
        </select>
      </label>
      <label>Width (pt)<input type="number" required={traceWidth != null} min="0.3" max="3" step="any" bind:value={width} /></label>
      {#if original.match}
        <p>Reset scale before using a manual factor.</p>
      {/if}
    </div>
    <div class="legend">
      <label><input type="checkbox" bind:checked={legend}/>Legend</label>
      <select aria-label="Legend content" disabled={!legend} bind:value={content} on:change={() => contentEdited = true}>
        {#if original.rows.length > 6}<option value="auto">Auto · Numbers</option>{/if}
        <option value="numbers">Numbers</option><option value="names">Names</option>
        <option value="names_and_path">Names + path</option>
      </select>
      <select aria-label="Legend position" disabled={!legend} bind:value={position}>
        <option value="above">Above</option><option value="below">Below</option><option value="right">Right</option>
      </select>
    </div>
    <AxisControls dimension="X" bind:axis={x} bind:reverse {raman} showNumbers={true}
      title={raman ? 'Raman shift' : 'Wavelength'} suffix={view.xSuffix} />
    <AxisControls dimension="Y" bind:axis={y} showNumbers={original.mode === 'overlay' && view.comparable}
      title={view.relative ? 'Relative intensity' : 'Intensity'} suffix={view.ySuffix} />
    <div class="grid">
      <label for="compare-grid">Grid</label>
      <select id="compare-grid" bind:value={grid}>
        <option value="off">Off</option><option value="x">X</option>
        <option value="y">Y</option><option value="both">Both</option>
      </select>
      <select aria-label="Grid line" disabled={grid === 'off'} bind:value={gridLine}>
        <option value="solid">Solid</option><option value="dotted">Dotted</option>
      </select>
    </div>
    <div class="notices" aria-live="polite">
      {#if !validScale}<p role="alert">Display scale must be positive and finite.</p>
      {:else if !validColor}<p role="alert">Color · #RRGGBB</p>
      {:else if !name.trim() || taken || new Set(view.labels).size !== view.labels.length}
        <p role="alert">Choose a unique name for each spectrum.</p>
      {:else if view.absent.length || view.hidden}
        <p role="alert">A spectrum has no samples in the current range. Reset axes.</p>
      {:else if !valid || failed}<p role="alert">Check the limits, interval and line width.</p>{/if}
      {#each view.warnings as warning}<p>{warning}</p>{/each}
    </div>
    <div class="actions">
      <button type="button" class="btn-secondary" on:click={() => dispatch('close')}>Cancel</button>
      <button class="btn-primary" type="submit" disabled={!valid}>Apply</button>
    </div>
  </form>
</section>

<style>
  .card-header, .actions, .legend label, .gain, .color, .colors { display: flex; gap: 8px; align-items: center; }
  .card-header { min-height: 55px; gap: 14px; }
  .close { margin-left: auto; background: transparent; color: #475569; font-size: 1.4rem; padding: 0; }
  h2 { font-size: 1.02rem; }
  span, p { font-weight: 400; color: #475569; overflow-wrap: anywhere; }
  form, span { font-size: 0.84rem; }
  label { font-weight: 600; margin: 0; color: #475569; font-size: 0.8rem; }
  input, select { width: 100%; min-width: 0; font-size: 0.84rem; padding: 6px; color: var(--color-text); }
  input[type=checkbox] { width: 15px; height: 15px; flex: 0 0 15px; accent-color: var(--color-primary); padding: 0; }
  .style, .legend, .grid { padding: 12px 16px; display: grid; align-items: center; gap: 10px; }
  .style { grid-template-columns: minmax(0,1.14fr) minmax(0,1fr); }
  .style label:not(.gain) input, .style select, .color { margin-top: 4px; }
  .color { border: 1px solid #cbd5e1; border-radius: 5px; gap: 3px; padding-right: 4px; }
  .color input { border: 0; font-family: var(--font-mono); }
  input[type=color] { flex: 0 0 24px; height: 28px; background: none; padding: 0; cursor: pointer; }
  .colors { gap: 6px; justify-content: space-between; }
  .colors button { width: 21px; height: 21px; padding: 0; border-radius: 4px; }
  .colors button[aria-pressed=true] { outline: 2px solid #2563eb; outline-offset: 2px; }
  .colors button:focus-visible { box-shadow: 0 0 0 4px white, 0 0 0 6px #1e293b; }
  .gain { white-space: nowrap; flex-wrap: wrap; gap: 4px; }
  .gain input { min-width: 48px; flex: 1 0 48px; padding: 6px 4px; }
  .style p { grid-column: 1/-1; }
  .legend, .grid { grid-template-columns: auto minmax(0,1fr) minmax(0,0.9fr); border-top: 1px solid var(--color-border); }
  .actions { border-top: 1px solid var(--color-border); justify-content: flex-end; background: white; padding: 12px 16px; position: sticky; bottom: 0; }
  .actions button { min-width: 88px; }
  .notices p { padding: 6px 14px; color: #92400e; background: #fffbeb; }
  @media (min-width:1025px) { .format { max-height: max(695px,calc(100vh - 148px)); overflow-y: auto; } }
</style>
