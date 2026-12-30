<script lang="ts">
  // Test stand-in for MapCanvas: jsdom cannot hit-test the canvas, so one button selects point 0.
  import { createEventDispatcher } from 'svelte';
  const dispatch = createEventDispatcher<{ pointClick: { pointIndex: number } }>();
</script>

<button on:click={() => dispatch('pointClick', { pointIndex: 0 })}>Select synthetic point 0</button>
