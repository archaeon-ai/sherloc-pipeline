<script lang="ts">
  import type { BandBatchCheck } from '../lib/types';

  export let band: BandBatchCheck;
</script>

<span class="badge batch-decision" class:badge-info={band.kept} class:badge-warning={!band.kept}
      title={band.reasons.join('. ')}>{band.kept ? 'Would store' : 'Would reject'}</span>

<style>
  .batch-decision.badge-info { color: #075985; }
  .batch-decision.badge-warning { color: #92400e; }
</style>
