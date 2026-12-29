<script lang="ts">
  import { createEventDispatcher, onMount } from 'svelte';

  export let title: string;
  const dispatch = createEventDispatcher<{ cancel: void }>();
  let dialog: HTMLDialogElement;

  onMount(() => {
    dialog.showModal();
    return () => dialog.close();
  });
</script>

<dialog bind:this={dialog} aria-label={title} on:cancel|preventDefault={() => dispatch('cancel')}>
  <header>
    <h2>{title}</h2>
    <slot name="heading" />
    <button class="close" aria-label="Close" on:click={() => dispatch('cancel')}>×</button>
  </header>
  <div class="contents"><slot /></div>
  <footer><slot name="footer" /></footer>
</dialog>

<style>
  dialog {
    border: 1px solid var(--color-border);
    border-radius: 10px;
    color: var(--color-text);
    margin: auto;
    width: min(1168px, 94vw);
    max-width: 100%;
    max-height: 92vh;
    box-shadow: var(--shadow-md);
    overflow: hidden;
  }
  dialog[open] { display: flex; flex-direction: column; }
  dialog::backdrop { background: rgba(15, 23, 42, 0.29); }
  header, footer { display: flex; gap: 12px; align-items: center; padding: 13px 22px; flex-wrap: wrap; }
  header { border-bottom: 1px solid var(--color-border); }
  h2 { font-size: 1.16rem; margin-right: 32px; }
  h2:nth-last-child(2) { margin-right: auto; }
  .close { background: transparent; font-size: 1.4rem; color: #475569; padding: 0 4px; }
  .contents { overflow: auto; min-height: 0; }
  footer { border-top: 1px solid var(--color-border); justify-content: flex-end; }
  @media (max-width: 650px) {
    header, footer { padding: 10px; gap: 8px; }
    h2 { margin-right: 4px; }
  }
</style>
