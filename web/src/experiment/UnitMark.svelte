<!-- A unit's mark in its layer's colour: an MLP neuron a dot, an attention neuron a tile, a query neuron's side a diamond. -->
<script lang="ts">
  import type { Kind } from "../lib/data";

  let { kind, color }: { kind: Kind; color: string } = $props();
</script>

<i class={kind} style:background={color} aria-hidden="true"></i>

<style>
  i { flex: none; width: 8px; height: 8px; margin-inline: 2px; border-radius: 50%; }
  .attn { width: 7.3px; height: 7.3px; margin-inline: 2.35px; border-radius: 25%; }
  .query, .key { width: 6.4px; height: 6.4px; margin-inline: 2.8px; border-radius: 0; transform: rotate(45deg); }
</style>
