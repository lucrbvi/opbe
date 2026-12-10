<script lang="ts">
  import { onMount } from "svelte";
  import { ThemeButton, tips } from "@stdlogits/ledger";
  import Home from "./Home.svelte";
  import ExperimentPage from "./experiment/ExperimentPage.svelte";
  import { router, startRouter } from "./lib/route.svelte";
  import { theme } from "./lib/theme";

  onMount(() => {
    const stopRouter = startRouter();
    const stopTheme = theme.start();
    return () => { stopRouter(); stopTheme(); };
  });
</script>

<div class="site" use:tips>
  <header>
    <a class="mark" href="#/">Neural Circuits</a>
    <nav aria-label="Site">
      <a href="https://neuron-lens.com" target="_blank" rel="noreferrer">Neuron Lens</a>
      <ThemeButton {theme} />
    </nav>
  </header>
  <main id="main">
    {#if router.route.name}
      {#key router.route.name}<ExperimentPage name={router.route.name} />{/key}
    {:else}
      <Home />
    {/if}
  </main>
</div>

<style>
  .site { display: flex; flex-direction: column; min-height: 100svh; }
  header { display: flex; align-items: center; justify-content: space-between; gap: var(--s5); width: 100%; max-width: var(--page); margin: 0 auto; padding: var(--s5) var(--gutter); }
  .mark { color: var(--ink); font: 600 20px/28px var(--display); letter-spacing: -0.02em; white-space: nowrap; }
  nav { display: flex; align-items: center; gap: var(--s4); }
  nav a { color: var(--ink3); font: var(--type-small); transition: color var(--fast) var(--ease); }
  @media (hover: hover) { nav a:hover { color: var(--ink); } }
  main { width: 100%; max-width: var(--page); margin: 0 auto; padding: var(--s5) var(--gutter) var(--s9); }
</style>
