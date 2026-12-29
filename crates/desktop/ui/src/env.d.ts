// Svelte 5.60+ no longer declares the `*.svelte` module globally, and TypeScript 6+
// checks side-effect imports such as `./app.css`; both shims live here so `tsc --noEmit`
// (and `svelte-check`) resolve the imports `main.ts` uses.

/// <reference types="vite/client" />

declare module "*.svelte" {
  import type { Component } from "svelte";
  const component: Component<Record<string, unknown>>;
  export default component;
}
