import { defineConfig, type Plugin } from "vite";
import { svelte } from "@sveltejs/vite-plugin-svelte";
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { createRequire } from "node:module";
import { extname, join, normalize, resolve } from "node:path";

/** Ledger's pre-paint theme script, served at /theme-preflight.js and written into the build as it is.
 * index.html names the theme's key. */
function themePreflight(): Plugin {
  const PATH = "theme-preflight.js";
  const source = () => readFileSync(createRequire(import.meta.url).resolve(`@stdlogits/ledger/${PATH}`));
  return {
    name: "theme-preflight",
    configureServer(server) {
      server.middlewares.use(`/${PATH}`, (_request, response) => {
        response.setHeader("Content-Type", "text/javascript");
        response.end(source());
      });
    },
    generateBundle() {
      this.emitFile({ type: "asset", fileName: PATH, source: source() });
    },
  };
}

/** The circuits the experiments wrote to ../data/circuits, at /circuits: served from there by the dev
 * server, and copied into the build without the parquet tables, which the page does not read. */
function circuits(): Plugin {
  const ROOT = resolve(import.meta.dirname, "../data/circuits");
  const TYPES: Record<string, string> = { ".json": "application/json", ".bin": "application/octet-stream" };
  const files = (dir: string): string[] =>
    !existsSync(dir) ? [] : readdirSync(dir).flatMap((name) => {
      const path = join(dir, name);
      return statSync(path).isDirectory() ? files(path) : extname(name) in TYPES ? [path] : [];
    });
  return {
    name: "circuits",
    configureServer(server) {
      server.middlewares.use("/circuits", (request, response, next) => {
        const path = normalize(join(ROOT, decodeURIComponent((request.url ?? "").split("?")[0])));
        const type = TYPES[extname(path)];
        if (!path.startsWith(ROOT) || !type || !existsSync(path)) return next();
        response.setHeader("Content-Type", type);
        response.setHeader("Cache-Control", "no-store");
        response.end(readFileSync(path));
      });
    },
    generateBundle() {
      for (const path of files(ROOT)) {
        this.emitFile({ type: "asset", fileName: `circuits/${path.slice(ROOT.length + 1)}`, source: readFileSync(path) });
      }
    },
  };
}

export default defineConfig({
  plugins: [svelte(), themePreflight(), circuits()],
  // Ledger ships .svelte.ts modules, which the dependency pre-bundling hands to Svelte with their types
  // still in. The dev server serves it as source instead.
  optimizeDeps: { exclude: ["@stdlogits/ledger"] },
  build: { target: "es2022", assetsInlineLimit: 0 },
  server: { port: 5190 },
  preview: { port: 5191 },
});
