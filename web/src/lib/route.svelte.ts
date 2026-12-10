// The page's address, in the hash so that any static host serves it: #/ lists the circuits and
// #/<name>?k=<size>&layer=<n> is one circuit at a size, with a layer chosen.

export interface Route { name: string | null; k: number | null; layer: number | null }

function parse(hash: string): Route {
  const [path, query = ""] = hash.replace(/^#\/?/, "").split("?");
  const params = new URLSearchParams(query);
  const number = (key: string) => (params.has(key) && /^\d+$/.test(params.get(key)!) ? Number(params.get(key)) : null);
  return { name: path ? decodeURIComponent(path) : null, k: number("k"), layer: number("layer") };
}

export function href(route: Route): string {
  if (!route.name) return "#/";
  const params = new URLSearchParams();
  if (route.k !== null) params.set("k", String(route.k));
  if (route.layer !== null) params.set("layer", String(route.layer));
  const query = params.toString();
  return `#/${encodeURIComponent(route.name)}${query ? `?${query}` : ""}`;
}

export const router = $state<{ route: Route }>({ route: parse(location.hash) });

export function startRouter(): () => void {
  const read = () => { router.route = parse(location.hash); };
  window.addEventListener("hashchange", read);
  return () => window.removeEventListener("hashchange", read);
}

/** Changes the view in place (a size, a layer) without adding a step to the history. */
export function replace(patch: Partial<Route>): void {
  router.route = { ...router.route, ...patch };
  history.replaceState(null, "", href(router.route));
}
