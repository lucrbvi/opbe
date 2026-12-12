// The page's address, in the hash so that any static host serves it: #/ lists the experiments, #/<name> is one.

export interface Route { name: string | null }

const parse = (hash: string): Route => {
  const path = hash.replace(/^#\/?/, "").split("?")[0];
  return { name: path ? decodeURIComponent(path) : null };
};

export const href = (name: string | null): string => (name ? `#/${encodeURIComponent(name)}` : "#/");

export const router = $state<{ route: Route }>({ route: parse(location.hash) });

export function startRouter(): () => void {
  const read = () => { router.route = parse(location.hash); };
  window.addEventListener("hashchange", read);
  return () => window.removeEventListener("hashchange", read);
}
