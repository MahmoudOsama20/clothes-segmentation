// GitHub Pages can't send custom headers. This adds the two that browsers require for multi-threaded WebAssembly,
// and keeps the model and runtime on the device, so that later visits don't download them again.
const CACHE = "clothes-demo-v1.2";
const KEEP = /\/(model|ort)\//;

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil((async () => {
  for (const name of await caches.keys()) if (name.startsWith("clothes-demo-") && name !== CACHE) await caches.delete(name);
  await self.clients.claim();
})()));

function withHeaders(res) {
  if (res.status === 0) return res;
  const headers = new Headers(res.headers);
  headers.set("Cross-Origin-Opener-Policy", "same-origin");
  headers.set("Cross-Origin-Embedder-Policy", "require-corp");
  headers.set("Cross-Origin-Resource-Policy", "same-origin");
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers });
}

self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== "GET" || url.origin !== location.origin) return;
  e.respondWith((async () => {
    if (!KEEP.test(url.pathname)) return withHeaders(await fetch(e.request));
    const cache = await caches.open(CACHE).catch(() => null);
    const hit = await cache?.match(e.request.url);
    if (hit) return withHeaders(hit);
    const res = await fetch(e.request);
    if (res.ok && cache) e.waitUntil(cache.put(e.request.url, res.clone()).catch(() => {}));
    return withHeaders(res);
  })());
});
