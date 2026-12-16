/**
 * Optional Cloudflare Worker relay for the QuantNet Binance futures downloader.
 *
 * Deploy this to Cloudflare Workers, then in the Streamlit Download page set
 * "Futures API base URL" to your worker URL (for example
 * `https://quantnet-binance-proxy.<account>.workers.dev`).
 *
 * Important: the worker's egress region must be allowed by Binance. If Cloudflare's
 * egress is also geo-blocked, use a relay/proxy hosted in an allowed region instead.
 */

const UPSTREAM = "https://fapi.binance.com";
const ALLOWED_PATHS = new Set([
  "/fapi/v1/klines",
  "/fapi/v1/exchangeInfo",
  "/fapi/v1/time",
]);

export default {
  async fetch(request) {
    const incoming = new URL(request.url);
    if (!ALLOWED_PATHS.has(incoming.pathname)) {
      return new Response("Not allowed", { status: 403 });
    }

    const target = new URL(UPSTREAM + incoming.pathname);
    target.search = incoming.search;

    const upstream = await fetch(target, {
      method: "GET",
      headers: {
        Accept: "application/json",
        "User-Agent": "QuantNet-Streamlit-Downloader",
      },
    });

    const headers = new Headers(upstream.headers);
    headers.set("Access-Control-Allow-Origin", "*");
    headers.set("Cache-Control", "no-store");
    return new Response(upstream.body, {
      status: upstream.status,
      statusText: upstream.statusText,
      headers,
    });
  },
};
