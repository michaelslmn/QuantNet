const OWNER = "michaelslmn";
const REPO = "QuantNet";
const WORKFLOW = "update-data.yml";
const REF = "main";

async function dispatchWorkflow(env) {
  if (!env.GITHUB_TOKEN) {
    throw new Error("GITHUB_TOKEN secret is not configured on this Worker.");
  }

  const response = await fetch(
    `https://api.github.com/repos/${OWNER}/${REPO}/actions/workflows/${WORKFLOW}/dispatches`,
    {
      method: "POST",
      headers: {
        Authorization: `Bearer ${env.GITHUB_TOKEN}`,
        Accept: "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "quantnet-cloudflare-hourly-trigger",
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ ref: REF }),
    }
  );

  if (!response.ok) {
    const detail = (await response.text()).slice(0, 500);
    throw new Error(`GitHub dispatch failed: HTTP ${response.status}: ${detail}`);
  }

  return response.status;
}

export default {
  async scheduled(controller, env, ctx) {
    const startedAt = new Date(controller.scheduledTime).toISOString();
    const status = await dispatchWorkflow(env);
    console.log(
      `[${startedAt}] Dispatched ${WORKFLOW}@${REF} (HTTP ${status}).`
    );
  },

  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === "/health") {
      return new Response("ok\n", { status: 200 });
    }
    if (url.pathname === "/dispatch" && request.method === "POST") {
      const expected = env.TRIGGER_KEY || "";
      const supplied = request.headers.get("X-Trigger-Key") || "";
      if (!expected || supplied !== expected) {
        return new Response("forbidden\n", { status: 403 });
      }
      const status = await dispatchWorkflow(env);
      return new Response(`dispatched (HTTP ${status})\n`, { status: 200 });
    }
    return new Response("Not found\n", { status: 404 });
  },
};
