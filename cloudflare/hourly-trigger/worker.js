const OWNER = "michaelslmn";
const REPO = "QuantNet";
const REF = "main";
const WORKFLOWS_BY_CRON = {
  "*/30 * * * *": "update-data.yml",
  "*/15 * * * *": "paper-trade.yml",
};

async function dispatchWorkflow(env, workflow) {
  if (!env.GITHUB_TOKEN) {
    throw new Error("GITHUB_TOKEN secret is not configured on this Worker.");
  }

  const response = await fetch(
    `https://api.github.com/repos/${OWNER}/${REPO}/actions/workflows/${workflow}/dispatches`,
    {
      method: "POST",
      headers: {
        Authorization: `Bearer ${env.GITHUB_TOKEN}`,
        Accept: "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "quantnet-cloudflare-trigger",
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ ref: REF }),
    }
  );

  if (!response.ok) {
    const detail = (await response.text()).slice(0, 500);
    throw new Error(
      `GitHub dispatch failed for ${workflow}: HTTP ${response.status}: ${detail}`
    );
  }

  return response.status;
}

export default {
  async scheduled(controller, env, ctx) {
    const startedAt = new Date(controller.scheduledTime).toISOString();
    const workflow = WORKFLOWS_BY_CRON[controller.cron];
    if (!workflow) {
      console.log(`[${startedAt}] No workflow mapped for cron "${controller.cron}".`);
      return;
    }
    const status = await dispatchWorkflow(env, workflow);
    console.log(
      `[${startedAt}] Dispatched ${workflow}@${REF} via "${controller.cron}" (HTTP ${status}).`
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
      const workflow = url.searchParams.get("workflow") || "update-data.yml";
      if (!Object.values(WORKFLOWS_BY_CRON).includes(workflow)) {
        return new Response("unknown workflow\n", { status: 400 });
      }
      const status = await dispatchWorkflow(env, workflow);
      return new Response(`dispatched (HTTP ${status})\n`, { status: 200 });
    }
    return new Response("Not found\n", { status: 404 });
  },
};
