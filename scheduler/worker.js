// RopeCast scheduler: Cloudflare Cron Triggers are reliable; GitHub's own cron is not
// (Dec 2026: ~1 run/day, hours late). Every 15 min during 6am-5pm America/Denver this
// asks GitHub to run the RopeCast workflow (workflow_dispatch). Nothing else.
//
// Secret: GH_TOKEN = fine-grained GitHub token, repo schuettemarkus/ropecast only,
//         permission "Actions: Read and write". Set with: npx wrangler secret put GH_TOKEN

const REPO = "schuettemarkus/ropecast";
const WORKFLOW = "ropecast.yml";

function mountainHour(date) {
  const h = new Intl.DateTimeFormat("en-US", { timeZone: "America/Denver", hour: "numeric", hourCycle: "h23" }).format(date);
  return parseInt(h, 10);
}

async function dispatch(env) {
  const r = await fetch(`https://api.github.com/repos/${REPO}/actions/workflows/${WORKFLOW}/dispatches`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${env.GH_TOKEN}`,
      Accept: "application/vnd.github+json",
      "X-GitHub-Api-Version": "2022-11-28",
      "User-Agent": "ropecast-scheduler",
    },
    body: JSON.stringify({ ref: "main" }),
  });
  if (r.status !== 204) throw new Error(`GitHub dispatch failed: ${r.status} ${await r.text()}`);
}

export default {
  async scheduled(event, env, ctx) {
    const h = mountainHour(new Date(event.scheduledTime));
    if (h < 6 || h >= 17) return; // poll window, DST-correct
    await dispatch(env);
  },
  // Health check only; it never triggers a run.
  async fetch() {
    return new Response(`ropecast-scheduler ok; MT hour ${mountainHour(new Date())}\n`, { headers: { "content-type": "text/plain" } });
  },
};
