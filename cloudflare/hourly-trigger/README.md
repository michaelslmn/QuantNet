# QuantNet Cloudflare Worker trigger

Cloudflare Worker with two cron triggers:

- `*/30 * * * *` (every 30 minutes) dispatches
  `.github/workflows/update-data.yml` on `michaelslmn/QuantNet`.
- `*/15 * * * *` (every 15 minutes) dispatches
  `.github/workflows/paper-trade.yml` (the testnet trading bot).

The signal workflow updates the BTCUSDT 15m futures dataset, evaluates
HMM + HSMM + Trend Intelligence agreement, sends the Telegram notification when
all three agree, commits the dataset + signal state, and immediately dispatches
the testnet bot. The workflow has a per-30-minute-slot gate, so overlapping
local/GitHub triggers are skipped safely.

## One-time setup

1. Create a GitHub fine-grained personal access token scoped to `michaelslmn/QuantNet`
   with **Actions: Read and write** (classic token alternative: `repo` + `workflow`).
2. Install Node.js and Wrangler, then authenticate with Cloudflare:

   ```powershell
   cd cloudflare/hourly-trigger
   npm install --save-dev wrangler
   npx wrangler login
   ```

3. Store secrets (never commit them):

   ```powershell
   npx wrangler secret put GITHUB_TOKEN
   # Optional, only for manual POST /dispatch testing (requires workers_dev=true or a route):
   npx wrangler secret put TRIGGER_KEY
   ```

4. Deploy:

   ```powershell
   npx wrangler deploy
   ```

5. Verify the cron appears in the Cloudflare dashboard under
   **Workers & Pages -> quantnet-hourly-trigger -> Settings -> Trigger Events**
   and check logs with `npx wrangler tail`.

## Local test

Create `.dev.vars` (gitignored):

```text
GITHUB_TOKEN=github_pat_...
TRIGGER_KEY=test-key
```

Then run:

```powershell
npx wrangler dev --test-scheduled
# In another terminal:
curl "http://localhost:8787/__scheduled?cron=*%2F30+*+*+*+*"
```

## Optional manual endpoint

With `workers_dev = true` (or a route) and `TRIGGER_KEY` set:

```powershell
curl -X POST "https://quantnet-hourly-trigger.<subdomain>.workers.dev/dispatch" `
  -H "X-Trigger-Key: <TRIGGER_KEY>"
# Add ?workflow=paper-trade.yml to dispatch the testnet bot instead.
```
