# QuantNet Android data updater

Small Android app with one job: trigger the GitHub Actions workflow that refreshes
`data/sincestart.parquet` from the **Binance REST API** (no Vision archive, no phone-side
Binance request). The GitHub-hosted runner downloads the latest complete 15m candle,
commits the file, and Streamlit Cloud auto-redeploys.

## Build without Android Studio

A GitHub Actions workflow builds the APK for you:

1. Open <https://github.com/michaelslmn/QuantNet/actions/workflows/build-android.yml>.
2. Open the latest run, or click **Run workflow** to start a new one.
3. When it finishes, download the `quantnet-data-updater-apk` artifact.
4. Unzip it and install `app-debug.apk` on your Android phone.
5. Allow **Install unknown apps** for the browser/file manager you use to open it.

Artifacts expire after 30 days; re-run the workflow to get a fresh one.

## Build locally

1. Open Android Studio.
2. Choose **Open** and select this `android/` folder.
3. Let Gradle sync.
4. Run on a device/emulator, or build an APK via **Build → Build Bundle(s) / APK(s) →
   Build APK(s)**.

## GitHub token

The app needs a token that may trigger workflows.

1. GitHub → **Settings → Developer settings → Personal access tokens → Fine-grained tokens**.
2. Create a token for `michaelslmn/QuantNet`.
3. Give it **Actions: Read and write**. No Contents permission is needed by the app
   itself: it only sends a `workflow_dispatch` request.
4. Copy the token and paste it into the app once. It is saved locally in the app's
   private storage and never embedded in the APK.

Use a dedicated token and rotate it if the phone is lost.

## Use

- **Update BTCUSDT 15m data now** triggers `.github/workflows/update-data.yml`.
- **View GitHub Actions run** opens the workflow history so you can confirm success.
- **Open QuantNet dashboard** opens the hosted Streamlit app.

The workflow also runs hourly on its own. Each run re-fetches the last 2 days of 15m
futures candles and only commits when the data actually changed. A re-fetch of the tail
corrects any bar that was saved while still forming; the currently forming bar is never
written.
