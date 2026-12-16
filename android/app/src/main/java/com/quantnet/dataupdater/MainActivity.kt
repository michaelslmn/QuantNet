package com.quantnet.dataupdater

import android.app.Activity
import android.content.Intent
import android.content.SharedPreferences
import android.net.Uri
import android.os.Bundle
import android.text.InputType
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL

class MainActivity : Activity() {

    private companion object {
        const val PREFS = "quantnet_updater"
        const val KEY_TOKEN = "github_token"
        const val OWNER = "michaelslmn"
        const val REPO = "QuantNet"
        const val WORKFLOW = "update-data.yml"
        const val DASHBOARD = "https://quantnet-trading.streamlit.app/"
        const val RUNS = "https://github.com/michaelslmn/QuantNet/actions/workflows/update-data.yml"
    }

    private lateinit var prefs: SharedPreferences
    private lateinit var rootContainer: LinearLayout
    private lateinit var tokenEdit: EditText
    private lateinit var statusText: TextView
    private lateinit var updateButton: Button

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        prefs = getSharedPreferences(PREFS, MODE_PRIVATE)

        rootContainer = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.TOP
            setPadding(dp(20), dp(28), dp(20), dp(24))
        }

        val title = TextView(this).apply {
            text = "QuantNet data updater"
            textSize = 22f
            setTypeface(null, android.graphics.Typeface.BOLD)
        }

        val info = TextView(this).apply {
            text = (
                "Press the button to ask GitHub to fetch the latest complete " +
                    "BTCUSDT 15m futures candle. GitHub Actions downloads from " +
                    "Binance, commits data/sincestart.parquet, and Streamlit " +
                    "Cloud redeploys automatically."
                )
            textSize = 14f
            setPadding(0, dp(8), 0, dp(8))
        }

        tokenEdit = EditText(this).apply {
            hint = "GitHub token (Actions: write)"
            setText(prefs.getString(KEY_TOKEN, ""))
            setSingleLine(true)
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD
        }

        updateButton = Button(this).apply {
            text = "Update BTCUSDT 15m data now"
        }

        statusText = TextView(this).apply {
            text = "Status: idle"
            textSize = 14f
            setPadding(0, dp(10), 0, dp(4))
        }

        val runsButton = Button(this).apply {
            text = "View GitHub Actions run"
        }

        val dashboardButton = Button(this).apply {
            text = "Open QuantNet dashboard"
        }

        addFullWidth(title, topMargin = 0)
        addFullWidth(info)
        addFullWidth(tokenEdit)
        addFullWidth(updateButton)
        addFullWidth(statusText)
        addFullWidth(runsButton)
        addFullWidth(dashboardButton)

        setContentView(rootContainer)

        updateButton.setOnClickListener { dispatch() }
        runsButton.setOnClickListener { openUrl(RUNS) }
        dashboardButton.setOnClickListener { openUrl(DASHBOARD) }
    }

    private fun dispatch() {
        val token = tokenEdit.text.toString().trim()
        if (token.isEmpty()) {
            Toast.makeText(this, "Add a GitHub token first", Toast.LENGTH_SHORT).show()
            return
        }
        prefs.edit().putString(KEY_TOKEN, token).apply()

        updateButton.isEnabled = false
        statusText.text = "Status: requesting update..."

        Thread {
            val message = try {
                dispatchWorkflow(token)
                "Update requested. GitHub is fetching the latest complete candle."
            } catch (exc: Exception) {
                "Failed: ${exc.message ?: exc.javaClass.simpleName}"
            }
            runOnUiThread {
                statusText.text = "Status: $message"
                updateButton.isEnabled = true
            }
        }.start()
    }

    private fun dispatchWorkflow(token: String) {
        val endpoint = "https://api.github.com/repos/$OWNER/$REPO/actions/workflows/$WORKFLOW/dispatches"
        val connection = URL(endpoint).openConnection() as HttpURLConnection
        try {
            connection.requestMethod = "POST"
            connection.connectTimeout = 15_000
            connection.readTimeout = 30_000
            connection.setRequestProperty("Accept", "application/vnd.github+json")
            connection.setRequestProperty("Authorization", "Bearer $token")
            connection.setRequestProperty("User-Agent", "QuantNet-Android-Updater")
            connection.setRequestProperty("Content-Type", "application/json")
            connection.doOutput = true

            val payload = JSONObject().put("ref", "main").toString()
            connection.outputStream.use { it.write(payload.toByteArray(Charsets.UTF_8)) }

            val code = connection.responseCode
            val stream = if (code >= 400) connection.errorStream else connection.inputStream
            val body = stream?.bufferedReader()?.use { it.readText() }.orEmpty()
            if (code !in 200..299) {
                throw RuntimeException("HTTP $code: ${body.take(300)}")
            }
        } finally {
            connection.disconnect()
        }
    }

    private fun openUrl(url: String) {
        startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(url)))
    }

    private fun addFullWidth(view: View, topMargin: Int = 10) {
        val params = LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT,
        )
        params.topMargin = dp(topMargin)
        rootContainer.addView(view, params)
    }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()
}
