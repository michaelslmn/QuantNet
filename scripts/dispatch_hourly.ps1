param(
    [string]$Workflow = "update-data.yml",
    [string]$Ref = "main",
    [string]$Repo = "michaelslmn/QuantNet"
)

$ErrorActionPreference = "Stop"
$logPath = Join-Path $env:TEMP "quantnet_hourly_dispatch.log"

function Write-Log([string]$Message) {
    $line = "$(Get-Date -Format o) $Message"
    Write-Output $line
    Add-Content -Path $logPath -Value $line -Encoding utf8
}

try {
    $git = "C:\Program Files\Git\cmd\git.exe"
    if (-not (Test-Path $git)) { $git = "git" }

    $credential = "protocol=https`nhost=github.com`n`n" | & $git credential fill 2>$null
    $token = ($credential | Where-Object { $_ -match '^password=' } | Select-Object -First 1) -replace '^password=', ''
    if (-not $token) {
        throw "No GitHub credential found in Git credential manager."
    }

    $headers = @{
        Authorization          = "Bearer $token"
        Accept                 = "application/vnd.github+json"
        "User-Agent"           = "quantnet-hourly-dispatch"
        "X-GitHub-Api-Version" = "2022-11-28"
    }
    $body = @{ ref = $Ref } | ConvertTo-Json

    $uri = "https://api.github.com/repos/$Repo/actions/workflows/$Workflow/dispatches"
    $response = Invoke-WebRequest -Uri $uri -Method Post -Headers $headers -Body $body -ContentType "application/json" -UseBasicParsing
    Write-Log "Dispatched $Workflow@$Ref (HTTP $($response.StatusCode))."
} catch {
    Write-Log "Dispatch failed: $($_.Exception.Message)"
    exit 1
}
