$ErrorActionPreference = "Continue"

$mutex = New-Object System.Threading.Mutex($false, "Global\QuantNetHourlyScheduler")
if (-not $mutex.WaitOne(0)) { exit 0 }

$dispatcher = Join-Path $PSScriptRoot "dispatch_hourly.ps1"
$stateDir = Join-Path $env:LOCALAPPDATA "QuantNet"
New-Item -ItemType Directory -Force -Path $stateDir | Out-Null
$marker = Join-Path $stateDir "last_dispatch_hour.txt"
$log = Join-Path $stateDir "scheduler.log"

Add-Content -Path $log -Value "$(Get-Date -Format o) scheduler started" -Encoding utf8

while ($true) {
    try {
        $hourKey = [DateTime]::UtcNow.ToString("yyyy-MM-ddTHH")
        $last = if (Test-Path $marker) { (Get-Content $marker -Raw).Trim() } else { "" }
        if ($last -ne $hourKey) {
            $output = & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $dispatcher 2>&1
            Add-Content -Path $log -Value "$(Get-Date -Format o) dispatch $hourKey -> $output" -Encoding utf8
            if ($LASTEXITCODE -eq 0) {
                Set-Content -Path $marker -Value $hourKey -Encoding ascii
            }
        }
    } catch {
        Add-Content -Path $log -Value "$(Get-Date -Format o) error: $($_.Exception.Message)" -Encoding utf8
    }
    Start-Sleep -Seconds 45
}
