# Run the whole pipeline from a fresh clone (Windows PowerShell). Linux/macOS: `make all`.
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1            # full run, ends with a snapshot
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 -NoSnapshot
#
# Steps: venv + install -> tests -> fetch MuJoCo models -> download data -> check registry -> convert
#        -> validate (raw, converted, FK) -> snapshot + verify --reproduce -> evidence docs, plot, checklist.
# Stops at the first failing step. A rejected snapshot (release gate failed) also stops the run.
param([switch]$NoSnapshot)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

function Step($name, [scriptblock]$cmd) {
    Write-Host "`n=== $name ===" -ForegroundColor Cyan
    & $cmd
    if ($LASTEXITCODE -ne 0) { throw "step failed: $name (exit $LASTEXITCODE)" }
}

if (-not (Test-Path .venv)) { Step "create virtual environment" { python -m venv .venv } }
$py = ".\.venv\Scripts\python.exe"
$rdp = ".\.venv\Scripts\rdp.exe"

Step "install pinned dependencies" { & $py -m pip install -q -r requirements.txt; & $py -m pip install -q -e . }
Step "fetch MuJoCo Menagerie models" { & $rdp fetch-models }
Step "unit + fault-injection tests" { & $py -m pytest -q }
Step "download datasets (Parquet + metadata only)" { & $rdp download }
Step "check registry against models" { & $rdp registry }
Step "convert to unified schema" { & $rdp convert }
Step "validate raw, converted and FK replay" { & $rdp validate }
if (-not $NoSnapshot) {
    Step "snapshot (release gate)" { & $rdp snapshot }
    $latest = Get-ChildItem snapshots -Directory | Where-Object { $_.Name -match '^v\d+$' } |
              Sort-Object { [int]$_.Name.Substring(1) } | Select-Object -Last 1
    Step "verify $($latest.Name) and reproduce from raw" { & $rdp verify $latest.Name --reproduce }
}
Step "evidence: registry" { & $py scripts\registry_evidence.py }
Step "evidence: resampling" { & $py scripts\resampling_evidence.py }
Step "evidence: validation thresholds + benchmark" { & $py scripts\validation_evidence.py }
Step "evidence: FK sensitivity" { & $py scripts\fk_evidence.py }
Step "end-effector plot" { & $rdp plot }
Step "review checklist" { & $py scripts\make_review_checklist.py }
Step "results" { & $py scripts\make_results.py }
Write-Host "`nAll steps passed. Summary: data\reports\summary.html  Results: docs\RESULTS.md" -ForegroundColor Green
