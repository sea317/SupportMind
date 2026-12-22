param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8000
)
# SupportMind local demo launcher (ASCII compatible with Windows PowerShell 5.1).
$ErrorActionPreference = 'Stop'
if (-not $Port) { $Port = 8000 }
$PortArgument = "--port=$Port"
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Backend = Join-Path $Root 'backend'
$Python = @((Join-Path $Root '.venv\Scripts\python.exe'), (Join-Path $Backend '.venv\Scripts\python.exe')) | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $Python) { throw 'No Python virtual environment found. See README first-time setup.' }
if (-not (Test-Path -LiteralPath (Join-Path $Backend '.env'))) { throw 'Missing backend/.env. Configure it per README.' }
if (-not (Test-Path -LiteralPath (Join-Path $Root 'frontend\dist\index.html'))) { throw 'Frontend not built. Run npm ci and npm run build in frontend/.' }
Write-Host "SupportMind: http://127.0.0.1:$Port"
Write-Host 'Start MySQL and Milvus beforehand. Press Ctrl+C to stop.'
Push-Location $Backend
try {
    & $Python -m uvicorn app.main:app --host 127.0.0.1 $PortArgument
    if ($LASTEXITCODE -ne 0) { throw "Uvicorn exited with code $LASTEXITCODE" }
} finally {
    Pop-Location
}
