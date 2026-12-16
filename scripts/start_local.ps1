param(
    [string]$Python = 'D:\DL\.venv\Scripts\python.exe',
    [ValidateSet('checklist', 'ollama', 'gemini')][string]$Provider = 'ollama',
    [int]$ApiPort = 8000,
    [int]$DashboardPort = 8501,
    [switch]$NoBrowser
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$runtime = Join-Path $root '.runtime'
New-Item -ItemType Directory -Path $runtime -Force | Out-Null
$localDeps = Join-Path $root '.deps'
$env:PYTHONPATH = if (Test-Path -LiteralPath $localDeps) { "$root;$localDeps" } else { $root }
$env:PROADAI_API_URL = "http://127.0.0.1:$ApiPort"
$env:PROADAI_LLM_PROVIDER = $Provider
$env:PYTHONDONTWRITEBYTECODE = '1'

if ($Provider -eq 'ollama' -and -not $env:OLLAMA_URL) {
    try {
        Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/version' -TimeoutSec 3 | Out-Null
    } catch {
        $ollama = Get-Command ollama -ErrorAction Stop
        $env:OLLAMA_HOST = '127.0.0.1:11434'
        $env:OLLAMA_NO_CLOUD = '1'
        Start-Process -FilePath $ollama.Source -ArgumentList 'serve' -WindowStyle Hidden -WorkingDirectory $root `
            -RedirectStandardOutput (Join-Path $runtime 'ollama.log') `
            -RedirectStandardError (Join-Path $runtime 'ollama.error.log')
    }
}

$api = Start-Process -FilePath $Python -ArgumentList @('-B', '-m', 'uvicorn', 'src.api.main:app', '--host', '127.0.0.1', '--port', $ApiPort) `
    -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput (Join-Path $runtime 'api.log') `
    -RedirectStandardError (Join-Path $runtime 'api.error.log') -PassThru
$ui = Start-Process -FilePath $Python -ArgumentList @('-B', '-m', 'streamlit', 'run', 'dashboard/app.py', '--server.address', '127.0.0.1', '--server.port', $DashboardPort, '--server.headless', 'true') `
    -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput (Join-Path $runtime 'dashboard.log') `
    -RedirectStandardError (Join-Path $runtime 'dashboard.error.log') -PassThru
[pscustomobject]@{ ApiPid = $api.Id; DashboardPid = $ui.Id; Dashboard = "http://127.0.0.1:$DashboardPort"; ApiDocs = "http://127.0.0.1:$ApiPort/docs" }
if (-not $NoBrowser) {
    Start-Process "http://127.0.0.1:$DashboardPort"
}
