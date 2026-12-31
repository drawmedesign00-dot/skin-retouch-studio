$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
if (-not (Test-Path .venv\Scripts\python.exe)) { throw 'Run scripts\install_windows.ps1 first.' }
if (-not (Test-Path .env)) { throw 'Missing .env. Copy .env.example and set a strong API key.' }
Get-Content .env | ForEach-Object { if ($_ -match '^\s*([^#][^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1].Trim(), $matches[2].Trim(), 'Process') } }
if (-not $env:SKIN_RETOUCH_API_KEY -or $env:SKIN_RETOUCH_API_KEY -like 'replace-*') { throw 'Set a strong SKIN_RETOUCH_API_KEY in .env.' }
& .\.venv\Scripts\python.exe -m uvicorn app.api:app --host 127.0.0.1 --port 8765
