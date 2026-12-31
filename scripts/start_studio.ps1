$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
if (-not (Test-Path .venv\Scripts\python.exe)) { throw 'Environment not installed. Run install_windows.ps1 first.' }
$env:PYTHONPATH = $Root
& .\.venv\Scripts\python.exe -m app.studio_ui
