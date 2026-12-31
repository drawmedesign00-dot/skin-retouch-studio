$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
if (-not (Test-Path .venv\Scripts\python.exe)) { py -3.11 -m venv .venv }
$Python = Join-Path $Root '.venv\Scripts\python.exe'
& $Python -m pip install --upgrade pip
& $Python -m pip install -r requirements.txt
# Install the official CUDA 12.8 PyTorch wheel for NVIDIA RTX GPUs.
# RTX 3060 (Ampere) is supported; a sufficiently recent NVIDIA driver is required.
& $Python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
& "$PSScriptRoot\download_segmentation_model.ps1"
& $Python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU fallback')"
Write-Host ''
Write-Host 'Installation finished. Start the app with: .\scripts\start_studio.ps1'
