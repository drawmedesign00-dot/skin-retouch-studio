$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$ModelDir = Join-Path $Root 'models'
$ModelPath = Join-Path $ModelDir 'selfie_multiclass_256x256.tflite'
$Url = 'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite'
$Expected = 'c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0'

New-Item -ItemType Directory -Force -Path $ModelDir | Out-Null
if (Test-Path $ModelPath) {
    $Existing = (Get-FileHash -Algorithm SHA256 $ModelPath).Hash.ToLowerInvariant()
    if ($Existing -eq $Expected) {
        Write-Host "Verified segmentation model already exists: $ModelPath"
        exit 0
    }
    Remove-Item -Force $ModelPath
}

Write-Host 'Downloading official Google MediaPipe multiclass segmentation model (about 16.4 MB)...'
Invoke-WebRequest -Uri $Url -OutFile $ModelPath
$Actual = (Get-FileHash -Algorithm SHA256 $ModelPath).Hash.ToLowerInvariant()
if ($Actual -ne $Expected) {
    Remove-Item -Force $ModelPath
    throw "Model SHA-256 verification failed. Expected $Expected but received $Actual"
}
Write-Host "Model downloaded and SHA-256 verified: $Actual"
