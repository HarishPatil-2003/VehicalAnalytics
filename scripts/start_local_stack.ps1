<#
.SYNOPSIS
Starts the complete local Vehicle Analytics stack on Windows cleanly in order:
1. MediaMTX + FFmpeg RTSP/WebRTC publisher (`video-ingestion/stream_manager.py`)
2. FastAPI backend REST API (`127.0.0.1:8000`)
3. React + Vite dashboard (`127.0.0.1:5173`)
#>
param(
    [string]$VideoInput = "videos/traffic.mp4",
    [switch]$WithCvPipeline
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$FrontendDir = Join-Path $ProjectRoot "frontend"

if (-not (Test-Path $VenvPython)) {
    throw "Python virtual environment not found at $VenvPython"
}

function Test-LocalPortBusy([int]$Port) {
    $conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    return $null -ne $conn
}

Write-Host "=== Starting Vehicle Analytics Local Stack ===" -ForegroundColor Cyan

if (-not (Test-LocalPortBusy 8554)) {
    Write-Host "[1/3] Launching MediaMTX + FFmpeg stream manager ($VideoInput)..." -ForegroundColor Green
    Start-Process -FilePath $VenvPython `
        -ArgumentList ".\video-ingestion\stream_manager.py", "--input", $VideoInput `
        -WorkingDirectory $ProjectRoot
} else {
    Write-Host "[1/3] RTSP port 8554 already active; keeping existing stream service." -ForegroundColor Yellow
}

if (-not (Test-LocalPortBusy 8000)) {
    Write-Host "[2/3] Launching FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Green
    Start-Process -FilePath $VenvPython `
        -ArgumentList "-B", "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000" `
        -WorkingDirectory $ProjectRoot
} else {
    Write-Host "[2/3] Port 8000 already listening; keeping existing FastAPI backend." -ForegroundColor Yellow
}

if (-not (Test-LocalPortBusy 5173)) {
    Write-Host "[3/3] Launching Vite dashboard on http://127.0.0.1:5173 ..." -ForegroundColor Green
    Start-Process -FilePath "npm.cmd" `
        -ArgumentList "run", "dev", "--", "--host", "127.0.0.1", "--port", "5173", "--strictPort" `
        -WorkingDirectory $FrontendDir
} else {
    Write-Host "[3/3] Port 5173 already listening; keeping existing Vite dev server." -ForegroundColor Yellow
}

if ($WithCvPipeline) {
    Write-Host "[+] Starting OpenVINO CV pipeline against live RTSP..." -ForegroundColor Cyan
    Start-Process -FilePath $VenvPython `
        -ArgumentList ".\computer-vision\pipeline.py", "--source", "rtsp://127.0.0.1:8554/traffic", "--no-display", "--require-db" `
        -WorkingDirectory $ProjectRoot
}

Write-Host ""
Write-Host "Services requested:" -ForegroundColor Cyan
Write-Host " - Dashboard UI : http://127.0.0.1:5173/live"
Write-Host " - FastAPI Docs : http://127.0.0.1:8000/docs"
Write-Host " - RTSP Stream  : rtsp://127.0.0.1:8554/traffic"
Write-Host " - WebRTC WHEP  : http://127.0.0.1:8889/traffic/whep"
