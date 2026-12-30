param(
    [string]$Python,
    [switch]$Open,
    [switch]$Showcase
)

$ErrorActionPreference = 'Stop'
$frontend = Join-Path $PSScriptRoot 'myanma-saung-main'
$logs = Join-Path $PSScriptRoot '.run-logs'
$dataset = Join-Path (Split-Path -Parent $PSScriptRoot) 'Dataset'
$analyzer = 'http://127.0.0.1:8080/analyzer'
$showcaseUrl = 'http://127.0.0.1:8081/'
if (-not $Python) {
    $Python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot '.venv\Lib\site-packages\uvicorn') -PathType Container)) {
        $Python = Join-Path $HOME 'anaconda3\envs\harp_yolo\python.exe'
    }
}

function Test-HarpService([string]$Name) {
    try {
        if ($Name -eq 'showcase') {
            $page = Invoke-WebRequest -Uri $showcaseUrl -UseBasicParsing -TimeoutSec 3
            return $page.Content -match '<title>Saung Showcase</title>'
        }
        if ($Name -eq 'backend') {
            $health = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/health' -TimeoutSec 3
            $schema = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/openapi.json' -TimeoutSec 3
            return $health.status -eq 'ok' -and $schema.info.title -eq 'Myanmar Harp Predictor API'
        }
        $page = Invoke-WebRequest -Uri $analyzer -UseBasicParsing -TimeoutSec 3
        return $page.Content -match '<title>Myanmar Harp Analyzer</title>'
    } catch {
        return $false
    }
}

function Start-HarpService($Name, $Port, $Folder, $Program, $Arguments) {
    $listeners = [System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners()
    if ($listeners.Port -contains $Port) {
        if (Test-HarpService $Name) {
            Write-Host "Reusing Myanmar Harp $Name on port $Port."
            return
        }
        throw "Port $Port is occupied but the Myanmar Harp $Name health check failed. Check the existing service before retrying."
    }
    if (-not (Get-Command $Program -CommandType Application -ErrorAction SilentlyContinue)) {
        throw "Cannot find $Program. Check the Windows setup in README.md."
    }

    $process = Start-Process -FilePath $Program -ArgumentList $Arguments -WorkingDirectory $Folder `
        -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $logs "$Name.stdout.log") `
        -RedirectStandardError (Join-Path $logs "$Name.stderr.log")
    $deadline = [DateTime]::UtcNow.AddSeconds(90)
    while (-not $process.HasExited -and [DateTime]::UtcNow -lt $deadline) {
        Start-Sleep -Milliseconds 500
        if (Test-HarpService $Name) {
            Write-Host "Started $Name on port $Port (PID $($process.Id))."
            return
        }
    }
    throw "The $Name did not become ready. Check $logs\$Name.stderr.log."
}

if (-not (Test-Path -LiteralPath (Join-Path $frontend 'node_modules\vite\bin\vite.js') -PathType Leaf)) {
    throw 'Run npm ci --prefix myanma-saung-main from the repository root first.'
}
$null = New-Item -ItemType Directory -Path $logs -Force
$previousDataset = $env:HARP_DATASET_DIR
$previousPath = $env:PATH
try {
    if (Test-Path -LiteralPath $dataset -PathType Container) {
        $env:HARP_DATASET_DIR = $dataset
    }
    $pythonRoot = Split-Path -Parent $Python
    if ($pythonRoot -and (Test-Path -LiteralPath (Join-Path $pythonRoot 'conda-meta'))) {
        $env:PATH = "$pythonRoot;$pythonRoot\Library\bin;$pythonRoot\Scripts;$env:PATH"
    }
    Start-HarpService 'backend' 8000 $PSScriptRoot $Python '-u -m uvicorn backend.app:app --host 127.0.0.1 --port 8000'
} finally {
    $env:HARP_DATASET_DIR = $previousDataset
    $env:PATH = $previousPath
}
Start-HarpService 'frontend' 8080 $frontend 'node.exe' 'node_modules/vite/bin/vite.js --host 127.0.0.1 --port 8080 --strictPort'
Write-Host "Analyzer available at $analyzer"
if ($Showcase) {
    Start-HarpService 'showcase' 8081 (Join-Path $PSScriptRoot 'saung-showcase') 'node.exe' 'server.mjs'
    Write-Host "Saung Showcase available at $showcaseUrl"
    if ($Open) { Start-Process -FilePath $showcaseUrl }
} elseif ($Open) {
    Start-Process -FilePath $analyzer
}
