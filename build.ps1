# Build yolo_onnx_cli (CMake + MSBuild/ninja Release).
# Usage: .\build.ps1
#        .\build.ps1 -Clean
# Extra tokens are passed to cmake configure, e.g.:
#        .\build.ps1 '-DONNXRUNTIME_ROOT=C:\onnxruntime-win-x64-gpu-1.22.0'

param(
    [ValidateSet("Release", "Debug")]
    [string]$Config = "Release",
    [switch]$Clean,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CmakeConfigureArgs
)

$ErrorActionPreference = "Stop"
$Root = [System.IO.Path]::GetFullPath($PSScriptRoot)
Set-Location $Root

if ($Clean -and (Test-Path "$Root\build")) {
    Write-Host "Removing build\ ..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force "$Root\build"
}

# CMakeCache ties the build dir to an absolute source path; copying the repo with build/ breaks configure.
# GitHub clones omit build/ (.gitignore); local copies of a folder with build/ need a fresh cache.
$cachePath = Join-Path $Root "build\CMakeCache.txt"
if ((-not $Clean) -and (Test-Path $cachePath)) {
    $cachedHome = $null
    foreach ($line in [System.IO.File]::ReadLines($cachePath)) {
        if ($line -match '^CMAKE_HOME_DIRECTORY:INTERNAL=(.+)$') {
            $cachedHome = $Matches[1].Trim()
            break
        }
    }
    if ($cachedHome) {
        try {
            $expected = [System.IO.Path]::GetFullPath($Root)
            $actual = [System.IO.Path]::GetFullPath($cachedHome)
            $same = $expected.Equals($actual, [System.StringComparison]::OrdinalIgnoreCase)
        } catch {
            $same = $false
        }
        if (-not $same) {
            Write-Host "CMake cache was generated for a different repo location (stale build\ copy)." -ForegroundColor Yellow
            Write-Host "  cached source: $cachedHome" -ForegroundColor DarkYellow
            Write-Host "  this folder:   $expected" -ForegroundColor DarkYellow
            Write-Host "Removing build\ for a fresh configure..." -ForegroundColor Yellow
            Remove-Item -Recurse -Force (Join-Path $Root "build")
        }
    }
}

Write-Host "Configuring CMake..." -ForegroundColor Cyan
$cmakeArgs = @("-B", "build", "-S", ".")
if ($CmakeConfigureArgs -and $CmakeConfigureArgs.Count -gt 0) {
    $cmakeArgs += $CmakeConfigureArgs
}
& cmake @cmakeArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Building $Config..." -ForegroundColor Cyan
& cmake --build "build" --config $Config
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$exeWin = Join-Path $Root "build\$Config\yolo_onnx_cli.exe"
$exeNix = Join-Path $Root "build/yolo_onnx_cli"
if (Test-Path $exeWin) {
    Write-Host "OK: $exeWin" -ForegroundColor Green
} elseif (Test-Path $exeNix) {
    Write-Host "OK: $exeNix" -ForegroundColor Green
} else {
    Write-Host "Build finished; look for yolo_onnx_cli under build\ (MSVC) or build/ (single-config generators)." -ForegroundColor Yellow
}
