# Builds dist\SatelliteRejectionOverlay.exe (single file, windowed).
# Venv and PyInstaller work files live in %LOCALAPPDATA%\satoverlay (outside any synced folder).
# First-time setup:
#   python -m venv $env:LOCALAPPDATA\satoverlay\venv
#   & $env:LOCALAPPDATA\satoverlay\venv\Scripts\python.exe -m pip install -r requirements.txt
#   -Dist <folder>  build somewhere else (e.g. while dist\ exe is open / in use)
#   -Folder         also build the folder version (exe + _internal, nothing unpacked at start-up)
#                   and zip it as SatelliteRejectionOverlay-folder.zip in the dist folder.
#                   For PCs where the single exe fails to start (antivirus, low temp space).
param([string]$Dist = '', [switch]$Folder)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
if (-not $Dist) { $Dist = Join-Path $root 'dist' }
$py = Join-Path $env:LOCALAPPDATA 'satoverlay\venv\Scripts\python.exe'
$work = Join-Path $env:LOCALAPPDATA 'satoverlay\build'
$name = 'SatelliteRejectionOverlay'
$common = @(
    '--noconfirm', '--clean', '--windowed',
    '--name', $name,
    '--paths', $root,
    '--copy-metadata', 'xisf',
    '--icon', (Join-Path $root 'assets\icon.ico'),
    '--add-data', ((Join-Path $root 'assets\icon.png') + ';assets'),
    '--exclude-module', 'tkinter',
    '--exclude-module', 'PySide6.QtNetwork', '--exclude-module', 'PySide6.QtQml', '--exclude-module', 'PySide6.QtQuick',
    '--exclude-module', 'PySide6.QtOpenGL', '--exclude-module', 'PySide6.QtPdf', '--exclude-module', 'PySide6.QtSvg',
    (Join-Path $root 'app.py')
)

& $py -m PyInstaller --onefile --workpath $work --specpath $work --distpath $Dist @common
if ($LASTEXITCODE -ne 0) { throw "PyInstaller (single file) failed: $LASTEXITCODE" }
Get-Item (Join-Path $Dist "$name.exe") | Select-Object FullName, Length, LastWriteTime

if ($Folder) {
    $fwork = Join-Path $env:LOCALAPPDATA 'satoverlay\build_folder'
    $fdist = Join-Path $fwork 'dist'
    & $py -m PyInstaller --onedir --workpath $fwork --specpath $fwork --distpath $fdist @common
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller (folder) failed: $LASTEXITCODE" }
    $app = Join-Path $fdist $name
    # recipient notes go inside the folder too
    foreach ($r in @((Join-Path $Dist 'README.txt'), (Join-Path $root 'dist\README.txt'))) {
        if (Test-Path $r) { Copy-Item $r $app -Force; break }
    }
    $zip = Join-Path $Dist "$name-folder.zip"
    if (Test-Path $zip) { Remove-Item $zip -Force }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::CreateFromDirectory($app, $zip, [System.IO.Compression.CompressionLevel]::Optimal, $true)
    Get-Item $zip | Select-Object FullName, Length, LastWriteTime
}
