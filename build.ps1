# Builds dist\SatelliteRejectionOverlay.exe (single file, windowed).
# Venv and PyInstaller work files live in %LOCALAPPDATA%\satoverlay (outside any synced folder).
# First-time setup:
#   python -m venv $env:LOCALAPPDATA\satoverlay\venv
#   & $env:LOCALAPPDATA\satoverlay\venv\Scripts\python.exe -m pip install -r requirements.txt
#   -Dist <folder>  build somewhere else (e.g. while dist\ exe is open / in use)
param([string]$Dist = '')
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
if (-not $Dist) { $Dist = Join-Path $root 'dist' }
$py = Join-Path $env:LOCALAPPDATA 'satoverlay\venv\Scripts\python.exe'
$work = Join-Path $env:LOCALAPPDATA 'satoverlay\build'
& $py -m PyInstaller --noconfirm --clean --onefile --windowed `
    --name SatelliteRejectionOverlay `
    --workpath $work --specpath $work --distpath $Dist `
    --paths $root `
    --copy-metadata xisf `
    --icon (Join-Path $root 'assets\icon.ico') `
    --add-data ((Join-Path $root 'assets\icon.png') + ';assets') `
    --exclude-module tkinter `
    --exclude-module PySide6.QtNetwork --exclude-module PySide6.QtQml --exclude-module PySide6.QtQuick `
    --exclude-module PySide6.QtOpenGL --exclude-module PySide6.QtPdf --exclude-module PySide6.QtSvg `
    (Join-Path $root 'app.py')
Get-Item (Join-Path $Dist 'SatelliteRejectionOverlay.exe') | Select-Object FullName, Length, LastWriteTime
