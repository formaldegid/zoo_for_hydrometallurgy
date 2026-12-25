[CmdletBinding()]
param(
    [string]$DistroName = 'RareEarthAI-Ubuntu2204'
)
$ErrorActionPreference = 'Continue'
$LogDir = Join-Path $env:LOCALAPPDATA 'RareEarthAIZoo\logs'
New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
$LogPath = Join-Path $LogDir ('adsmt-diagnostics-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.txt')
Start-Transcript -Path $LogPath -Force | Out-Null
try {
    Write-Output '=== Rare Earth AI Zoo / AdsMT diagnostics ==='
    Get-Date -Format o
    Get-CimInstance Win32_OperatingSystem | Select-Object Caption, Version, BuildNumber, OSArchitecture | Format-List
    Write-Output '--- WSL version ---'
    & wsl.exe --version 2>&1
    Write-Output ('wsl --version exit code: ' + $LASTEXITCODE)
    Write-Output '--- WSL status ---'
    & wsl.exe --status 2>&1
    Write-Output ('wsl --status exit code: ' + $LASTEXITCODE)
    Write-Output '--- Registered distributions ---'
    & wsl.exe --list --verbose 2>&1
    Write-Output ('wsl --list --verbose exit code: ' + $LASTEXITCODE)
    Write-Output ('--- Target distro: ' + $DistroName + ' ---')
    & wsl.exe -d $DistroName --exec bash -lc 'echo USER=$USER; echo HOME=$HOME; uname -a; echo "--- repository ---"; ls -ld "$HOME/AdsMT"; test -f "$HOME/AdsMT/main.py" && echo main.py=OK || echo main.py=MISSING; test -f "$HOME/AdsMT/env.yml" && echo env.yml=OK || echo env.yml=MISSING; echo "--- conda ---"; command -v conda || true; if [ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]; then source "$HOME/miniforge3/etc/profile.d/conda.sh"; fi; conda env list 2>&1 || true; echo "--- torch / ocpmodels ---"; conda run --no-capture-output -n adsmt python -c "import sys,torch; print(sys.version); print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.device_count()); import ocpmodels; print(\"ocpmodels OK\")" 2>&1; echo "--- nvidia-smi ---"; (nvidia-smi || /usr/lib/wsl/lib/nvidia-smi) 2>&1 || true' 2>&1
    Write-Output ('target distro command exit code: ' + $LASTEXITCODE)
    Write-Output '--- Relevant installer logs ---'
    $SetupLog = Join-Path $LogDir 'adsmt-wsl-setup.log'
    if (Test-Path $SetupLog) { Get-Content -LiteralPath $SetupLog -Tail 160 }
    else { Write-Output 'PowerShell setup log not found.' }
    Write-Output ('Diagnostic file: ' + $LogPath)
}
finally {
    Stop-Transcript | Out-Null
}
Write-Host "Diagnostics saved to: $LogPath"
Write-Host 'This diagnostic script only reads status and logs; it does not install, reset, or unregister a WSL distribution.'
Read-Host 'Press Enter to close this window' | Out-Null
