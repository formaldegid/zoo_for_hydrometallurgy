[CmdletBinding()]
param(
    [switch]$DownloadDatasets,
    [switch]$ResumeAfterReboot
)

$ErrorActionPreference = 'Stop'

trap {
    $failureMessage = $_.Exception.Message
    $failureDetails = $_ | Out-String
    try {
        Write-Log "FATAL: $failureMessage"
        if ($_.ScriptStackTrace) { Write-Log "STACK: $($_.ScriptStackTrace)" }
        if ($_.FullyQualifiedErrorId) { Write-Log "ERROR ID: $($_.FullyQualifiedErrorId)" }
    } catch {
        Write-Host "FATAL: $failureMessage"
        Write-Host $failureDetails
    }
    Write-Host "Setup failed. See log if available: $LogFile"
    try { Read-Host 'Press Enter to close this window' | Out-Null } catch { }
    exit 1
}
$DistroName = 'RareEarthAI-Ubuntu2204'
$UbuntuRelease = 'Ubuntu 22.04 LTS'
$UbuntuImageName = 'ubuntu-jammy-wsl-amd64-ubuntu22.04lts.rootfs.tar.gz'
$UbuntuImageUrl = 'https://cloud-images.ubuntu.com/wsl/jammy/current/' + $UbuntuImageName
$UbuntuChecksumsUrl = 'https://cloud-images.ubuntu.com/wsl/jammy/current/SHA256SUMS'
$CacheRoot = Join-Path $env:ProgramData 'RareEarthAIZoo\cache'
$UbuntuTarPath = Join-Path $CacheRoot 'ubuntu-jammy-wsl-amd64-ubuntu22.04lts.rootfs.tar'
$DistroInstallLocation = Join-Path $env:LOCALAPPDATA ('RareEarthAIZoo\WSL\' + $DistroName)
$LinuxUser = 'reeai'
$RepoPath = '/home/reeai/AdsMT'
$InstallRoot = Join-Path $env:ProgramData 'RareEarthAIZoo\setup'
$LogRoot = Join-Path $env:LOCALAPPDATA 'RareEarthAIZoo\logs'
$LogFile = Join-Path $LogRoot 'adsmt-wsl-setup.log'
$RunOnceName = 'RareEarthAIZooAdsMTResume'
$WslExe = Join-Path $env:WINDIR 'System32\wsl.exe'

function Write-Log {
    param([string]$Message)
    $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Message
    Write-Host $line
    Add-Content -LiteralPath $LogFile -Value $line -Encoding UTF8
}

function Invoke-Native {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [Parameter(Mandatory = $true)][string[]]$Arguments,
        [switch]$AllowFailure
    )
    Write-Log ("RUN: {0} {1}" -f $FilePath, ($Arguments -join ' '))
    & $FilePath @Arguments 2>&1 | ForEach-Object {
        $text = [string]$_
        if (-not [string]::IsNullOrWhiteSpace($text)) {
            Write-Log $text.Trim()
        }
    }
    $code = $LASTEXITCODE
    if (($code -ne 0) -and (-not $AllowFailure)) {
        throw "Command failed with exit code ${code}: $FilePath $($Arguments -join ' ')"
    }
    return $code
}

function Test-IsAdministrator {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object Security.Principal.WindowsPrincipal($identity)
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Start-ElevatedCopy {
    param([string]$ScriptPath)
    $argLine = '-NoLogo -NoProfile -ExecutionPolicy Bypass -File "{0}"' -f $ScriptPath
    if ($DownloadDatasets) { $argLine += ' -DownloadDatasets' }
    if ($ResumeAfterReboot) { $argLine += ' -ResumeAfterReboot' }
    Start-Process -FilePath 'powershell.exe' -Verb RunAs -ArgumentList $argLine
}

function Register-ResumeAfterReboot {
    $runOnceKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\RunOnce'
    New-Item -Path $runOnceKey -Force | Out-Null
    $command = 'powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "{0}"' -f (Join-Path $InstallRoot 'install_adsmt_wsl.ps1')
    if ($DownloadDatasets) { $command += ' -DownloadDatasets' }
    $command += ' -ResumeAfterReboot'
    Set-ItemProperty -Path $runOnceKey -Name $RunOnceName -Value $command
    Write-Log 'A continuation command was registered in HKCU RunOnce.'
}

function Request-RestartAndResume {
    param([string]$Reason)
    Register-ResumeAfterReboot
    Write-Log $Reason
    $answer = Read-Host 'Restart Windows now to continue automatically? [Y/n]'
    if ($answer -match '^(n|no)$') {
        Write-Log 'Restart cancelled. Resume is registered for the next sign-in; alternatively rerun the installer manually.'
        Write-Host "Restart Windows later. Log: $LogFile"
        exit 0
    }
    & shutdown.exe /r /t 15 /c 'Rare Earth AI Zoo: restart to finish WSL2 setup'
    exit 0
}

function Get-DistroWslVersion {
    param([Parameter(Mandatory = $true)][string]$Name)

    $output = & $WslExe --list --verbose 2>$null
    if ($LASTEXITCODE -ne 0) {
        return $null
    }

    foreach ($rawLine in $output) {
        $line = ([string]$rawLine).Replace([string][char]0, '').Trim()
        if ([string]::IsNullOrWhiteSpace($line)) { continue }
        $normalized = ($line -replace '^\*\s*', '')
        if ($normalized -match ('^' + [regex]::Escape($Name) + '\s+\S+\s+(\d+)\s*$')) {
            return [int]$Matches[1]
        }
    }
    return $null
}

function Get-RegisteredDistros {
    $lines = & $WslExe --list --quiet 2>$null
    $code = $LASTEXITCODE
    if ($code -ne 0) { throw "Unable to query WSL distributions (wsl --list --quiet exited with $code)." }
    return @($lines | ForEach-Object { ([string]$_).Replace([string][char]0, '').Trim() } | Where-Object { $_ })
}

function Get-VerifiedUbuntuRootfs {
    New-Item -ItemType Directory -Path $CacheRoot -Force | Out-Null
    $imagePath = Join-Path $CacheRoot $UbuntuImageName
    $checksumsPath = Join-Path $CacheRoot 'ubuntu-wsl-SHA256SUMS'
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $ProgressPreference = 'SilentlyContinue'

    $checksumsTempPath = $checksumsPath + '.download'
    Remove-Item -LiteralPath $checksumsTempPath -Force -ErrorAction SilentlyContinue
    Write-Log 'Refreshing Canonical SHA256SUMS for the Ubuntu WSL image...'
    Invoke-WebRequest -Uri $UbuntuChecksumsUrl -OutFile $checksumsTempPath -UseBasicParsing
    Move-Item -LiteralPath $checksumsTempPath -Destination $checksumsPath -Force
    $checksumLines = Get-Content -LiteralPath $checksumsPath
    $checksumLine = $checksumLines | Where-Object { $_ -match [regex]::Escape($UbuntuImageName) } | Select-Object -First 1
    if ($checksumLine -match '^\s*([0-9a-fA-F]{64})\s+\*?(.+)$') {
        $expectedHash = $Matches[1].ToLowerInvariant()
    } else {
        throw "Canonical SHA256SUMS does not contain a valid checksum for $UbuntuImageName"
    }

    $validCachedImage = $false
    if (Test-Path -LiteralPath $imagePath) {
        $cachedHash = (Get-FileHash -LiteralPath $imagePath -Algorithm SHA256).Hash.ToLowerInvariant()
        $validCachedImage = ($cachedHash -eq $expectedHash)
        if (-not $validCachedImage) {
            Write-Log 'Cached Ubuntu image checksum mismatch; deleting the damaged cache copy and downloading it again.'
            Remove-Item -LiteralPath $imagePath -Force
        }
    }

    if (-not $validCachedImage) {
        Write-Log 'Downloading official Ubuntu 22.04 WSL root filesystem (approximately 325 MB)...'
        Invoke-WebRequest -Uri $UbuntuImageUrl -OutFile $imagePath -UseBasicParsing
    }
    $actualHash = (Get-FileHash -LiteralPath $imagePath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualHash -ne $expectedHash) {
        Remove-Item -LiteralPath $imagePath -Force -ErrorAction SilentlyContinue
        throw "Ubuntu rootfs SHA-256 verification failed. Expected $expectedHash, got $actualHash"
    }
    Write-Log "Canonical Ubuntu image SHA-256 verified: $actualHash"
    return $imagePath
}

function Expand-VerifiedUbuntuRootfs {
    param([Parameter(Mandatory = $true)][string]$GzipPath)

    if ((Test-Path -LiteralPath $UbuntuTarPath) -and (Test-Path -LiteralPath $GzipPath) -and
        ((Get-Item -LiteralPath $UbuntuTarPath).Length -gt 100MB) -and
        ((Get-Item -LiteralPath $UbuntuTarPath).LastWriteTimeUtc -ge (Get-Item -LiteralPath $GzipPath).LastWriteTimeUtc)) {
        Write-Log 'A previously decompressed Ubuntu tar archive is available; reusing it.'
        return $UbuntuTarPath
    }

    if (Test-Path -LiteralPath $UbuntuTarPath) {
        Remove-Item -LiteralPath $UbuntuTarPath -Force
    }
    $temporaryTar = $UbuntuTarPath + '.partial'
    Remove-Item -LiteralPath $temporaryTar -Force -ErrorAction SilentlyContinue
    Write-Log 'Decompressing the verified Ubuntu rootfs archive for WSL import...'
    $inputStream = [System.IO.File]::OpenRead($GzipPath)
    try {
        $gzipStream = New-Object System.IO.Compression.GZipStream(
            $inputStream, [System.IO.Compression.CompressionMode]::Decompress
        )
        try {
            $outputStream = [System.IO.File]::Create($temporaryTar)
            try { $gzipStream.CopyTo($outputStream) }
            finally { $outputStream.Dispose() }
        } finally { $gzipStream.Dispose() }
    } finally { $inputStream.Dispose() }

    if (-not (Test-Path -LiteralPath $temporaryTar) -or
        (Get-Item -LiteralPath $temporaryTar).Length -le 100MB) {
        Remove-Item -LiteralPath $temporaryTar -Force -ErrorAction SilentlyContinue
        throw 'Ubuntu rootfs decompression produced an unexpectedly small tar archive.'
    }
    Move-Item -LiteralPath $temporaryTar -Destination $UbuntuTarPath -Force
    return $UbuntuTarPath
}

# Determine the source script before elevation so UAC relaunch can locate it.
$originalScript = $MyInvocation.MyCommand.Path
if ([string]::IsNullOrWhiteSpace($originalScript) -or -not (Test-Path -LiteralPath $originalScript)) {
    throw 'Cannot determine the installer script path. Extract the application archive to a local folder and run this .ps1 file.'
}

if (-not (Test-IsAdministrator)) {
    Write-Host 'The WSL deployment requires administrator rights to enable Windows features. Requesting UAC approval...'
    Start-ElevatedCopy -ScriptPath $originalScript
    exit 0
}

New-Item -ItemType Directory -Path $LogRoot -Force | Out-Null
New-Item -ItemType Directory -Path $InstallRoot -Force | Out-Null

# Persist the installer and its Linux bootstrapper so the post-reboot continuation
# does not depend on the user keeping the extracted ZIP in the same folder.
$canonicalInstaller = Join-Path $InstallRoot 'install_adsmt_wsl.ps1'
$canonicalBootstrap = Join-Path $InstallRoot 'adsmt_wsl_bootstrap.sh'
Copy-Item -LiteralPath $originalScript -Destination $canonicalInstaller -Force
$sourceBootstrap = Join-Path (Split-Path -Parent $originalScript) 'adsmt_wsl_bootstrap.sh'
if (-not (Test-Path -LiteralPath $sourceBootstrap)) {
    throw "Linux bootstrap script was not found next to the installer: $sourceBootstrap"
}
Copy-Item -LiteralPath $sourceBootstrap -Destination $canonicalBootstrap -Force

Write-Log '=== Rare Earth AI Zoo: automatic AdsMT / WSL2 deployment ==='
Write-Log "Windows user: $env:USERNAME"
Write-Log "Target WSL distribution: $DistroName (base image: $UbuntuRelease)"
Write-Log "Target repository: $RepoPath"
if ($ResumeAfterReboot) { Write-Log 'Continuing after the Windows feature reboot.' }

# WSL2 GPU workflow is targeted at Windows 10 21H2 or later (Windows 11 recommended).
$os = Get-CimInstance -ClassName Win32_OperatingSystem
$build = [int]$os.BuildNumber
if ($build -lt 19044) {
    throw "Unsupported Windows build $build. Use Windows 10 21H2 (build 19044) or newer, preferably Windows 11."
}
$processor = Get-CimInstance -ClassName Win32_Processor | Select-Object -First 1
if ([int]$processor.Architecture -ne 9) {
    throw "This AdsMT deployment bundle currently targets x64 Windows (WMI processor architecture: $($processor.Architecture))."
}
$systemDrive = [System.IO.Path]::GetPathRoot($CacheRoot)
$driveInfo = [System.IO.DriveInfo]::new($systemDrive)
if ($driveInfo.AvailableFreeSpace -lt 12GB) {
    throw "At least 12 GB of free space is recommended on $systemDrive for Ubuntu, Conda and AdsMT. Available: $([math]::Round($driveInfo.AvailableFreeSpace / 1GB, 1)) GB."
}
if (-not (Test-Path -LiteralPath $WslExe)) {
    throw "wsl.exe was not found at $WslExe. Update Windows before installing WSL."
}

# Enable both Windows components. Never disable features or remove existing distros.
$restartNeeded = $false
foreach ($featureName in @('Microsoft-Windows-Subsystem-Linux', 'VirtualMachinePlatform')) {
    $feature = Get-WindowsOptionalFeature -Online -FeatureName $featureName
    if ($feature.State -ne 'Enabled') {
        Write-Log "Enabling Windows optional feature: $featureName"
        $result = Enable-WindowsOptionalFeature -Online -FeatureName $featureName -All -NoRestart
        if ($result.RestartNeeded) { $restartNeeded = $true }
    } else {
        Write-Log "Windows optional feature already enabled: $featureName"
    }
}

if ($restartNeeded) {
    Request-RestartAndResume -Reason 'Windows requires a restart before WSL2 can be installed. The installer will resume after sign-in.'
}

# Check that virtualization is enabled in firmware after required restarts.
$computer = Get-CimInstance -ClassName Win32_ComputerSystem
if (-not $computer.HypervisorPresent -and $processor.VirtualizationFirmwareEnabled -eq $false) {
    throw 'CPU virtualization is disabled in BIOS/UEFI. Enable Intel VT-x / AMD-V (SVM), save settings, boot Windows and rerun this installer.'
}

# Install or update the WSL package/kernel without selecting a user's default distro.
$versionCheck = Invoke-Native -FilePath $WslExe -Arguments @('--version') -AllowFailure
if ($versionCheck -ne 0) {
    Invoke-Native -FilePath $WslExe -Arguments @('--install', '--no-distribution')
    $versionCheck = Invoke-Native -FilePath $WslExe -Arguments @('--version') -AllowFailure
    if ($versionCheck -ne 0) {
        Request-RestartAndResume -Reason 'The WSL package installation needs a Windows restart before provisioning can continue.'
    }
}
$updateCode = Invoke-Native -FilePath $WslExe -Arguments @('--update') -AllowFailure
if ($updateCode -ne 0) {
    Write-Log 'Standard WSL update failed; retrying via web download.'
    Invoke-Native -FilePath $WslExe -Arguments @('--update', '--web-download')
}
# The custom import below explicitly uses WSL 2; preserve the user's global default.

# Import an official Canonical Ubuntu rootfs under an application-owned name.
# This avoids Store first-run username prompts and leaves other WSL distros intact.
$distros = Get-RegisteredDistros
if ($distros -notcontains $DistroName) {
    $ubuntuRootfsGzip = Get-VerifiedUbuntuRootfs
    $ubuntuRootfs = Expand-VerifiedUbuntuRootfs -GzipPath $ubuntuRootfsGzip
    $installParent = Split-Path -Parent $DistroInstallLocation
    New-Item -ItemType Directory -Path $installParent -Force | Out-Null
    if (Test-Path -LiteralPath $DistroInstallLocation) {
        $existingEntries = @(Get-ChildItem -LiteralPath $DistroInstallLocation -Force -ErrorAction SilentlyContinue)
        if ($existingEntries.Count -gt 0) {
            throw "The WSL import directory already contains files but the distro is not registered: $DistroInstallLocation. The installer will not delete them."
        }
        Remove-Item -LiteralPath $DistroInstallLocation -Force
    }
    Write-Log "Importing verified $UbuntuRelease rootfs as isolated WSL2 instance $DistroName..."
    Invoke-Native -FilePath $WslExe -Arguments @(
        '--import', $DistroName, $DistroInstallLocation, $ubuntuRootfs, '--version', '2'
    )
    Remove-Item -LiteralPath $ubuntuRootfs -Force -ErrorAction SilentlyContinue
} else {
    Write-Log "Dedicated distribution $DistroName already exists; it will be reused without unregistering or resetting it."
    $currentVersion = Get-DistroWslVersion -Name $DistroName
    if ($currentVersion -eq 1) {
        Invoke-Native -FilePath $WslExe -Arguments @('--set-version', $DistroName, '2')
    } elseif ($currentVersion -eq 2) {
        Write-Log "Distribution $DistroName is already WSL2; skipping --set-version."
    } else {
        Write-Log "Could not determine WSL version for $DistroName (parsed: '$currentVersion'); skipping --set-version to avoid WSL_E_VM_MODE_INVALID_STATE."
    }
}


# Convert the packaged Windows bootstrap script to a WSL path.
$wslBootstrapOutput = & $WslExe --distribution $DistroName --user root --exec wslpath -a $canonicalBootstrap 2>&1
$wslPathCode = $LASTEXITCODE
if ($wslPathCode -ne 0) {
    foreach ($line in $wslBootstrapOutput) { Write-Log ([string]$line) }
    throw 'Could not convert the bootstrap script path inside WSL.'
}
$wslBootstrapPath = ([string]($wslBootstrapOutput | Select-Object -Last 1)).Trim()
Write-Log "Linux bootstrap path: $wslBootstrapPath"

# Imported Canonical rootfs starts as root, so no first-run account prompts
# are shown. The bootstrap script creates the regular Linux user itself.

$downloadFlag = if ($DownloadDatasets) { 'true' } else { 'false' }
Invoke-Native -FilePath $WslExe -Arguments @(
    '--distribution', $DistroName, '--user', 'root',
    '--exec', 'bash', $wslBootstrapPath, $downloadFlag
)
# Restart only the application-owned distro so /etc/wsl.conf takes effect.
# Other user WSL instances are left running.
Invoke-Native -FilePath $WslExe -Arguments @('--terminate', $DistroName)
Invoke-Native -FilePath $WslExe -Arguments @(
    '--distribution', $DistroName, '--exec', 'bash', '-lc',
    'whoami && test -f "$HOME/AdsMT/main.py" && source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda env list | grep -E "^[[:space:]]*adsmt[[:space:]]"'
)

$runOnceKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\RunOnce'
if (Test-Path $runOnceKey) {
    Remove-ItemProperty -Path $runOnceKey -Name $RunOnceName -ErrorAction SilentlyContinue
}

Write-Log '=== DEPLOYMENT COMPLETE ==='
Write-Log "WSL distribution: $DistroName"
Write-Log "Linux user: $LinuxUser"
Write-Log "AdsMT repository: $RepoPath"
Write-Log 'Conda environment: adsmt (installed from the official env.yml)'
Write-Log "PowerShell log: $LogFile"
Write-Log 'No model checkpoint was downloaded. AdsMT training/pretraining must be run separately from the application.'
Write-Host ''
Write-Host 'AdsMT software environment is ready. Open Rare Earth AI Zoo -> Modeling -> AdsMT and use the diagnostic button.'
Write-Host "WSL distro: $DistroName"
Write-Host "Repository: ~\AdsMT (Linux home of user $LinuxUser)"
Write-Host "Log: $LogFile"
Read-Host 'Deployment finished. Press Enter to close this window' | Out-Null
