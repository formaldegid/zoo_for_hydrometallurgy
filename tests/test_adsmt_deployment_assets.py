from pathlib import Path
import shutil
import subprocess


def project_root():
    return Path(__file__).resolve().parents[1]


def test_windows_deployment_bundle_is_present():
    root = project_root()
    powershell = root / "scripts" / "install_adsmt_wsl.ps1"
    bootstrap = root / "scripts" / "adsmt_wsl_bootstrap.sh"
    diagnostics = root / "scripts" / "collect_adsmt_diagnostics.ps1"
    assert powershell.is_file()
    assert bootstrap.is_file()
    assert diagnostics.is_file()
    ps_text = powershell.read_text(encoding="utf-8")
    sh_text = bootstrap.read_text(encoding="utf-8")
    assert "RareEarthAI-Ubuntu2204" in ps_text
    assert "Register-ResumeAfterReboot" in ps_text
    assert "wsl/jammy/current/SHA256SUMS" in ps_text
    assert "Get-FileHash" in ps_text
    assert "'--import'" in ps_text
    assert "Invoke-WebRequest -Uri $UbuntuChecksumsUrl" in ps_text
    assert "FATAL:" in ps_text
    assert "Press Enter to close this window" in ps_text
    assert "Deployment finished. Press Enter to close this window" in ps_text
    assert "'--terminate', $DistroName" in ps_text
    assert "--set-default-version" not in ps_text
    assert "--shutdown" not in ps_text
    assert "Expand-VerifiedUbuntuRootfs" in ps_text
    assert "$distroInstallProcess" not in ps_text
    assert ps_text.index("$CacheRoot =") < ps_text.index("$UbuntuTarPath =")
    assert "https://github.com/schwallergroup/AdsMT.git" in sh_text
    assert "mamba env create -f \"$HOME/AdsMT/env.yml\"" in sh_text
    assert "import torch; import ocpmodels" in sh_text
    assert "NOPASSWD" not in sh_text
    assert "wsl --unregister" not in ps_text.lower()


def test_adsmt_bootstrap_shell_syntax():
    bash = shutil.which("bash")
    if bash is None:
        return
    script = project_root() / "scripts" / "adsmt_wsl_bootstrap.sh"
    subprocess.run([bash, "-n", str(script)], check=True)
