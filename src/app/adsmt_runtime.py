"""Cross-platform launcher for the official AdsMT repository.

The desktop application never imports AdsMT/PyTorch into its own process.
On Linux commands run natively; on Windows they run in WSL2.  This keeps the
legacy AdsMT/CUDA stack isolated from the Qt/AutoML environment.
"""
from __future__ import annotations

import base64
import os
import shlex
import shutil
import subprocess
import sys

from datetime import datetime
from pathlib import Path
from typing import Callable, Optional, Sequence


ADS_MT_REPOSITORY = "https://github.com/schwallergroup/AdsMT.git"
DATASETS = ("Alloy-GMAE", "FG-GMAE", "OCD-GMAE")
ENCODERS = ("schnet", "cgcnn", "dpp", "gemnet-oc", "et", "escn", "adsgt")
# The upstream repository currently supplies pretraining / fine-tuning
# configurations for these four encoders.
PRETRAIN_ENCODERS = ("gemnet-oc", "et", "escn", "adsgt")
FINETUNE_ENCODERS = PRETRAIN_ENCODERS


class AdsMTRuntimeError(RuntimeError):
    """A configuration or launch error for the external AdsMT runtime."""


def detect_adsmt_mode(os_name: Optional[str] = None,
                      sys_platform: Optional[str] = None) -> str:
    """Return the supported AdsMT execution mode for the host OS.

    Windows uses WSL2; Linux runs the upstream project natively.  The
    function accepts optional platform values to make the decision testable.
    """
    host_os = os_name or os.name
    platform_name = sys_platform or sys.platform
    if host_os == "nt":
        return "wsl"
    if host_os == "posix" and platform_name.startswith("linux"):
        return "linux"
    raise AdsMTRuntimeError(
        f"Для запуска AdsMT поддерживаются Windows + WSL2 и Linux. "
        f"Текущая система: {platform_name}."
    )


class AdsMTRuntime:
    """Build and execute commands against an external official AdsMT checkout."""

    def __init__(self, repo_path: str, mode: Optional[str] = None,
                 distro: str = "Ubuntu", conda_env: str = "adsmt"):
        self.repo_path = str(repo_path).strip()
        selected_mode = (mode or "auto").lower().strip()
        self.mode = detect_adsmt_mode() if selected_mode in {"", "auto"} else selected_mode
        self.distro = distro.strip() or "Ubuntu"
        self.conda_env = conda_env.strip() or "adsmt"
        if self.mode not in {"wsl", "linux"}:
            raise AdsMTRuntimeError("Режим AdsMT должен быть auto, wsl или linux")
        if not self.repo_path:
            raise AdsMTRuntimeError("Укажите путь к клону оригинального репозитория AdsMT")

        if self.mode == "linux":
            root = Path(self.repo_path).expanduser()
            if not (root / "main.py").is_file() or not (root / "configs").is_dir():
                raise AdsMTRuntimeError(
                    "В выбранной папке не найдены main.py и configs/ оригинального AdsMT"
                )
            if not shutil.which("bash"):
                raise AdsMTRuntimeError("Не найден bash. Установите bash или используйте Linux-среду с bash.")
        elif os.name == "nt" and not shutil.which("wsl.exe"):
            raise AdsMTRuntimeError(
                "Не найден wsl.exe. Установите/включите WSL2 и установите дистрибутив Linux."
            )

    @property
    def platform_label(self) -> str:
        return "Windows → WSL2" if self.mode == "wsl" else "Linux (нативный запуск)"

    def _shell(self, script: str) -> list[str]:
        # Force predictable UTF-8 output from tools inside WSL/Linux. This also
        # prevents locale-dependent replacement characters in the Qt log view.
        script = "export LANG=C.UTF-8 LC_ALL=C.UTF-8; " + script
        if self.mode == "linux":
            return ["bash", "-lc", script]
        # wsl.exe reparses its command line and can split a complex script on
        # unquoted ';' and strip nested quotes. Passing the script through
        # base64 avoids any shell-quoting issues: the only argument seen by
        # wsl.exe is "echo <b64> | base64 -d | bash".
        encoded = base64.b64encode(script.encode("utf-8")).decode("ascii")
        return ["wsl.exe", "-d", self.distro, "--", "bash", "-lc",
                f"echo {encoded} | base64 -d | bash"]

    def _repository_setup(self) -> str:
        """Return shell statements that resolve the checkout and enter it."""
        if self.mode == "linux":
            repo = shlex.quote(str(Path(self.repo_path).expanduser().resolve()))
            return (
                f"repo={repo}; "
                "test -f \"$repo/main.py\" && test -d \"$repo/configs\" || "
                "{ echo 'ERROR: AdsMT checkout must contain main.py and configs/'; exit 22; }; "
                "cd \"$repo\" || exit 20; "
            )

        # WSL accepts both Linux paths (/home/... or ~/...) and Windows paths
        # (C:\\Users\\...).  wslpath converts Windows paths to /mnt/<drive>/...
        repo_value = shlex.quote(self.repo_path)
        return (
            f"repo_input={repo_value}; "
            "case \"$repo_input\" in "
            "'~') repo=\"$HOME\" ;; "
            "'~/'*) repo=\"$HOME/${repo_input#\\~/}\" ;; "
            "'/'*) repo=\"$repo_input\" ;; "
            "*) repo=$(wslpath -a -- \"$repo_input\") || { echo 'ERROR: cannot convert AdsMT repository path with wslpath:' \"$repo_input\"; exit 23; } ;; "
            "esac; "
            "test -f \"$repo/main.py\" && test -d \"$repo/configs\" || "
            "{ echo 'ERROR: AdsMT checkout not found; expected main.py and configs/ in:' \"${repo:-<empty>} (input: $repo_input)\"; exit 22; }; "
            "cd \"$repo\" || exit 20; "
        )

    @staticmethod
    def _conda_setup() -> str:
        """Load Conda in login shells, including common Miniconda installs."""
        return (
            "source ~/.bashrc >/dev/null 2>&1 || true; "
            "if ! command -v conda >/dev/null 2>&1; then "
            "for conda_sh in "
            "\"$HOME/miniconda3/etc/profile.d/conda.sh\" "
            "\"$HOME/anaconda3/etc/profile.d/conda.sh\" "
            "\"$HOME/miniforge3/etc/profile.d/conda.sh\" "
            "\"$HOME/mambaforge/etc/profile.d/conda.sh\"; do "
            "if [ -f \"$conda_sh\" ]; then source \"$conda_sh\"; break; fi; "
            "done; fi; "
            "if ! command -v conda >/dev/null 2>&1; then "
            "echo 'ERROR: conda was not found. Install Miniforge/Miniconda/Anaconda in Linux/WSL and initialize it for bash.'; exit 21; fi; "
        )

    def _base(self, command: str) -> list[str]:
        env = shlex.quote(self.conda_env)
        script = (
            "set -o pipefail; "
            + self._repository_setup()
            + self._conda_setup()
            + f"conda run --no-capture-output -n {env} {command}"
        )
        return self._shell(script)

    def environment_setup_command(self) -> list[str]:
        """Create the isolated environment from the upstream env.yml file."""
        script = (
            "set -o pipefail; "
            + self._repository_setup()
            + self._conda_setup()
            + "test -f env.yml || { echo 'ERROR: upstream env.yml not found'; exit 24; }; "
            "if command -v mamba >/dev/null 2>&1; then "
            "mamba env create -f env.yml; "
            "else conda env create -f env.yml; fi"
        )
        return self._shell(script)

    def diagnostic_command(self) -> list[str]:
        py = (
            "import sys; print('Python:', sys.version); "
            "import torch; print('PyTorch:', torch.__version__); "
            "print('CUDA build:', torch.version.cuda); "
            "print('CUDA available:', torch.cuda.is_available()); "
            "print('Device count:', torch.cuda.device_count()); "
            "[print('GPU:', torch.cuda.get_device_name(i), '| VRAM GiB:', "
            "round(torch.cuda.get_device_properties(i).total_memory/1024**3,2)) "
            "for i in range(torch.cuda.device_count())]; "
            "import ocpmodels; print('ocpmodels: OK')"
        )
        env = shlex.quote(self.conda_env)
        script = (
            "set -o pipefail; "
            + self._repository_setup()
            + self._conda_setup()
            + f"conda run --no-capture-output -n {env} python - <<'PYEOF'\n"
            + py
            + "\nPYEOF"
        )
        return self._shell(script)

    def download_command(self) -> list[str]:
        return self._base("bash scripts/download_datasets.sh")

    def pretrain_command(self, encoder: str) -> list[str]:
        if encoder not in PRETRAIN_ENCODERS:
            raise AdsMTRuntimeError(
                "В оригинальном AdsMT конфигурации предварительного обучения "
                "предусмотрены для: " + ", ".join(PRETRAIN_ENCODERS)
            )
        config = f"configs/pretrain/base/{encoder}.yml"
        identifier = "zoo_pretrain_base_" + encoder + "_" + datetime.now().strftime("%Y%m%d_%H%M%S")
        args = ["python", "-u", "main.py", "--mode", "pretrain",
                "--config-yml", config, "--identifier", identifier]
        command = " ".join(shlex.quote(x) for x in args)
        env = shlex.quote(self.conda_env)
        script = (
            "set -o pipefail; " + self._repository_setup() + self._conda_setup()
            + "mkdir -p exp_results/pretrain/base; "
            + f"test -f {shlex.quote(config)} || {{ echo 'ERROR: AdsMT pretraining config not found: {config}'; exit 22; }}; "
            + f"conda run --no-capture-output -n {env} {command}"
        )
        return self._shell(script)

    def train_command(self, dataset: str, encoder: str) -> list[str]:
        if dataset not in DATASETS:
            raise AdsMTRuntimeError(f"Неизвестный обучающий датасет AdsMT: {dataset}")
        if encoder not in ENCODERS:
            raise AdsMTRuntimeError(f"Неизвестный энкодер AdsMT: {encoder}")
        config = f"configs/{dataset}/{encoder}.yml"
        identifier = (
            "zoo_" + dataset.lower().replace("-", "_") + "_" + encoder + "_"
            + datetime.now().strftime("%Y%m%d_%H%M%S")
        )
        args = ["python", "-u", "main.py", "--mode", "train", "--runs", "1",
                "--config-yml", config, "--identifier", identifier]
        command = " ".join(shlex.quote(x) for x in args)
        check = (
            f"test -f {shlex.quote(config)} || "
            f"{{ echo 'ERROR: AdsMT config not found: {config}'; exit 22; }}; "
        )
        env = shlex.quote(self.conda_env)
        script = (
            "set -o pipefail; " + self._repository_setup() + self._conda_setup()
            + check + f"conda run --no-capture-output -n {env} {command}"
        )
        return self._shell(script)

    def _checkpoint_setup(self, checkpoint: str) -> str:
        checkpoint = checkpoint.strip()
        if not checkpoint:
            raise AdsMTRuntimeError("Укажите путь к checkpoint предварительно обученной модели")
        quoted = shlex.quote(checkpoint)
        if self.mode == "linux":
            expanded = str(Path(checkpoint).expanduser())
            return f"checkpoint={shlex.quote(expanded)}; "
        return (
            f"checkpoint_input={quoted}; "
            "case \"$checkpoint_input\" in "
            "'~') checkpoint=\"$HOME\" ;; "
            "'~/'*) checkpoint=\"$HOME/${checkpoint_input#\\~/}\" ;; "
            "'/'*) checkpoint=\"$checkpoint_input\" ;; "
            "*) checkpoint=$(wslpath -a -- \"$checkpoint_input\") || { echo 'ERROR: cannot convert checkpoint path with wslpath'; exit 23; } ;; "
            "esac; "
        )

    def finetune_command(self, dataset: str, encoder: str, checkpoint: str) -> list[str]:
        if dataset not in DATASETS:
            raise AdsMTRuntimeError(f"Неизвестный датасет AdsMT: {dataset}")
        if encoder not in FINETUNE_ENCODERS:
            raise AdsMTRuntimeError(
                "В оригинальном AdsMT конфигурации fine-tuning предусмотрены для: "
                + ", ".join(FINETUNE_ENCODERS)
            )
        checkpoint_setup = self._checkpoint_setup(checkpoint)
        config = f"configs/{dataset}/finetune/{encoder}.yml"
        identifier = (
            "zoo_finetune_" + dataset.lower().replace("-", "_") + "_" + encoder + "_"
            + datetime.now().strftime("%Y%m%d_%H%M%S")
        )
        generated = f"exp_results/rare_earth_ai_zoo_configs/{identifier}.yml"
        py = (
            "import os, yaml\n"
            "from pathlib import Path\n"
            f"src = Path({config!r})\n"
            "cfg = yaml.safe_load(src.read_text())\n"
            "cfg.setdefault('model', {})['ckpt_path'] = os.environ['REE_ADSMT_CHECKPOINT']\n"
            f"dst = Path({generated!r})\n"
            "dst.parent.mkdir(parents=True, exist_ok=True)\n"
            "dst.write_text(yaml.safe_dump(cfg, sort_keys=False))\n"
            "print('Generated fine-tuning config:', dst)\n"
        )
        train = ("python -u main.py --mode train --runs 1 --config-yml "
                 + shlex.quote(generated) + " --identifier " + shlex.quote(identifier))
        env = shlex.quote(self.conda_env)
        script = (
            "set -o pipefail; " + self._repository_setup() + self._conda_setup()
            + f"test -f {shlex.quote(config)} || {{ echo 'ERROR: config not found: {config}'; exit 22; }}; "
            + checkpoint_setup
            + "test -f \"$checkpoint\" || { echo 'ERROR: checkpoint file not found:' \"$checkpoint\"; exit 25; }; "
            + f"export REE_ADSMT_CHECKPOINT=\"$checkpoint\"; "
            + f"conda run --no-capture-output -n {env} python - <<'PYEOF'\n"
            + py
            + "PYEOF\n"
            + f"conda run --no-capture-output -n {env} {train}"
        )
        return self._shell(script)

    def attention_command(self, config_path: str, checkpoint: str) -> list[str]:
        """Run the upstream adsorption-site cross-attention analysis script."""
        config_path = config_path.strip()
        if not config_path:
            raise AdsMTRuntimeError("Укажите конфигурацию AdsMT для анализа attention")
        checkpoint_setup = self._checkpoint_setup(checkpoint)
        config = shlex.quote(config_path)
        env = shlex.quote(self.conda_env)
        script = (
            "set -o pipefail; " + self._repository_setup() + self._conda_setup()
            + f"test -f {config} || {{ echo 'ERROR: config not found: {config_path}'; exit 22; }}; "
            "test -f scripts/attn4sites.sh || { echo 'ERROR: scripts/attn4sites.sh not found'; exit 24; }; "
            + checkpoint_setup
            + "test -f \"$checkpoint\" || { echo 'ERROR: checkpoint file not found:' \"$checkpoint\"; exit 25; }; "
            + "mkdir -p exp_results/attn4sites; "
            + f"conda run --no-capture-output -n {env} python -u main.py --mode attn4sites --seed 0 --config-yml {config} --checkpoint \"$checkpoint\" --identifier attn4site 2>&1 | tee exp_results/attn4sites/attn4site.log"
        )
        return self._shell(script)

    def run(self, args: Sequence[str], on_output: Optional[Callable[[str], None]] = None,
            on_finished: Optional[Callable[[int], None]] = None) -> int:
        """Run a command, forwarding combined stdout/stderr line by line."""
        try:
            proc = subprocess.Popen(
                list(args), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
            )
        except OSError as exc:
            raise AdsMTRuntimeError(f"Не удалось запустить AdsMT-команду: {exc}") from exc
        assert proc.stdout is not None
        for line in proc.stdout:
            if on_output:
                on_output(line.rstrip("\r\n"))
        code = proc.wait()
        # Preserve the full native process exit value. On Windows, native
        # processes expose a DWORD; Qt's Signal(int) is only a signed 32-bit
        # integer, so the GUI uses Signal(object) for this result.
        if on_finished:
            on_finished(code)
        return code
