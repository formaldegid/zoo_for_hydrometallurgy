#!/usr/bin/env bash
# Provisioning script executed as root inside the dedicated WSL distribution.
# It is intentionally idempotent and does not install Linux NVIDIA drivers.
set -Eeuo pipefail

TARGET_USER="reeai"
TARGET_HOME="/home/${TARGET_USER}"
REPO_DIR="${TARGET_HOME}/AdsMT"
LOG_FILE="/var/log/ree-adsmt-bootstrap.log"
DOWNLOAD_DATASETS="${1:-false}"

mkdir -p "$(dirname "$LOG_FILE")"
exec > >(tee -a "$LOG_FILE") 2>&1

log() { printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"; }
fail() { log "ERROR: $*"; exit 1; }

log "=== Rare Earth AI Zoo / AdsMT provisioning ==="
log "User: ${TARGET_USER}; repository: ${REPO_DIR}"

if [[ "$(uname -m)" != "x86_64" ]]; then
  fail "AdsMT deployment script currently supports x86_64 WSL distributions only (detected: $(uname -m))."
fi

export DEBIAN_FRONTEND=noninteractive
log "Installing Linux system prerequisites..."
apt-get update
apt-get install -y --no-install-recommends \
  ca-certificates curl wget git build-essential pkg-config python3 \
  libgl1 libglib2.0-0 libxrender1 libxext6 libsm6

if ! id "$TARGET_USER" >/dev/null 2>&1; then
  log "Creating dedicated Linux user ${TARGET_USER}..."
  useradd --create-home --shell /bin/bash --groups adm "$TARGET_USER"
fi
install -d -m 0755 -o "$TARGET_USER" -g "$TARGET_USER" "$TARGET_HOME"
# Do not grant the application account passwordless sudo. Administrative WSL
# maintenance remains available through `wsl.exe -d <name> -u root`.
rm -f "/etc/sudoers.d/${TARGET_USER}"

# Make the dedicated user the default WSL login without overwriting other
# per-distro settings such as automount or interop.
python3 - <<'PY'
from configparser import ConfigParser
from pathlib import Path
path = Path('/etc/wsl.conf')
config = ConfigParser()
if path.exists():
    config.read(path, encoding='utf-8')
if not config.has_section('user'):
    config.add_section('user')
config.set('user', 'default', 'reeai')
with path.open('w', encoding='utf-8') as stream:
    config.write(stream)
PY

log "Preparing Miniforge / Conda for ${TARGET_USER}..."
runuser -u "$TARGET_USER" -- env HOME="$TARGET_HOME" USER="$TARGET_USER" bash -s <<'USER_SCRIPT'
set -Eeuo pipefail
cd "$HOME"

if [[ ! -x "$HOME/miniforge3/bin/conda" ]]; then
  case "$(uname -m)" in
    x86_64) installer_name="Miniforge3-Linux-x86_64.sh" ;;
    aarch64) installer_name="Miniforge3-Linux-aarch64.sh" ;;
    *) echo "Unsupported architecture: $(uname -m)" >&2; exit 2 ;;
  esac
  installer_path="$(mktemp /tmp/miniforge.XXXXXX.sh)"
  curl -fL --retry 3 --retry-delay 2 \
    "https://github.com/conda-forge/miniforge/releases/latest/download/${installer_name}" \
    -o "$installer_path"
  bash "$installer_path" -b -p "$HOME/miniforge3"
  rm -f "$installer_path"
else
  echo "Miniforge already installed; keeping existing installation."
fi

source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda config --set auto_activate_base false

if ! command -v mamba >/dev/null 2>&1; then
  conda install -y -n base -c conda-forge mamba
fi

if [[ ! -d "$HOME/AdsMT/.git" ]]; then
  if [[ -e "$HOME/AdsMT" ]]; then
    echo "$HOME/AdsMT exists but is not a Git checkout; refusing to overwrite it." >&2
    exit 3
  fi
  git clone --depth 1 https://github.com/schwallergroup/AdsMT.git "$HOME/AdsMT"
else
  origin_url="$(git -C "$HOME/AdsMT" remote get-url origin 2>/dev/null || true)"
  if [[ "$origin_url" != "https://github.com/schwallergroup/AdsMT.git" &&
        "$origin_url" != "git@github.com:schwallergroup/AdsMT.git" ]]; then
    echo "Existing AdsMT directory has unexpected Git origin: ${origin_url:-<none>}; refusing to modify it." >&2
    exit 5
  fi
  echo "Official AdsMT repository already exists; preserving the local checkout."
fi

if [[ ! -f "$HOME/AdsMT/env.yml" || ! -f "$HOME/AdsMT/main.py" || ! -d "$HOME/AdsMT/configs" ]]; then
  echo "AdsMT checkout is incomplete (expected env.yml, main.py and configs/)." >&2
  exit 4
fi

scale_src="$HOME/AdsMT/src/ocp-models/configs/s2ef/all/gemnet/scaling_factors/gemnet-oc.pt"
scale_dst="$HOME/AdsMT/configs/gemnet-oc.pt"
if [[ -f "$scale_src" && ! -f "$scale_dst" ]]; then
  echo "Copying GemNet-OC scale file into configs/ ..."
  cp "$scale_src" "$scale_dst"
fi

if conda env list | awk '$1 == "adsmt" { found=1 } END { exit !found }'; then
  if conda run --no-capture-output -n adsmt python -c 'import torch; import ocpmodels' >/dev/null 2>&1; then
    echo "Existing Conda environment 'adsmt' passed import validation; keeping it unchanged."
  else
    echo "Existing Conda environment 'adsmt' is incomplete; rebuilding this dedicated AdsMT environment."
    conda env remove -y -n adsmt
    mamba env create -f "$HOME/AdsMT/env.yml"
  fi
else
  echo "Creating the upstream Conda environment from AdsMT/env.yml..."
  mamba env create -f "$HOME/AdsMT/env.yml"
fi

printf '\n--- AdsMT software diagnostics ---\n'
conda run --no-capture-output -n adsmt python -c \
  'import sys, torch; print("Python:", sys.version.split()[0]); print("PyTorch:", torch.__version__); print("CUDA build:", torch.version.cuda); print("CUDA available:", torch.cuda.is_available()); print("GPU count:", torch.cuda.device_count()); [print("GPU:", torch.cuda.get_device_name(i), "VRAM GiB:", round(torch.cuda.get_device_properties(i).total_memory/1024**3, 2)) for i in range(torch.cuda.device_count())]; import ocpmodels; print("ocpmodels: OK")'
if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi; elif [[ -x /usr/lib/wsl/lib/nvidia-smi ]]; then /usr/lib/wsl/lib/nvidia-smi; else log "nvidia-smi is unavailable inside WSL; CUDA may not be exposed to this distribution."; fi
USER_SCRIPT

if [[ "$DOWNLOAD_DATASETS" == "true" ]]; then
  log "Downloading upstream AdsMT datasets (this can require substantial disk space and time)..."
  runuser -u "$TARGET_USER" -- env HOME="$TARGET_HOME" USER="$TARGET_USER" \
    bash -lc 'cd "$HOME/AdsMT" && bash scripts/download_datasets.sh'
fi

cat > "${TARGET_HOME}/ADSMT_SETUP_STATUS.txt" <<STATUS
Rare Earth AI Zoo - AdsMT deployment
Status: software environment installed
Repository: ${REPO_DIR}
Conda environment: adsmt (defined by the upstream env.yml)
WSL distribution: dedicated instance; default user is ${TARGET_USER}
GPU: check CUDA availability in the application diagnostic panel
Note: no model checkpoint is bundled or downloaded by this installer.
STATUS
chown "$TARGET_USER:$TARGET_USER" "${TARGET_HOME}/ADSMT_SETUP_STATUS.txt"

log "Provisioning completed."
log "Repository: ${REPO_DIR}"
log "Conda environment: adsmt"
log "The WSL distribution uses Windows NVIDIA drivers for GPU passthrough; no Linux NVIDIA driver was installed."
