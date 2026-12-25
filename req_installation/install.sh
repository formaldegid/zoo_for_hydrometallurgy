set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"
REQ_FILE="$ROOT_DIR/requirements.txt"
VENV_DIR="$ROOT_DIR/.venv"

if [ ! -f "$REQ_FILE" ]; then
    echo "Ошибка: файл requirements.txt не найден в $ROOT_DIR."
    exit 1
fi

if [ ! -d "$VENV_DIR" ]; then
    echo "Создаю виртуальное окружение в $VENV_DIR..."
    python3 -m venv "$VENV_DIR"
fi

echo "Активирую окружение и устанавливаю пакеты..."
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip
pip install -r "$REQ_FILE"

echo "Готово!"