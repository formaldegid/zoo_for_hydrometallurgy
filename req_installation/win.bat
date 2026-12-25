@echo off
chcp 65001 > nul

set "ROOT_DIR=%~dp0.."
set "REQ_FILE=%ROOT_DIR%\requirements.txt"
set "VENV_DIR=%ROOT_DIR%\.venv"

if not exist "%REQ_FILE%" (
    echo Ошибка: файл requirements.txt не найден в %ROOT_DIR%.
    pause
    exit /b 1
)

if not exist "%VENV_DIR%" (
    echo Создаю виртуальное окружение в %VENV_DIR%...
    python -m venv "%VENV_DIR%"
)

echo Активирую окружение и устанавливаю пакеты...
call "%VENV_DIR%\Scripts\activate.bat"
python -m pip install --upgrade pip
pip install -r "%REQ_FILE%"

echo Готово!
pause
