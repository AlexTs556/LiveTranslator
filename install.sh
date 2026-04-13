#!/bin/bash
set -e

APP_NAME="live-translator"
INSTALL_DIR="$HOME/.local/share/$APP_NAME"
DESKTOP_FILE="$HOME/.local/share/applications/$APP_NAME.desktop"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=== Live Translator — Установка ==="
echo

# Проверка Python 3.10+
if ! command -v python3 &>/dev/null; then
    echo "Ошибка: Python3 не найден. Установите python3."
    exit 1
fi

PY_VERSION=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
PY_MAJOR=$(echo "$PY_VERSION" | cut -d. -f1)
PY_MINOR=$(echo "$PY_VERSION" | cut -d. -f2)

if [ "$PY_MAJOR" -lt 3 ] || ([ "$PY_MAJOR" -eq 3 ] && [ "$PY_MINOR" -lt 10 ]); then
    echo "Ошибка: Нужен Python 3.10+, найден $PY_VERSION"
    exit 1
fi
echo "[OK] Python $PY_VERSION"

# Проверка NVIDIA драйверов
if ! command -v nvidia-smi &>/dev/null; then
    echo "Предупреждение: nvidia-smi не найден. GPU-ускорение может не работать."
else
    GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
    echo "[OK] GPU: $GPU"
fi

# Проверка PipeWire/PulseAudio
if ! command -v pactl &>/dev/null; then
    echo "Ошибка: pactl не найден. Установите pipewire-pulse или pulseaudio-utils."
    exit 1
fi
echo "[OK] PulseAudio/PipeWire"

# Проверка libportaudio
if ! ldconfig -p 2>/dev/null | grep -q libportaudio; then
    echo "Предупреждение: libportaudio2 не найден. Установите: sudo apt install libportaudio2"
fi

# Проверка python3-venv
if ! python3 -m venv --help &>/dev/null 2>&1; then
    echo "Ошибка: python3-venv не установлен."
    echo "Установите: sudo apt install python${PY_VERSION}-venv"
    exit 1
fi

# Создание директории установки
echo
echo "Устанавливаю в $INSTALL_DIR ..."
mkdir -p "$INSTALL_DIR"

# Копирование файлов
cp "$SCRIPT_DIR/app.py" "$INSTALL_DIR/"
cp "$SCRIPT_DIR/requirements.txt" "$INSTALL_DIR/"
if [ -f "$SCRIPT_DIR/icon.png" ]; then
    cp "$SCRIPT_DIR/icon.png" "$INSTALL_DIR/"
fi

# Создание venv
if [ ! -d "$INSTALL_DIR/venv" ]; then
    echo "Создаю виртуальное окружение..."
    python3 -m venv "$INSTALL_DIR/venv"
fi

# Установка зависимостей
echo "Устанавливаю зависимости (это может занять несколько минут)..."
"$INSTALL_DIR/venv/bin/pip" install --upgrade pip -q
"$INSTALL_DIR/venv/bin/pip" install -r "$INSTALL_DIR/requirements.txt" -q

# Создание launcher-скрипта
cat > "$INSTALL_DIR/run.sh" << 'LAUNCHER'
#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/venv/bin/activate"
exec python "$SCRIPT_DIR/app.py" "$@"
LAUNCHER
chmod +x "$INSTALL_DIR/run.sh"

# Создание .desktop файла
mkdir -p "$(dirname "$DESKTOP_FILE")"
ICON_PATH="$INSTALL_DIR/icon.png"
if [ ! -f "$ICON_PATH" ]; then
    ICON_PATH="audio-input-microphone"
fi

cat > "$DESKTOP_FILE" << EOF
[Desktop Entry]
Name=Live Translator
Comment=Real-time speech recognition and translation
Exec=$INSTALL_DIR/run.sh
Icon=$ICON_PATH
Terminal=false
Type=Application
Categories=AudioVideo;Audio;Utility;
Keywords=translator;subtitles;speech;recognition;translation;
EOF

echo
echo "=== Установка завершена ==="
echo "Запуск: $INSTALL_DIR/run.sh"
echo "Или через меню приложений: Live Translator"
