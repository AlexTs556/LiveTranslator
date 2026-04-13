#!/bin/bash
set -e

APP_NAME="live-translator"
INSTALL_DIR="$HOME/.local/share/$APP_NAME"
DESKTOP_FILE="$HOME/.local/share/applications/$APP_NAME.desktop"

echo "=== Live Translator — Удаление ==="
echo

if [ -d "$INSTALL_DIR" ]; then
    echo "Удаляю $INSTALL_DIR ..."
    rm -rf "$INSTALL_DIR"
    echo "[OK] Файлы удалены"
else
    echo "Директория $INSTALL_DIR не найдена"
fi

if [ -f "$DESKTOP_FILE" ]; then
    rm "$DESKTOP_FILE"
    echo "[OK] Ярлык удалён"
else
    echo "Ярлык $DESKTOP_FILE не найден"
fi

# Очистка QSettings
SETTINGS_DIR="$HOME/.config/LiveTranslator"
if [ -d "$SETTINGS_DIR" ]; then
    rm -rf "$SETTINGS_DIR"
    echo "[OK] Настройки удалены"
fi

echo
echo "=== Удаление завершено ==="
