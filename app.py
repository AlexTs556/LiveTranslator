"""Live Translator — GUI-приложение для распознавания и перевода речи в реальном времени."""

import ctypes
import os
import site
import glob as globmod

# Предзагрузка CUDA-библиотек до импорта ctranslate2/faster_whisper
_sp = site.getsitepackages()[0]
for _lib_pattern in [
    os.path.join(_sp, "nvidia", "cublas", "lib", "libcublas.so.*"),
    os.path.join(_sp, "nvidia", "cublas", "lib", "libcublasLt.so.*"),
    os.path.join(_sp, "nvidia", "cudnn", "lib", "libcudnn.so.*"),
]:
    for _lib_path in globmod.glob(_lib_pattern):
        try:
            ctypes.cdll.LoadLibrary(_lib_path)
        except OSError:
            pass

import json
import subprocess
import queue
import threading
import sys
import urllib.request
import urllib.error
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

from PySide6.QtCore import Qt, QThread, Signal, Slot, QSettings
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QTextEdit, QLabel, QCheckBox, QComboBox, QSplitter,
    QFileDialog, QMessageBox, QLineEdit,
)

# --- Параметры ---
DEVICE = "cuda"
COMPUTE_TYPE = "int8_float16"
BLOCK_SECONDS = 5
SAMPLERATE = 16000
CHANNELS = 1
OLLAMA_URL = "http://localhost:11434"
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
CONTEXT_SENTENCES_LOCAL = 5
CONTEXT_SENTENCES_CLOUD = 15

WHISPER_MODELS = ["tiny", "small", "medium", "large-v3"]

# Модели перевода
TRANSLATION_MODELS = {
    "Groq llama-3.3-70b (облако, быстрый)": "groq:llama-3.3-70b-versatile",
    "Groq llama-3.1-8b (облако, быстрый)": "groq:llama-3.1-8b-instant",
    "Gemma 3 4B (Ollama, локальный)": "ollama:gemma3:4b",
    "Gemma 3 12B (Ollama, локальный)": "ollama:gemma3:12b",
}

# Языки исходного аудио для Whisper (None = автоопределение)
SOURCE_LANGS = {
    "Автоопределение": None,
    "English": "en",
    "Русский": "ru",
    "Deutsch": "de",
    "Français": "fr",
    "Español": "es",
    "Italiano": "it",
    "Português": "pt",
    "中文": "zh",
    "日本語": "ja",
    "한국어": "ko",
    "العربية": "ar",
    "हिन्दी": "hi",
    "Türkçe": "tr",
    "Polski": "pl",
    "Українська": "uk",
}

# Маппинг языков перевода
LANG_MAP = {
    "Русский": "Russian",
    "English": "English",
    "Deutsch": "German",
    "Français": "French",
    "Español": "Spanish",
    "Italiano": "Italian",
    "Português": "Portuguese",
    "中文": "Chinese",
    "日本語": "Japanese",
    "한국어": "Korean",
    "العربية": "Arabic",
    "हिन्दी": "Hindi",
    "Türkçe": "Turkish",
    "Polski": "Polish",
    "Українська": "Ukrainian",
}


def find_monitor_source():
    try:
        result = subprocess.run(
            ["pactl", "list", "short", "sources"],
            capture_output=True, text=True,
        )
        for line in result.stdout.splitlines():
            if "monitor" in line.lower():
                return line.split("\t")[1]
    except FileNotFoundError:
        pass
    return None


def find_pulse_device():
    for i, d in enumerate(sd.query_devices()):
        if d["name"] == "pulse" and d["max_input_channels"] > 0:
            return i
    return None


def _build_translate_prompt(text, target_lang_name, context_lines, use_rich_context=False):
    """Общий промпт для перевода (Ollama и Groq)."""
    context_block = ""
    if context_lines:
        context_block = (
            "Previous conversation context (use for coherence, do NOT translate these):\n"
            + "\n".join(context_lines)
            + "\n\n"
        )

    if use_rich_context and context_lines:
        return (
            f"You are a professional real-time interpreter for a video call. "
            f"Your task is to produce a fluent, natural {target_lang_name} translation.\n\n"
            f"{context_block}"
            f"Now translate the next segment to {target_lang_name}. "
            f"Use the conversation context above to resolve ambiguous words, pronouns, "
            f"and maintain consistent terminology. "
            f"Output ONLY the {target_lang_name} translation, nothing else.\n\n"
            f"Segment: {text}\n\n"
            f"Translation:"
        )

    return (
        f"{context_block}"
        f"You are a professional translator. "
        f"Translate the following text to {target_lang_name}. "
        f"IMPORTANT: Output ONLY the {target_lang_name} translation. "
        f"Do NOT output any other language. Do NOT add explanations or comments.\n\n"
        f"Text: {text}\n\n"
        f"Translation to {target_lang_name}:"
    )


def ollama_translate(text, target_lang_name, context_lines, ollama_model):
    """Перевод через Ollama API."""
    prompt = _build_translate_prompt(text, target_lang_name, context_lines)

    payload = json.dumps({
        "model": ollama_model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1, "num_gpu": 12},
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("response", "").strip()


def groq_translate(text, target_lang_name, context_lines, groq_model, api_key):
    """Перевод через Groq API (через curl для совместимости)."""
    prompt = _build_translate_prompt(text, target_lang_name, context_lines, use_rich_context=True)

    payload = json.dumps({
        "model": groq_model,
        "messages": [
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.1,
        "max_tokens": 1024,
    })

    result = subprocess.run(
        [
            "curl", "-s", GROQ_API_URL,
            "-H", f"Authorization: Bearer {api_key}",
            "-H", "Content-Type: application/json",
            "-d", payload,
        ],
        capture_output=True, text=True, timeout=30,
    )
    if result.returncode != 0:
        raise RuntimeError(f"curl error: {result.stderr}")
    data = json.loads(result.stdout)
    if "error" in data:
        raise RuntimeError(data["error"].get("message", str(data["error"])))
    return data["choices"][0]["message"]["content"].strip()


def check_ollama_model(ollama_model):
    """Проверяет, доступна ли модель в Ollama."""
    try:
        req = urllib.request.Request(f"{OLLAMA_URL}/api/tags")
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        available = [m["name"] for m in data.get("models", [])]
        return ollama_model in available or f"{ollama_model}:latest" in available
    except Exception:
        return False


def check_groq_api(api_key):
    """Проверяет работоспособность Groq API."""
    try:
        payload = json.dumps({
            "model": "llama-3.1-8b-instant",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 5,
        }).encode("utf-8")
        req = urllib.request.Request(
            GROQ_API_URL,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status == 200
    except Exception:
        return False


class AudioWorker(QThread):
    """Поток захвата звука, распознавания и перевода."""

    text_ready = Signal(str, str)
    status_changed = Signal(str)

    def __init__(self):
        super().__init__()
        self.running = False
        self.model = None
        self.model_size = "medium"
        self.source_lang = None
        self.translate_enabled = False
        self.translation_model = "groq:llama-3.3-70b-versatile"
        self.target_lang_name = "Russian"
        self.groq_api_key = ""
        self.context_history = []
        self._translate_queue = queue.Queue()
        self._translate_thread = None

    def translate(self, text):
        is_cloud = self.translation_model.startswith("groq:")
        ctx_size = CONTEXT_SENTENCES_CLOUD if is_cloud else CONTEXT_SENTENCES_LOCAL
        context = self.context_history[-ctx_size:]

        if is_cloud:
            groq_model = self.translation_model.split(":", 1)[1]
            result = groq_translate(text, self.target_lang_name, context, groq_model, self.groq_api_key)
        elif self.translation_model.startswith("ollama:"):
            ollama_model = self.translation_model.split(":", 1)[1]
            result = ollama_translate(text, self.target_lang_name, context, ollama_model)
        else:
            result = text

        self.context_history.append(text)
        return result

    def run(self):
        self.running = True
        self.context_history.clear()

        # Найти устройства
        monitor_name = find_monitor_source()
        if monitor_name is None:
            self.status_changed.emit("Ошибка: monitor source не найден! Нужен PipeWire/PulseAudio.")
            return

        pulse_dev = find_pulse_device()
        if pulse_dev is None:
            self.status_changed.emit("Ошибка: pulse устройство не найдено!")
            return

        subprocess.run(["pactl", "set-default-source", monitor_name], check=True)

        # Проверка движка перевода
        if self.translate_enabled:
            if self.translation_model.startswith("ollama:"):
                ollama_model = self.translation_model.split(":", 1)[1]
                if not check_ollama_model(ollama_model):
                    self.status_changed.emit(
                        f"Ошибка: модель {ollama_model} не найдена. "
                        f"Установите: ollama pull {ollama_model}"
                    )
                    return
                self.status_changed.emit(f"Прогреваю {ollama_model}...")
                try:
                    ollama_translate("Hello", "Russian", [], ollama_model)
                except Exception:
                    pass

            elif self.translation_model.startswith("groq:"):
                if not self.groq_api_key:
                    self.status_changed.emit("Ошибка: укажите Groq API ключ в настройках")
                    return

        # Загрузка модели Whisper
        if self.model is None:
            self.status_changed.emit(f"Загружаю модель {self.model_size}...")
            try:
                self.model = WhisperModel(self.model_size, device=DEVICE, compute_type=COMPUTE_TYPE)
            except Exception as e:
                self.status_changed.emit(f"Ошибка загрузки модели: {e}")
                return

        self.status_changed.emit("Слушаю...")

        # Запуск фонового потока перевода
        self._translate_queue = queue.Queue()

        def translate_worker():
            while self.running or not self._translate_queue.empty():
                try:
                    text = self._translate_queue.get(timeout=1)
                except queue.Empty:
                    continue
                while not self._translate_queue.empty():
                    try:
                        text = self._translate_queue.get_nowait()
                    except queue.Empty:
                        break
                try:
                    translation = self.translate(text)
                    self.text_ready.emit("", translation)
                except Exception as e:
                    self.text_ready.emit("", f"[ошибка перевода: {e}]")

        self._translate_thread = threading.Thread(target=translate_worker, daemon=True)
        self._translate_thread.start()

        # Очередь аудио
        audio_queue = queue.Queue()

        def audio_callback(indata, frames, time_info, status):
            if self.running:
                audio_queue.put(indata.copy())

        stream = sd.InputStream(
            device=pulse_dev,
            samplerate=SAMPLERATE,
            channels=CHANNELS,
            dtype="float32",
            blocksize=int(SAMPLERATE * 0.5),
            callback=audio_callback,
        )

        buffer = np.empty((0,), dtype=np.float32)
        block_samples = int(BLOCK_SECONDS * SAMPLERATE)

        try:
            with stream:
                while self.running:
                    try:
                        chunk = audio_queue.get(timeout=0.5)
                    except queue.Empty:
                        continue

                    buffer = np.append(buffer, chunk.flatten())

                    if len(buffer) >= block_samples:
                        audio_data = buffer[:block_samples]
                        buffer = buffer[block_samples:]

                        segments, info = self.model.transcribe(
                            audio_data,
                            vad_filter=True,
                            beam_size=1,
                            language=self.source_lang,
                        )

                        texts = []
                        for segment in segments:
                            text = segment.text.strip()
                            if text:
                                texts.append(text)

                        if texts:
                            full_text = " ".join(texts)
                            self.text_ready.emit(full_text, "")
                            if self.translate_enabled:
                                self._translate_queue.put(full_text)
        except Exception as e:
            self.status_changed.emit(f"Ошибка: {e}")

        if self._translate_thread:
            self._translate_thread.join(timeout=15)

        self.status_changed.emit("Остановлено")

    def stop(self):
        self.running = False


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Live Translator")
        self.settings = QSettings("LiveTranslator", "LiveTranslator")

        # --- Кнопки ---
        self.btn_start = QPushButton("Старт")
        self.btn_stop = QPushButton("Стоп")
        self.btn_stop.setEnabled(False)
        self.btn_clear = QPushButton("Очистить")
        self.btn_save = QPushButton("Сохранить в файл")

        # --- Настройки Whisper ---
        self.cmb_model = QComboBox()
        self.cmb_model.addItems(WHISPER_MODELS)
        self.cmb_model.setCurrentText(self.settings.value("model_size", "medium"))

        self.cmb_source_lang = QComboBox()
        self.cmb_source_lang.addItems(SOURCE_LANGS.keys())
        self.cmb_source_lang.setCurrentText(self.settings.value("source_lang", "Автоопределение"))

        # --- Перевод ---
        self.chk_translate = QCheckBox("Перевод")
        self.chk_translate.setChecked(self.settings.value("translate_enabled", False, type=bool))

        self.cmb_translation_model = QComboBox()
        self.cmb_translation_model.addItems(TRANSLATION_MODELS.keys())
        saved_tr_model = self.settings.value("translation_model", list(TRANSLATION_MODELS.keys())[0])
        if saved_tr_model in TRANSLATION_MODELS:
            self.cmb_translation_model.setCurrentText(saved_tr_model)
        self.cmb_translation_model.setEnabled(self.chk_translate.isChecked())

        self.cmb_lang = QComboBox()
        self.cmb_lang.addItems(LANG_MAP.keys())
        self.cmb_lang.setCurrentText(self.settings.value("target_lang", "Русский"))
        self.cmb_lang.setEnabled(self.chk_translate.isChecked())

        # --- Groq API Key ---
        self.lbl_groq = QLabel("Groq API:")
        self.txt_groq_key = QLineEdit()
        self.txt_groq_key.setPlaceholderText("Вставьте Groq API ключ...")
        self.txt_groq_key.setEchoMode(QLineEdit.Password)
        self.txt_groq_key.setText(self.settings.value("groq_api_key", ""))
        self.txt_groq_key.setMaximumWidth(300)
        groq_visible = self._is_groq_selected()
        self.lbl_groq.setVisible(groq_visible)
        self.txt_groq_key.setVisible(groq_visible)

        # --- Текстовые поля ---
        self.text_original = QTextEdit()
        self.text_original.setReadOnly(True)
        self.text_translation = QTextEdit()
        self.text_translation.setReadOnly(True)

        self.label_original = QLabel("Распознанный текст:")
        self.label_translation = QLabel("Перевод:")

        self.status_label = QLabel("Готово")

        # Splitter
        self.splitter = QSplitter(Qt.Horizontal)

        left_widget = QWidget()
        left_layout = QVBoxLayout()
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(self.label_original)
        left_layout.addWidget(self.text_original)
        left_widget.setLayout(left_layout)

        self.right_widget = QWidget()
        right_layout = QVBoxLayout()
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.addWidget(self.label_translation)
        right_layout.addWidget(self.text_translation)
        self.right_widget.setLayout(right_layout)

        self.splitter.addWidget(left_widget)
        self.splitter.addWidget(self.right_widget)

        translate_on = self.chk_translate.isChecked()
        self.right_widget.setVisible(translate_on)
        self.label_translation.setVisible(translate_on)
        self.text_translation.setVisible(translate_on)

        # --- Layout ---
        row1 = QHBoxLayout()
        row1.addWidget(self.btn_start)
        row1.addWidget(self.btn_stop)
        row1.addWidget(self.btn_clear)
        row1.addWidget(self.btn_save)
        row1.addStretch()
        row1.addWidget(QLabel("Модель:"))
        row1.addWidget(self.cmb_model)
        row1.addWidget(QLabel("Язык аудио:"))
        row1.addWidget(self.cmb_source_lang)

        row2 = QHBoxLayout()
        row2.addStretch()
        row2.addWidget(self.chk_translate)
        row2.addWidget(QLabel("Движок:"))
        row2.addWidget(self.cmb_translation_model)
        row2.addWidget(QLabel("→"))
        row2.addWidget(self.cmb_lang)
        row2.addWidget(self.lbl_groq)
        row2.addWidget(self.txt_groq_key)

        main_layout = QVBoxLayout()
        main_layout.addLayout(row1)
        main_layout.addLayout(row2)
        main_layout.addWidget(self.splitter)
        main_layout.addWidget(self.status_label)

        container = QWidget()
        container.setLayout(main_layout)
        self.setCentralWidget(container)

        geom = self.settings.value("geometry")
        if geom:
            self.restoreGeometry(geom)
        else:
            self.resize(900, 600)

        # Worker
        self.worker = AudioWorker()
        self._sync_worker_settings()

        self.worker.text_ready.connect(self.on_text)
        self.worker.status_changed.connect(self.on_status)
        self.worker.finished.connect(self.on_worker_finished)

        self.btn_start.clicked.connect(self.start_listening)
        self.btn_stop.clicked.connect(self.stop_listening)
        self.btn_clear.clicked.connect(self.clear_text)
        self.btn_save.clicked.connect(self.save_to_file)
        self.chk_translate.toggled.connect(self.on_translate_toggled)
        self.cmb_lang.currentTextChanged.connect(self.on_lang_changed)
        self.cmb_model.currentTextChanged.connect(self.on_model_changed)
        self.cmb_source_lang.currentTextChanged.connect(self.on_source_lang_changed)
        self.cmb_translation_model.currentTextChanged.connect(self.on_translation_model_changed)

    def _is_groq_selected(self):
        tr_key = self.cmb_translation_model.currentText()
        return TRANSLATION_MODELS.get(tr_key, "").startswith("groq:")

    def _sync_worker_settings(self):
        self.worker.model_size = self.cmb_model.currentText()
        self.worker.source_lang = SOURCE_LANGS.get(self.cmb_source_lang.currentText())
        self.worker.translate_enabled = self.chk_translate.isChecked()
        tr_key = self.cmb_translation_model.currentText()
        self.worker.translation_model = TRANSLATION_MODELS.get(tr_key, list(TRANSLATION_MODELS.values())[0])
        lang_key = self.cmb_lang.currentText()
        if lang_key in LANG_MAP:
            self.worker.target_lang_name = LANG_MAP[lang_key]
        self.worker.groq_api_key = self.txt_groq_key.text().strip()

    @Slot()
    def start_listening(self):
        self._sync_worker_settings()
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.cmb_model.setEnabled(False)
        self.worker.start()

    @Slot()
    def stop_listening(self):
        self.btn_stop.setEnabled(False)
        self.worker.stop()

    @Slot()
    def on_worker_finished(self):
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.cmb_model.setEnabled(True)

    @Slot()
    def clear_text(self):
        self.text_original.clear()
        self.text_translation.clear()
        self.worker.context_history.clear()

    @Slot()
    def save_to_file(self):
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить текст", "", "Text files (*.txt)")
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write("=== Распознанный текст ===\n")
                f.write(self.text_original.toPlainText())
                if self.text_translation.toPlainText():
                    f.write("\n\n=== Перевод ===\n")
                    f.write(self.text_translation.toPlainText())
            self.status_label.setText(f"Сохранено: {path}")
        except Exception as e:
            QMessageBox.warning(self, "Ошибка", f"Не удалось сохранить: {e}")

    @Slot(bool)
    def on_translate_toggled(self, checked):
        self.cmb_lang.setEnabled(checked)
        self.cmb_translation_model.setEnabled(checked)
        self.right_widget.setVisible(checked)
        self.label_translation.setVisible(checked)
        self.text_translation.setVisible(checked)
        self.worker.translate_enabled = checked
        groq_visible = checked and self._is_groq_selected()
        self.lbl_groq.setVisible(groq_visible)
        self.txt_groq_key.setVisible(groq_visible)

    @Slot(str)
    def on_lang_changed(self, lang_name):
        if lang_name in LANG_MAP:
            self.worker.target_lang_name = LANG_MAP[lang_name]

    @Slot(str)
    def on_model_changed(self, model_name):
        self.worker.model = None
        self.worker.model_size = model_name

    @Slot(str)
    def on_source_lang_changed(self, lang_name):
        self.worker.source_lang = SOURCE_LANGS.get(lang_name)

    @Slot(str)
    def on_translation_model_changed(self, display_name):
        self.worker.translation_model = TRANSLATION_MODELS.get(
            display_name, list(TRANSLATION_MODELS.values())[0]
        )
        groq_visible = self.chk_translate.isChecked() and self._is_groq_selected()
        self.lbl_groq.setVisible(groq_visible)
        self.txt_groq_key.setVisible(groq_visible)

    @Slot(str, str)
    def on_text(self, original, translation):
        if original:
            self.text_original.append(original)
            sb = self.text_original.verticalScrollBar()
            sb.setValue(sb.maximum())

        if translation:
            self.text_translation.append(translation)
            sb2 = self.text_translation.verticalScrollBar()
            sb2.setValue(sb2.maximum())

    @Slot(str)
    def on_status(self, text):
        self.status_label.setText(text)

    def closeEvent(self, event):
        self.settings.setValue("geometry", self.saveGeometry())
        self.settings.setValue("model_size", self.cmb_model.currentText())
        self.settings.setValue("source_lang", self.cmb_source_lang.currentText())
        self.settings.setValue("translate_enabled", self.chk_translate.isChecked())
        self.settings.setValue("target_lang", self.cmb_lang.currentText())
        self.settings.setValue("translation_model", self.cmb_translation_model.currentText())
        self.settings.setValue("groq_api_key", self.txt_groq_key.text().strip())

        if self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(5000)
        event.accept()


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
