"""Этап 3: Реал-тайм распознавание системного звука в консоли."""

import ctypes
import os
import site
import glob as globmod

# Предзагрузка CUDA-библиотек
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

import subprocess
import queue
import threading
import sys
import time
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

# --- Параметры ---
MODEL_SIZE = "medium"
DEVICE = "cuda"
COMPUTE_TYPE = "int8_float16"
BLOCK_SECONDS = 5
SAMPLERATE = 16000  # Whisper ожидает 16 kHz
CHANNELS = 1        # Whisper ожидает моно


def find_monitor_source():
    """Находит monitor source через pactl."""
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
    """Находит индекс pulse-устройства в sounddevice."""
    for i, d in enumerate(sd.query_devices()):
        if d["name"] == "pulse" and d["max_input_channels"] > 0:
            return i
    return None


def main():
    # Найти monitor source
    monitor_name = find_monitor_source()
    if monitor_name is None:
        print("Ошибка: monitor source не найден!")
        sys.exit(1)

    pulse_dev = find_pulse_device()
    if pulse_dev is None:
        print("Ошибка: pulse устройство не найдено!")
        sys.exit(1)

    subprocess.run(["pactl", "set-default-source", monitor_name], check=True)
    print(f"Monitor: {monitor_name}", flush=True)

    # Загрузка модели
    print(f"Загружаю модель {MODEL_SIZE}...")
    model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
    print("Модель загружена. Слушаю... (Ctrl+C для остановки)\n", flush=True)

    # Очередь для аудио-чанков
    audio_queue = queue.Queue()

    def audio_callback(indata, frames, time_info, status):
        if status:
            print(f"[аудио] {status}", file=sys.stderr)
        audio_queue.put(indata.copy())

    # Запуск потока записи
    stream = sd.InputStream(
        device=pulse_dev,
        samplerate=SAMPLERATE,
        channels=CHANNELS,
        dtype="float32",
        blocksize=int(SAMPLERATE * 0.5),  # чанки по 0.5 сек
        callback=audio_callback,
    )

    buffer = np.empty((0,), dtype=np.float32)
    block_samples = int(BLOCK_SECONDS * SAMPLERATE)

    try:
        with stream:
            while True:
                # Собираем чанки в буфер
                chunk = audio_queue.get()
                buffer = np.append(buffer, chunk.flatten())

                if len(buffer) >= block_samples:
                    # Транскрибируем накопленный буфер
                    audio_data = buffer[:block_samples]
                    buffer = buffer[block_samples:]

                    segments, info = model.transcribe(
                        audio_data,
                        vad_filter=True,
                        beam_size=1,
                    )

                    for segment in segments:
                        text = segment.text.strip()
                        if text:
                            print(f"[{info.language}] {text}", flush=True)

    except KeyboardInterrupt:
        print("\nОстановлено.")


if __name__ == "__main__":
    main()
