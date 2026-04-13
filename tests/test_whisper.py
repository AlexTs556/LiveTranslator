"""Этап 2: Транскрипция test.wav через faster-whisper на GPU."""

import ctypes
import os
import site
import sys
import time
import glob as globmod

# Предзагрузка CUDA-библиотек из pip-пакетов nvidia через ctypes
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

from faster_whisper import WhisperModel

MODEL_SIZE = "medium"
DEVICE = "cuda"
COMPUTE_TYPE = "int8_float16"

WAV_PATH = os.path.join(os.path.dirname(__file__), "..", "test.wav")


def main():
    if not os.path.exists(WAV_PATH):
        print(f"Файл {WAV_PATH} не найден. Сначала запусти test_capture.py")
        sys.exit(1)

    print(f"Загружаю модель {MODEL_SIZE} на {DEVICE} ({COMPUTE_TYPE})...")
    t0 = time.time()
    model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
    print(f"Модель загружена за {time.time() - t0:.1f} сек")

    print(f"\nТранскрибирую {WAV_PATH}...")
    t0 = time.time()
    segments, info = model.transcribe(WAV_PATH, beam_size=5, vad_filter=True)

    print(f"Язык: {info.language} (вероятность {info.language_probability:.2f})")
    print(f"Длительность: {info.duration:.1f} сек\n")

    print("--- Результат ---")
    for segment in segments:
        print(f"[{segment.start:.1f}s - {segment.end:.1f}s] {segment.text}")

    print(f"\nОбработка заняла {time.time() - t0:.1f} сек")


if __name__ == "__main__":
    main()
