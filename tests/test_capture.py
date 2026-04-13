"""Этап 1: Запись 5 секунд системного звука в test.wav."""

import subprocess
import sounddevice as sd
import numpy as np
import wave
import sys

DURATION = 5  # секунд
SAMPLERATE = 48000
CHANNELS = 2


def find_monitor_source():
    """Находит monitor source через pactl."""
    try:
        result = subprocess.run(
            ["pactl", "list", "short", "sources"],
            capture_output=True, text=True
        )
        for line in result.stdout.splitlines():
            if "monitor" in line.lower():
                return line.split("\t")[1]
    except FileNotFoundError:
        pass
    return None


def find_pulse_device():
    """Находит индекс pulse-устройства в sounddevice."""
    devices = sd.query_devices()
    for i, d in enumerate(devices):
        if d["name"] == "pulse" and d["max_input_channels"] > 0:
            return i
    return None


def main():
    monitor_name = find_monitor_source()
    if monitor_name is None:
        print("Ошибка: monitor source не найден через pactl!")
        sys.exit(1)

    pulse_dev = find_pulse_device()
    if pulse_dev is None:
        print("Ошибка: pulse устройство не найдено в sounddevice!")
        print("Доступные input-устройства:")
        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] > 0:
                print(f"  [{i}] {d['name']}")
        sys.exit(1)

    # Переключаем default source на monitor
    subprocess.run(["pactl", "set-default-source", monitor_name], check=True)

    print(f"Monitor source: {monitor_name}")
    print(f"Устройство sounddevice: [{pulse_dev}] pulse")
    print(f"Запись {DURATION} сек...")

    audio = sd.rec(
        int(DURATION * SAMPLERATE),
        samplerate=SAMPLERATE,
        channels=CHANNELS,
        dtype="int16",
        device=pulse_dev,
    )
    sd.wait()

    output_path = "test.wav"
    with wave.open(output_path, "w") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)  # int16 = 2 bytes
        wf.setframerate(SAMPLERATE)
        wf.writeframes(audio.tobytes())

    print(f"Сохранено в {output_path}")
    print(f"Размер: {audio.shape}, макс. амплитуда: {np.abs(audio).max()}")


if __name__ == "__main__":
    main()
