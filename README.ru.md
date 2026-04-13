[![en](https://img.shields.io/badge/lang-English-blue)](README.md) [![ru](https://img.shields.io/badge/lang-Русский-green)](README.ru.md)

# Live Translator

Десктопное приложение для Linux, которое в реальном времени захватывает системное аудио (звонки, видео, стримы), распознаёт речь и переводит её на выбранный язык.

Идеально подходит для видеозвонков (Teams, Google Meet, Zoom) — слышите собеседника на иностранном языке, а на экране появляется перевод.

## Возможности

- Захват любого системного аудио через PipeWire/PulseAudio
- Распознавание речи через [faster-whisper](https://github.com/SYSTRAN/faster-whisper) на GPU (CUDA)
- Перевод через облачные и локальные LLM:
  - **Groq** (облако, бесплатный API) — llama-3.3-70b, llama-3.1-8b
  - **Ollama** (локально) — Gemma 3 4B, Gemma 3 12B
- Поддержка 16 языков распознавания и перевода
- Контекстный перевод — модель учитывает предыдущие фразы для связности
- Сохранение настроек между запусками
- Экспорт текста в файл

## Системные требования

| Компонент | Требование |
|-----------|-----------|
| ОС | Linux (Ubuntu 22.04+, Fedora 38+, Arch) |
| Python | 3.10+ |
| GPU | NVIDIA с поддержкой CUDA (GTX 1060+ / RTX) |
| VRAM | 2 ГБ+ (рекомендуется 4 ГБ+) |
| Аудиосервер | PipeWire (рекомендуется) или PulseAudio |
| Драйверы | NVIDIA проприетарные (nvidia-driver-535+) |

## Установка

### 1. Системные зависимости

```bash
# Ubuntu / Debian
sudo apt install python3-venv libportaudio2 pipewire-pulse

# Fedora
sudo dnf install python3-devel portaudio pipewire-pulseaudio

# Arch
sudo pacman -S python portaudio pipewire-pulse
```

### 2. Установка приложения

```bash
git clone https://github.com/AlexTs556/LiveTranslator.git
cd LiveTranslator
bash install.sh
```

Скрипт автоматически:
- Проверит Python, GPU, аудиосервер
- Создаст виртуальное окружение в `~/.local/share/live-translator/`
- Установит Python-зависимости (~2.2 ГБ, в основном CUDA-библиотеки)
- Создаст ярлык в меню приложений

### 3. Настройка перевода

#### Вариант A: Groq (облако, рекомендуется для начала)

1. Зарегистрируйтесь на [console.groq.com](https://console.groq.com)
2. Создайте API-ключ (бесплатно)
3. Вставьте ключ в поле "Groq API Key" в приложении

#### Вариант B: Ollama (локально)

```bash
# Установка Ollama
curl -fsSL https://ollama.ai/install.sh | sh

# Загрузка модели (выберите одну)
ollama pull gemma3:4b    # ~3 ГБ, быстрая
ollama pull gemma3:12b   # ~8 ГБ, качественнее
```

## Запуск

```bash
# Через launcher
~/.local/share/live-translator/run.sh

# Или через меню приложений: "Live Translator"

# Или напрямую из репозитория (для разработки)
cd LiveTranslator
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python app.py
```

## Использование

1. **Выберите модель Whisper** — `small` для баланса скорости/качества, `medium` или `large-v3` для лучшего распознавания
2. **Выберите язык аудио** — или оставьте "Автоопределение"
3. Нажмите **Старт** — начнётся захват и распознавание системного аудио
4. Для перевода:
   - Отметьте чекбокс **Перевод**
   - Выберите **модель перевода** и **целевой язык**
   - Для Groq-моделей введите **API-ключ**
5. Распознанный текст появится слева, перевод — справа

## Структура проекта

```
LiveTranslator/
├── app.py              # Главное приложение (GUI + распознавание + перевод)
├── requirements.txt    # Python-зависимости
├── install.sh          # Скрипт установки
├── uninstall.sh        # Скрипт удаления
├── tests/              # Тесты отдельных компонентов
│   ├── test_capture.py # Тест захвата аудио
│   ├── test_whisper.py # Тест распознавания
│   └── live_console.py # Консольная транскрипция
├── CHANGELOG.md        # История изменений
├── README.md           # Документация (English)
└── README.ru.md        # Документация (Русский)
```

## Удаление

```bash
bash uninstall.sh
```

Удаляет приложение, виртуальное окружение, ярлык и настройки.

## Лицензия

MIT
