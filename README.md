[![en](https://img.shields.io/badge/lang-English-blue)](README.md) [![ru](https://img.shields.io/badge/lang-Русский-green)](README.ru.md)

# Live Translator

A Linux desktop application that captures system audio in real time (calls, videos, streams), recognizes speech, and translates it into a selected language.

Perfect for video calls (Teams, Google Meet, Zoom) — hear someone speaking a foreign language while the translation appears on screen.

## Features

- Capture any system audio via PipeWire/PulseAudio
- Speech recognition via [faster-whisper](https://github.com/SYSTRAN/faster-whisper) on GPU (CUDA)
- Translation through cloud and local LLMs:
  - **Groq** (cloud, free API) — llama-3.3-70b, llama-3.1-8b
  - **Ollama** (local) — Gemma 3 4B, Gemma 3 12B
- 16 languages for recognition and translation
- Context-aware translation — the model considers previous phrases for coherence
- Persistent settings between sessions
- Export text to file

## System Requirements

| Component | Requirement |
|-----------|------------|
| OS | Linux (Ubuntu 22.04+, Fedora 38+, Arch) |
| Python | 3.10+ |
| GPU | NVIDIA with CUDA support (GTX 1060+ / RTX) |
| VRAM | 2 GB+ (4 GB+ recommended) |
| Audio server | PipeWire (recommended) or PulseAudio |
| Drivers | NVIDIA proprietary (nvidia-driver-535+) |

## Installation

### 1. System dependencies

```bash
# Ubuntu / Debian
sudo apt install python3-venv libportaudio2 pipewire-pulse

# Fedora
sudo dnf install python3-devel portaudio pipewire-pulseaudio

# Arch
sudo pacman -S python portaudio pipewire-pulse
```

### 2. Install the application

```bash
git clone https://github.com/AlexTs556/LiveTranslator.git
cd LiveTranslator
bash install.sh
```

The script will automatically:
- Check Python, GPU, and audio server
- Create a virtual environment in `~/.local/share/live-translator/`
- Install Python dependencies (~2.2 GB, mostly CUDA libraries)
- Create a desktop menu shortcut

### 3. Set up translation

#### Option A: Groq (cloud, recommended to start)

1. Sign up at [console.groq.com](https://console.groq.com)
2. Create an API key (free)
3. Paste the key into the "Groq API Key" field in the app

#### Option B: Ollama (local)

```bash
# Install Ollama
curl -fsSL https://ollama.ai/install.sh | sh

# Download a model (pick one)
ollama pull gemma3:4b    # ~3 GB, fast
ollama pull gemma3:12b   # ~8 GB, better quality
```

## Usage

```bash
# Via launcher
~/.local/share/live-translator/run.sh

# Or from the app menu: "Live Translator"

# Or directly from the repo (for development)
cd LiveTranslator
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python app.py
```

### How to use

1. **Select a Whisper model** — `small` for speed/quality balance, `medium` or `large-v3` for better recognition
2. **Select audio language** — or leave "Auto-detect"
3. Click **Start** — system audio capture and recognition will begin
4. For translation:
   - Check the **Translation** checkbox
   - Select a **translation model** and **target language**
   - For Groq models, enter your **API key**
5. Recognized text appears on the left, translation on the right

## Project Structure

```
LiveTranslator/
├── app.py              # Main application (GUI + recognition + translation)
├── requirements.txt    # Python dependencies
├── install.sh          # Installation script
├── uninstall.sh        # Uninstallation script
├── tests/              # Component tests
│   ├── test_capture.py # Audio capture test
│   ├── test_whisper.py # Recognition test
│   └── live_console.py # Console transcription
├── CHANGELOG.md        # Change history
├── README.md           # This file
└── README.ru.md        # Russian documentation
```

## Uninstall

```bash
bash uninstall.sh
```

Removes the application, virtual environment, shortcut, and settings.

## License

MIT
