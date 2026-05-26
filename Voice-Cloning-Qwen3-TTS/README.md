# Qwen3-TTS Voice Cloning

Welcome! This repository features a state-of-the-art, zero-shot voice cloning pipeline built on top of the **Qwen3-TTS** model family.

Developed and maintained by: **Wilfred, Junior AI Engineer** 🚀

---

## Overview

Voice cloning historically required hundreds of audio samples, complex neural network architecture training, and long GPU hours. With **Qwen3-TTS**, we perform **zero-shot voice cloning** with high fidelity in just seconds. 

By passing a single short reference audio clip (WAV) along with its transcription, the model extracts the speaker's vocal embeddings, prosody, and tone, and synthesizes any target text in that exact voice. No fine-tuning, no adapters, no complex training pipelines.

### Features
- **Zero-Shot Voice Cloning**: Instant voice replication using a single audio sample (5–10 seconds).
- **High-Fidelity Audio**: Utilizes advanced speech tokenizers and neural audio synthesis.
- **Robust CLI Tool**: A clean, fully configurable Python script to automate inference on custom scripts.
- **Hardware Agnostic**: Automatic acceleration fallback (`CUDA` if a compatible GPU is available, otherwise `CPU`).

---

## Project Structure

```
Voice-Cloning/
├── voice/                              # Local Python virtual environment (ignored in Git)
├── Voice-Cloning-Qwen3-TTS/            # Core project workspace
│   ├── clone_voice.py                  # CLI inference script (converted from Jupyter notebook)
│   ├── requirements.txt                # Python package requirements
│   └── Real Voice.wav                  # Sample reference voice clip
└── README.md                           # Project documentation (this file)
```

> [!NOTE]
> The `voice/` directory contains the Python local virtual environment containing all specific PyTorch and HuggingFace dependencies. It is ignored by Git to keep the repository lightweight.

---

## Setup Instructions

Follow these steps to configure your local machine and run the voice cloning model.

### 1. Activate the Virtual Environment
We use the local virtual environment named `voice`. Open your terminal/command line in the root directory and run:

- **Windows (PowerShell)**:
  ```powershell
  ..\voice\Scripts\activate
  ```
- **Windows (CMD)**:
  ```cmd
  ..\voice\Scripts\activate.bat
  ```
- **macOS / Linux**:
  ```bash
  source ..\voice\bin\activate
  ```

### 2. Install Dependencies
Navigate into the workspace folder and install the required Python packages:

```bash
cd Voice-Cloning-Qwen3-TTS
pip install -r requirements.txt
```

---

## Usage Guide

We have turned the original Jupyter notebook (`01_voice-cloning.ipynb`) into a clean and production-ready command-line script: `clone_voice.py`.

Run it directly from your terminal using the following options:

### Basic Command
```bash
python clone_voice.py --ref_audio "Real Voice.wav" --ref_text "Transcription of reference audio" --text "Target text to be spoken by the cloned voice" --output "cloned_speech.wav"
```

### Argument Parameters
- `--ref_audio`: Path to the reference voice WAV file (default: `Real Voice.wav`).
- `--ref_text` *(Required)*: The exact text spoken in the reference audio.
- `--text` *(Required)*: The target text you want to synthesize in the cloned voice.
- `--output`: Path/filename for the output WAV file (default: `cloned_speech.wav`).
- `--model_name`: Pretrained model size (`Qwen/Qwen3-TTS-12Hz-1.7B-Base` [default] or `Qwen/Qwen3-TTS-12Hz-0.6B-Base`).
- `--device`: Target device (`auto` [default, auto-detects CUDA], `cuda`, or `cpu`).

---

## Technical Highlights

1. **Embedding Extraction**: The script reads the reference WAV file and performs speech tokenization using Qwen3-TTS's internal acoustic-text tokenizer.
2. **Context-Aware Synthesis**: The model processes the reference transcript (`ref_text`) and target script (`text`) in parallel to maintain consistent prosody, pace, and vocal characteristics throughout the audio generation.
3. **No Training Needed**: Ideal for rapid prototyping, personalized virtual assistants, automated localization, and creative audio production.

---

*Thank you for exploring this project. Feel free to raise an issue or reach out with feedback!*
