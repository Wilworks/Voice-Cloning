#!/usr/bin/env python3
"""
Qwen3-TTS Voice Cloning CLI Script
Author: Wilfred (Junior AI Engineer)

This script performs zero-shot voice cloning using the Qwen3-TTS model.
It takes a reference audio clip and its transcription (reference text),
along with a target text, and synthesizes high-fidelity cloned speech.
"""

import os
import argparse
import sys
import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel

def parse_args():
    parser = argparse.ArgumentParser(
        description="Zero-shot Voice Cloning with Qwen3-TTS",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--ref_audio",
        type=str,
        default="Real Voice.wav",
        help="Path to the reference WAV audio clip (source voice)"
    )
    parser.add_argument(
        "--ref_text",
        type=str,
        required=True,
        help="The exact text transcription of what is spoken in the reference audio"
    )
    parser.add_argument(
        "--text",
        type=str,
        required=True,
        help="The target text you want to synthesize in the cloned voice"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="cloned_speech.wav",
        help="Filename/path for the generated cloned speech WAV file"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        choices=["Qwen/Qwen3-TTS-12Hz-1.7B-Base", "Qwen/Qwen3-TTS-12Hz-0.6B-Base"],
        help="HuggingFace model repository name for Qwen3-TTS"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to load model on (auto, cuda, cpu)"
    )
    return parser.parse_args()

def main():
    args = parse_args()

    print("=" * 60)
    print("Qwen3-TTS Voice Cloning CLI")
    print("=" * 60)

    # Validate reference audio file path
    if not os.path.exists(args.ref_audio):
        print(f"Error: Reference audio file '{args.ref_audio}' not found.")
        sys.exit(1)

    # Determine device map
    device_map = args.device
    if device_map == "auto":
        device_map = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"[*] Device determined/selected: {device_map}")
    print(f"[*] Loading pretrained Qwen3-TTS model: {args.model_name}...")
    
    try:
        model = Qwen3TTSModel.from_pretrained(
            args.model_name,
            device_map=device_map
        )
        print("✓ Model loaded successfully!")
    except Exception as e:
        print(f"✗ Failed to load model: {e}")
        sys.exit(1)

    print(f"[*] Generating voice clone...")
    print(f"    - Reference Audio: {args.ref_audio}")
    print(f"    - Reference Text: '{args.ref_text}'")
    print(f"    - Target Text: '{args.text}'")

    try:
        # Generate cloned audio waveforms
        wavs, sr = model.generate_voice_clone(
            ref_audio=args.ref_audio,
            ref_text=args.ref_text,
            text=args.text
        )
        
        # Write to WAV file
        print(f"[*] Saving cloned speech to '{args.output}'...")
        sf.write(args.output, wavs[0], sr)
        print(f"✓ Success! Voice cloning completed successfully.")
        print(f"    Output saved to: {os.path.abspath(args.output)}")
        print("=" * 60)
    
    except Exception as e:
        print(f"✗ Voice cloning failed during synthesis: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
