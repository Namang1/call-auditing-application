#!/usr/bin/env python3
"""
PyAnnote Diarization Script

Advanced speaker diarization using PyAnnote.audio with comprehensive preprocessing
and Voice Activity Detection (VAD).

Author: Naman Goyal
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
import soundfile as sf
import torch
from dotenv import load_dotenv
from pydub import AudioSegment, silence
from pyannote.audio import Pipeline

# Load environment variables
load_dotenv()

class AudioPreprocessor:
    """Handles audio preprocessing operations"""
    
    def __init__(self, 
                 apply_denoise: bool = True,
                 apply_highpass: bool = True,
                 apply_loudness_norm: bool = True,
                 target_loudness_lufs: float = -23.0,
                 hpf_cutoff_hz: int = 80):
        self.apply_denoise = apply_denoise
        self.apply_highpass = apply_highpass
        self.apply_loudness_norm = apply_loudness_norm
        self.target_loudness_lufs = target_loudness_lufs
        self.hpf_cutoff_hz = hpf_cutoff_hz
    
    def extract_audio(self, input_path: Path, output_path: Path) -> Path:
        """Extract mono 16kHz audio from video/audio file using FFmpeg"""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        ffmpeg_cmd = [
            'ffmpeg', '-y', '-i', str(input_path),
            '-vn', '-ac', '1', '-ar', '16000',
            '-c:a', 'pcm_s16le', str(output_path)
        ]
        
        print(f"Extracting audio: {' '.join(ffmpeg_cmd)}")
        
        try:
            result = subprocess.run(ffmpeg_cmd, capture_output=True, text=True, check=True)
            print(f"✅ Audio extracted to: {output_path}")
            return output_path
        except subprocess.CalledProcessError as e:
            print(f"❌ FFmpeg error: {e}")
            print(f"stdout: {e.stdout}")
            print(f"stderr: {e.stderr}")
            raise
    
    def apply_highpass_filter(self, audio_path: Path) -> Path:
        """Apply high-pass filter to remove low-frequency noise"""
        if not self.apply_highpass:
            return audio_path
            
        print(f"Applying high-pass filter @ {self.hpf_cutoff_hz} Hz...")
        
        audio = AudioSegment.from_wav(audio_path)
        audio = audio.high_pass_filter(self.hpf_cutoff_hz)
        
        output_path = audio_path.with_suffix('.hpf.wav')
        audio.export(output_path, format="wav")
        
        print(f"✅ High-pass filtered: {output_path}")
        return output_path
    
    def apply_spectral_denoise(self, audio_path: Path) -> Path:
        """Apply conservative spectral denoising"""
        if not self.apply_denoise:
            return audio_path
            
        print("Applying spectral denoising...")
        
        try:
            import librosa
            
            y, sr = librosa.load(audio_path, sr=None, mono=True)
            
            # Estimate noise profile from quiet frames
            S = librosa.stft(y, n_fft=1024, hop_length=256, win_length=1024)
            mag, phase = np.abs(S), np.angle(S)
            
            # Conservative noise floor estimation
            noise_mag = np.percentile(mag, 10, axis=1, keepdims=True)
            gate = np.maximum(0.0, (mag - noise_mag)) / (mag + 1e-8)
            
            # Apply gate
            S_denoised = gate * S
            y_denoised = librosa.istft(S_denoised, hop_length=256, win_length=1024)
            
            output_path = audio_path.with_suffix('.den.wav')
            sf.write(output_path, y_denoised, sr)
            
            print(f"✅ Denoised: {output_path}")
            return output_path
            
        except ImportError:
            print("❌ Librosa not available, skipping denoising")
            return audio_path
        except Exception as e:
            print(f"❌ Denoising failed: {e}")
            return audio_path
    
    def apply_loudness_normalization(self, audio_path: Path) -> Path:
        """Apply EBU R128 loudness normalization"""
        if not self.apply_loudness_norm:
            return audio_path
            
        print(f"Applying loudness normalization to {self.target_loudness_lufs} LUFS...")
        
        try:
            import pyloudnorm as pyln
            
            data, rate = sf.read(audio_path)
            meter = pyln.Meter(rate)
            loudness = meter.integrated_loudness(data)
            gain_db = self.target_loudness_lufs - loudness
            
            # Apply gain via pydub
            audio = AudioSegment.from_wav(audio_path)
            audio = audio.apply_gain(gain_db)
            
            output_path = audio_path.with_suffix('.norm.wav')
            audio.export(output_path, format="wav")
            
            print(f"✅ Loudness normalized: {loudness:.1f} -> {self.target_loudness_lufs} LUFS")
            return output_path
            
        except ImportError:
            print("❌ pyloudnorm not available, skipping loudness normalization")
            return audio_path
        except Exception as e:
            print(f"❌ Loudness normalization failed: {e}")
            return audio_path
    
    def preprocess_audio(self, input_path: Path, output_dir: Path) -> Path:
        """Complete audio preprocessing pipeline"""
        print("🎵 Starting audio preprocessing...")
        
        # Extract audio
        wav_path = output_dir / "extracted_audio.wav"
        current_path = self.extract_audio(input_path, wav_path)
        
        # Apply preprocessing steps
        current_path = self.apply_highpass_filter(current_path)
        current_path = self.apply_spectral_denoise(current_path)
        current_path = self.apply_loudness_normalization(current_path)
        
        print(f"✅ Preprocessing complete: {current_path}")
        return current_path

class PyAnnoteDiarizer:
    """PyAnnote speaker diarization engine"""
    
    def __init__(self, model_name: str = "pyannote/speaker-diarization-3.1"):
        self.model_name = model_name
        self.pipeline = None
        self._load_pipeline()
    
    def _load_pipeline(self):
        """Load PyAnnote pipeline"""
        hf_token = os.getenv("HUGGINGFACE_API_KEY")
        if not hf_token:
            raise ValueError("HUGGINGFACE_API_KEY environment variable not set")
        
        print(f"Loading PyAnnote model: {self.model_name}")
        
        try:
            self.pipeline = Pipeline.from_pretrained(self.model_name, token=hf_token)
            
            # Use GPU if available, otherwise CPU
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.pipeline.to(device)
            
            print(f"✅ Pipeline loaded on {device}")
            
        except Exception as e:
            print(f"❌ Failed to load pipeline: {e}")
            raise
    
    def diarize_audio(self, audio_path: Path, num_speakers: int = None) -> Dict[str, Any]:
        """Perform speaker diarization"""
        print(f"🎭 Running diarization on: {audio_path}")
        
        # Load audio
        waveform, sample_rate = sf.read(audio_path, dtype="float32")
        waveform_np = np.ascontiguousarray(waveform, dtype=np.float32)
        
        if waveform_np.ndim == 1:
            waveform_t = torch.from_numpy(waveform_np).unsqueeze(0)
        else:
            waveform_t = torch.from_numpy(waveform_np.T)
        
        print(f"Waveform shape: {waveform_t.shape}, Sample rate: {sample_rate}")
        
        # Prepare input
        input_data = {"waveform": waveform_t, "sample_rate": sample_rate}
        
        # Set number of speakers if specified
        kwargs = {}
        if num_speakers and isinstance(num_speakers, int) and num_speakers > 0:
            kwargs["num_speakers"] = num_speakers
            print(f"Using {num_speakers} speakers")
        
        # Run diarization
        output = self.pipeline(input_data, **kwargs)
        
        print("✅ Diarization complete")
        return self._format_output(output)
    
    def _format_output(self, output) -> Dict[str, Any]:
        """Convert PyAnnote output to structured format"""
        data = {
            "speaker_diarization": [],
            "exclusive_speaker_diarization": [],
        }
        
        # Main speaker diarization
        if hasattr(output, "speaker_diarization") and output.speaker_diarization is not None:
            for segment, _, speaker in output.speaker_diarization.itertracks(yield_label=True):
                data["speaker_diarization"].append({
                    "start": float(segment.start),
                    "end": float(segment.end),
                    "speaker": str(speaker),
                })
        
        # Exclusive speaker diarization (if available)
        if hasattr(output, "exclusive_speaker_diarization") and output.exclusive_speaker_diarization is not None:
            for segment, _, speaker in output.exclusive_speaker_diarization.itertracks(yield_label=True):
                data["exclusive_speaker_diarization"].append({
                    "start": float(segment.start),
                    "end": float(segment.end),
                    "speaker": str(speaker),
                })
        
        return data

class SegmentOptimizer:
    """Optimizes diarization segments through merging and VAD trimming"""
    
    def __init__(self, 
                 max_gap: float = 1.0,
                 target_max_len: float = 20.0,
                 min_duration: float = 1.5,
                 silence_thresh: int = -45,
                 min_silence_len: int = 200):
        self.max_gap = max_gap
        self.target_max_len = target_max_len
        self.min_duration = min_duration
        self.silence_thresh = silence_thresh
        self.min_silence_len = min_silence_len
    
    def merge_segments(self, segments: List[Dict]) -> List[Dict]:
        """Merge nearby segments from the same speaker"""
        if not segments:
            return segments
        
        print("🔗 Merging segments...")
        
        # Sort by start time
        segments = sorted(segments, key=lambda x: x["start"])
        merged = []
        
        for seg in segments:
            if not merged:
                merged.append(seg.copy())
            else:
                last = merged[-1]
                gap = seg["start"] - last["end"]
                
                # Merge conditions:
                # 1. Same speaker
                # 2. Gap ≤ max_gap
                # 3. Combined duration ≤ target_max_len
                if (seg["speaker"] == last["speaker"] and 
                    gap <= self.max_gap and 
                    (seg["end"] - last["start"]) <= self.target_max_len):
                    last["end"] = seg["end"]
                else:
                    merged.append(seg.copy())
        
        # Filter out very short segments
        merged = [s for s in merged if (s["end"] - s["start"]) >= self.min_duration]
        
        print(f"✅ Merged {len(segments)} → {len(merged)} segments")
        return merged
    
    def trim_silence_with_vad(self, audio_path: Path, segments: List[Dict]) -> List[Dict]:
        """Trim silence from segment boundaries using VAD"""
        if not segments:
            return segments
        
        print("✂️ Trimming silence with VAD...")
        
        trimmed_segments = []
        audio = AudioSegment.from_wav(audio_path)
        
        for seg in segments:
            start_ms = int(seg["start"] * 1000)
            end_ms = int(seg["end"] * 1000)
            clip = audio[start_ms:end_ms]
            
            # Detect non-silent regions
            non_silence = silence.detect_nonsilent(
                clip, 
                min_silence_len=self.min_silence_len,
                silence_thresh=self.silence_thresh
            )
            
            if not non_silence:
                continue  # Skip pure silence segments
            
            # Use first non-silent region boundaries
            ns_start, ns_end = non_silence[0][0], non_silence[-1][1]
            
            new_seg = {
                "speaker": seg["speaker"],
                "start": (start_ms + ns_start) / 1000.0,
                "end": (start_ms + ns_end) / 1000.0
            }
            
            # Only keep if still meets minimum duration
            if (new_seg["end"] - new_seg["start"]) >= self.min_duration:
                trimmed_segments.append(new_seg)
        
        print(f"✅ VAD trimmed {len(segments)} → {len(trimmed_segments)} segments")
        return trimmed_segments
    
    def optimize_segments(self, segments: List[Dict], audio_path: Path) -> List[Dict]:
        """Complete segment optimization pipeline"""
        # Step 1: Merge segments
        merged = self.merge_segments(segments)
        
        # Step 2: Trim silence
        optimized = self.trim_silence_with_vad(audio_path, merged)
        
        return optimized

class SegmentExporter:
    """Exports individual audio segments"""
    
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def export_segments(self, audio_path: Path, segments: List[Dict]) -> List[Path]:
        """Export individual audio segments to files"""
        if not segments:
            return []
        
        print(f"💾 Exporting {len(segments)} segments...")
        
        audio = AudioSegment.from_wav(audio_path)
        exported_paths = []
        
        for i, seg in enumerate(segments):
            start_ms = int(seg["start"] * 1000)
            end_ms = int(seg["end"] * 1000)
            clip = audio[start_ms:end_ms]
            
            # Generate filename
            output_path = self.output_dir / f"speaker_{seg['speaker']}_{i:03d}.wav"
            clip.export(output_path, format="wav")
            exported_paths.append(output_path)
        
        print(f"✅ Exported segments to: {self.output_dir}")
        return exported_paths

class PyAnnotePipeline:
    """Complete PyAnnote diarization pipeline"""
    
    def __init__(self, 
                 output_dir: Path,
                 model_name: str = "pyannote/speaker-diarization-3.1",
                 **kwargs):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.preprocessor = AudioPreprocessor(**kwargs)
        self.diarizer = PyAnnoteDiarizer(model_name)
        self.optimizer = SegmentOptimizer(**kwargs)
        self.exporter = SegmentExporter(self.output_dir / "final_segments")
    
    def run_diarization(self, 
                       input_path: Path,
                       num_speakers: int = None,
                       export_segments: bool = True) -> Dict[str, Any]:
        """Run complete diarization pipeline"""
        print(f"🚀 Starting PyAnnote diarization pipeline")
        print(f"Input: {input_path}")
        print(f"Output: {self.output_dir}")
        
        # Step 1: Preprocess audio
        audio_dir = self.output_dir / "audio"
        audio_dir.mkdir(exist_ok=True)
        processed_audio = self.preprocessor.preprocess_audio(input_path, audio_dir)
        
        # Step 2: Run diarization
        diarization_result = self.diarizer.diarize_audio(processed_audio, num_speakers)
        
        # Save full diarization output
        full_output_path = self.output_dir / "full_diarization_output.json"
        with open(full_output_path, 'w', encoding='utf-8') as f:
            json.dump(diarization_result, f, indent=4, ensure_ascii=False)
        print(f"💾 Full diarization saved: {full_output_path}")
        
        # Step 3: Optimize segments
        raw_segments = diarization_result.get("speaker_diarization", [])
        optimized_segments = self.optimizer.optimize_segments(raw_segments, processed_audio)
        
        # Save optimized segments
        final_result = {"segments": optimized_segments}
        final_output_path = self.output_dir / "final_diarization_vad.json"
        with open(final_output_path, 'w', encoding='utf-8') as f:
            json.dump(final_result, f, indent=4, ensure_ascii=False)
        print(f"💾 Optimized segments saved: {final_output_path}")
        
        # Step 4: Export individual segments
        exported_paths = []
        if export_segments and optimized_segments:
            exported_paths = self.exporter.export_segments(processed_audio, optimized_segments)
        
        # Summary
        print(f"\n✅ Diarization complete!")
        print(f"- Raw segments: {len(raw_segments)}")
        print(f"- Optimized segments: {len(optimized_segments)}")
        print(f"- Exported audio files: {len(exported_paths)}")
        
        return {
            "processed_audio": processed_audio,
            "raw_segments": raw_segments,
            "optimized_segments": optimized_segments,
            "exported_segments": exported_paths,
            "output_files": {
                "full_diarization": full_output_path,
                "final_segments": final_output_path
            }
        }

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="PyAnnote Speaker Diarization Pipeline")
    parser.add_argument("--input", "-i", type=Path, required=True, 
                       help="Input audio/video file")
    parser.add_argument("--output", "-o", type=Path, default="output",
                       help="Output directory")
    parser.add_argument("--num-speakers", "-n", type=int,
                       help="Number of speakers (optional)")
    parser.add_argument("--model", "-m", default="pyannote/speaker-diarization-3.1",
                       help="PyAnnote model name")
    parser.add_argument("--no-export", action="store_true",
                       help="Don't export individual segment files")
    
    # Preprocessing options
    parser.add_argument("--no-denoise", action="store_true",
                       help="Skip denoising")
    parser.add_argument("--no-highpass", action="store_true",
                       help="Skip high-pass filter")
    parser.add_argument("--no-loudness", action="store_true",
                       help="Skip loudness normalization")
    
    args = parser.parse_args()
    
    # Check API key
    if not os.getenv("HUGGINGFACE_API_KEY"):
        print("❌ Error: HUGGINGFACE_API_KEY environment variable not set")
        sys.exit(1)
    
    # Check input file exists
    if not args.input.exists():
        print(f"❌ Error: Input file not found: {args.input}")
        sys.exit(1)
    
    # Setup pipeline configuration
    config = {
        "apply_denoise": not args.no_denoise,
        "apply_highpass": not args.no_highpass,
        "apply_loudness_norm": not args.no_loudness,
    }
    
    # Run pipeline
    try:
        pipeline = PyAnnotePipeline(
            output_dir=args.output,
            model_name=args.model,
            **config
        )
        
        result = pipeline.run_diarization(
            input_path=args.input,
            num_speakers=args.num_speakers,
            export_segments=not args.no_export
        )
        
        print("\n🎉 Pipeline completed successfully!")
        
    except Exception as e:
        print(f"❌ Pipeline failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()