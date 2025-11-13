#!/usr/bin/env python3
"""
OpenAI Diarization Pipeline

A comprehensive audio processing and transcription system using OpenAI's capabilities
for speaker diarization and transcription.

Author: Naman Goyal
"""

import base64
import json
import os
import subprocess
import sys
from dataclasses import dataclass, asdict
from datetime import timedelta
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional, Any
import argparse

import numpy as np
import pandas as pd
from dotenv import load_dotenv
import librosa
import noisereduce as nr
import soundfile as sf
import webrtcvad
from openai import OpenAI
from tqdm import tqdm

# Load environment variables
load_dotenv()

@dataclass
class PipelineConfig:
    """Configuration for the audio processing pipeline"""
    raw_video_path: Path = Path("data/base_video/User Research.mp4")
    voice_reference_dir: Path = Path("data/voices")
    work_dir: Path = Path("artifacts/openai_pipeline")
    audio_dir: Path = Path("artifacts/openai_pipeline/audio")
    transcript_dir: Path = Path("artifacts/openai_pipeline/transcripts")
    sample_rate: int = 16_000
    target_bit_depth: int = 16
    overlap_seconds: float = 0.5
    vad_min_silence_ms: int = 500
    vad_padding_ms: int = 150

class AudioPaths(NamedTuple):
    """Named tuple for audio file paths"""
    raw_wav: Path
    denoised_wav: Path
    cleaned_wav: Path

class AudioProcessor:
    """Handles audio preprocessing and cleanup operations"""
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        
    def run_ffmpeg_extract(self, video_path: Path, wav_path: Path, sample_rate: int = 16_000) -> Path:
        """Extract audio from video using FFmpeg"""
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        command = [
            "ffmpeg", "-y", "-i", str(video_path),
            "-ac", "1", "-ar", str(sample_rate), str(wav_path)
        ]
        subprocess.run(command, check=True)
        return wav_path

    def apply_noise_reduction(self, input_wav: Path, output_wav: Path) -> Path:
        """Apply noise reduction to audio"""
        audio, sr = librosa.load(input_wav, sr=self.config.sample_rate)
        reduced = nr.reduce_noise(y=audio, sr=sr)
        sf.write(output_wav, reduced, sr)
        return output_wav

    def trim_with_vad(self, input_wav: Path, output_wav: Path, aggressiveness: int = 1) -> Path:
        """Trim audio using Voice Activity Detection"""
        vad = webrtcvad.Vad(aggressiveness)
        audio, sr = librosa.load(input_wav, sr=self.config.sample_rate)
        frame_length = int(0.03 * sr)
        hop_length = int(0.01 * sr)

        speech_flags = []
        for i in range(0, len(audio) - frame_length, hop_length):
            frame = audio[i:i + frame_length]
            frame_bytes = (frame * 32767).astype(np.int16).tobytes()
            
            if len(frame_bytes) >= 640:  # WebRTC VAD requirement
                is_speech = vad.is_speech(frame_bytes[:640], self.config.sample_rate)
                speech_flags.append(is_speech)
            else:
                speech_flags.append(False)

        # Create speech segments
        speech_audio = []
        for i, is_speech in enumerate(speech_flags):
            start_idx = i * hop_length
            end_idx = min(start_idx + hop_length, len(audio))
            if is_speech:
                speech_audio.extend(audio[start_idx:end_idx])

        if speech_audio:
            sf.write(output_wav, np.array(speech_audio), sr)
        else:
            # If no speech detected, use original audio
            sf.write(output_wav, audio, sr)
            
        return output_wav

    def create_audio_chunks(self, audio_path: Path, chunk_duration: int = 300) -> List[Path]:
        """Split audio into chunks for processing"""
        audio, sr = librosa.load(audio_path, sr=self.config.sample_rate)
        chunk_samples = chunk_duration * sr
        
        chunk_dir = self.config.audio_dir / "chunks"
        chunk_dir.mkdir(exist_ok=True)
        
        chunk_paths = []
        
        for i in range(0, len(audio), chunk_samples):
            chunk_audio = audio[i:i + chunk_samples]
            chunk_path = chunk_dir / f"chunk_{i // chunk_samples:03d}.wav"
            sf.write(chunk_path, chunk_audio, sr)
            chunk_paths.append(chunk_path)
            
        return chunk_paths

    def process_audio(self, video_path: Path) -> AudioPaths:
        """Complete audio processing pipeline"""
        print("🎵 Starting audio processing...")
        
        # Define paths
        raw_audio = self.config.audio_dir / "raw_audio.wav"
        denoised_audio = self.config.audio_dir / "denoised_audio.wav"
        cleaned_audio = self.config.audio_dir / "cleaned_audio.wav"
        
        # Extract audio from video
        print("📹 Extracting audio from video...")
        self.run_ffmpeg_extract(video_path, raw_audio, self.config.sample_rate)
        
        # Apply noise reduction
        print("🔇 Applying noise reduction...")
        self.apply_noise_reduction(raw_audio, denoised_audio)
        
        # Apply VAD trimming
        print("✂️ Trimming with Voice Activity Detection...")
        self.trim_with_vad(denoised_audio, cleaned_audio)
        
        print("✅ Audio processing complete!")
        return AudioPaths(raw_audio, denoised_audio, cleaned_audio)

class SpeakerManager:
    """Manages speaker references and data encoding"""
    
    def __init__(self, voice_reference_dir: Path):
        self.voice_reference_dir = voice_reference_dir
        self.known_speakers = []
        self.speaker_references = {}
        
    def to_data_url(self, path: Path) -> str:
        """Convert audio file to base64 data URL"""
        with path.open("rb") as fh:
            encoded = base64.b64encode(fh.read()).decode("utf-8")
        return f"data:audio/wav;base64,{encoded}"

    def load_speaker_references(self, speakers: List[str]) -> Dict[str, str]:
        """Load speaker reference audio files"""
        refs = {}
        for speaker in speakers:
            candidate = self.voice_reference_dir / f"{speaker}.wav"
            if not candidate.exists():
                print(f"⚠️ Warning: Missing reference audio for speaker '{speaker}' at {candidate}")
                continue
            refs[speaker] = self.to_data_url(candidate)
        
        self.known_speakers = list(refs.keys())
        self.speaker_references = refs
        
        print(f"Loaded speaker references for: {', '.join(self.known_speakers)}")
        return refs

class TranscriptionEngine:
    """Handles OpenAI transcription with diarization"""
    
    def __init__(self, config: PipelineConfig, speaker_manager: SpeakerManager):
        self.config = config
        self.speaker_manager = speaker_manager
        self.client = OpenAI()
        
    def transcribe_chunk_with_openai(self, audio_path: Path, chunk_index: int, total_chunks: int) -> Dict[str, Any]:
        """Transcribe a single audio chunk with diarization"""
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio chunk not found at {audio_path}")

        print(f"Processing chunk {chunk_index + 1}/{total_chunks}: {audio_path.name}")

        with audio_path.open("rb") as audio_file:
            response = self.client.audio.transcriptions.create(
                model="gpt-4o-transcribe-diarize",
                file=audio_file,
                response_format="diarized_json",
                chunking_strategy="auto",
                language="en",  # Change as needed
                extra_body={
                    "known_speaker_names": self.speaker_manager.known_speakers,
                    "known_speaker_references": [
                        self.speaker_manager.speaker_references[name] 
                        for name in self.speaker_manager.known_speakers
                    ],
                },
            )

        segments = []
        for segment in response.segments:
            segments.append({
                "speaker": segment.speaker,
                "text": segment.text.strip(),
                "start": segment.start,
                "end": segment.end,
                "duration": segment.end - segment.start,
                "chunk_index": chunk_index,
            })

        chunk_payload = {
            "model": "gpt-4o-transcribe-diarize",
            "audio_file": str(audio_path),
            "chunk_index": chunk_index,
            "total_chunks": total_chunks,
            "segments": segments,
            "metadata": {
                "chunking_strategy": "auto",
                "known_speakers": self.speaker_manager.known_speakers,
            },
        }

        print(f"Completed chunk {chunk_index + 1}/{total_chunks} - {len(segments)} segments")
        return chunk_payload

    def transcribe_all_chunks(self, chunk_paths: List[Path]) -> Dict[str, Any]:
        """Transcribe all audio chunks and combine results"""
        print(f"Starting transcription of {len(chunk_paths)} chunks...")

        all_chunks_data = []
        all_segments = []
        cumulative_offset = 0.0

        for i, chunk_path in enumerate(chunk_paths):
            try:
                # Transcribe this chunk
                chunk_result = self.transcribe_chunk_with_openai(chunk_path, i, len(chunk_paths))

                # Calculate chunk duration for time offset
                audio, sr = librosa.load(chunk_path, sr=self.config.sample_rate)
                chunk_duration = len(audio) / sr

                # Adjust segment timestamps
                adjusted_segments = []
                for segment in chunk_result["segments"]:
                    adjusted_segment = segment.copy()
                    adjusted_segment["start"] += cumulative_offset
                    adjusted_segment["end"] += cumulative_offset
                    adjusted_segment["absolute_start"] = adjusted_segment["start"]
                    adjusted_segment["absolute_end"] = adjusted_segment["end"]
                    adjusted_segments.append(adjusted_segment)

                cumulative_offset += chunk_duration

                chunk_result["adjusted_segments"] = adjusted_segments
                all_chunks_data.append(chunk_result)
                all_segments.extend(adjusted_segments)

                print(f"✓ Chunk {i+1} processed - Duration: {chunk_duration:.2f}s, Segments: {len(adjusted_segments)}")

            except Exception as e:
                print(f"✗ Error processing chunk {i+1}: {str(e)}")
                continue

        # Combine all results
        combined_payload = {
            "model": "gpt-4o-transcribe-diarize",
            "processing_method": "chunked_transcription",
            "total_chunks": len(chunk_paths),
            "processed_chunks": len(all_chunks_data),
            "total_segments": len(all_segments),
            "segments": all_segments,
            "chunks_data": all_chunks_data,
            "metadata": {
                "chunking_strategy": "equal_length_preprocessing",
                "known_speakers": self.speaker_manager.known_speakers,
                "total_duration_seconds": cumulative_offset,
            },
        }

        # Save results
        transcript_json = self.config.transcript_dir / "transcript_diarized.json"
        transcript_csv = self.config.transcript_dir / "transcript_diarized.csv"
        
        transcript_json.write_text(json.dumps(combined_payload, indent=2), encoding="utf-8")
        pd.DataFrame(all_segments).to_csv(transcript_csv, index=False)

        print(f"\n🎉 Transcription complete!")
        print(f"- Total segments: {len(all_segments)}")
        print(f"- Total duration: {cumulative_offset/60:.2f} minutes")
        print(f"- Results saved to: {transcript_json}")
        print(f"- CSV saved to: {transcript_csv}")

        return combined_payload

class MeetingSummarizer:
    """Generates meeting summaries and insights"""
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.client = OpenAI()
        
    def clean_speaker_names(self, transcript_data: Dict, speaker_mapping: Dict[str, str] = None) -> Dict:
        """Clean up speaker names in the transcript data"""
        if speaker_mapping is None:
            speaker_mapping = {"A": "Speaker_A", "B": "Speaker_B"}

        cleaned_data = transcript_data.copy()
        cleaned_segments = []

        for segment in transcript_data["segments"]:
            cleaned_segment = segment.copy()
            original_speaker = segment["speaker"]
            
            if original_speaker in speaker_mapping:
                cleaned_segment["speaker"] = speaker_mapping[original_speaker]
                
            cleaned_segments.append(cleaned_segment)

        cleaned_data["segments"] = cleaned_segments
        
        if "metadata" in cleaned_data and "known_speakers" in cleaned_data["metadata"]:
            original_speakers = cleaned_data["metadata"]["known_speakers"]
            cleaned_speakers = [speaker_mapping.get(speaker, speaker) for speaker in original_speakers]
            cleaned_data["metadata"]["known_speakers"] = cleaned_speakers

        return cleaned_data

    def generate_meeting_summary(self, transcript_data: Dict) -> Dict[str, Any]:
        """Generate a comprehensive meeting summary"""
        segments = transcript_data["segments"]
        
        # Create conversation text
        conversation_text = "\n".join([
            f"{segment['speaker']}: {segment['text']}" 
            for segment in segments[:50]  # Limit to first 50 segments for summary
        ])

        prompt = f"""
        Analyze this meeting conversation and provide a comprehensive summary.

        Conversation:
        {conversation_text}

        Please provide a JSON response with:
        - "meeting_overview": Brief description of the meeting
        - "key_topics": List of main topics discussed
        - "participants": List of speakers
        - "action_items": List of actionable items mentioned
        - "key_decisions": Important decisions made
        - "next_steps": Follow-up actions needed
        """

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are a meeting summarizer. Respond with valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=2000
            )

            content = response.choices[0].message.content.strip()
            
            # Clean JSON response
            if content.startswith("```json"):
                content = content.replace("```json", "").replace("```", "").strip()
                
            summary = json.loads(content)
            
            # Add metadata
            summary["metadata"] = {
                "total_segments": len(segments),
                "total_duration_minutes": transcript_data.get("metadata", {}).get("total_duration_seconds", 0) / 60,
                "generation_date": pd.Timestamp.now().isoformat(),
            }
            
            return summary
            
        except Exception as e:
            print(f"Error generating summary: {e}")
            return {"error": str(e)}

class OpenAIPipeline:
    """Main pipeline orchestrator"""
    
    def __init__(self, config: PipelineConfig = None):
        self.config = config or PipelineConfig()
        self.setup_directories()
        
        self.audio_processor = AudioProcessor(self.config)
        self.speaker_manager = SpeakerManager(self.config.voice_reference_dir)
        self.transcription_engine = TranscriptionEngine(self.config, self.speaker_manager)
        self.meeting_summarizer = MeetingSummarizer(self.config)
        
    def setup_directories(self):
        """Create necessary directories"""
        self.config.work_dir.mkdir(parents=True, exist_ok=True)
        self.config.audio_dir.mkdir(parents=True, exist_ok=True)
        self.config.transcript_dir.mkdir(parents=True, exist_ok=True)
        
    def run_pipeline(self, input_video: Path, speakers: List[str] = None, speaker_mapping: Dict[str, str] = None):
        """Run the complete pipeline"""
        print("🚀 Starting OpenAI Diarization Pipeline")
        print(f"Input: {input_video}")
        print(f"Output directory: {self.config.work_dir}")
        
        # Step 1: Process audio
        audio_paths = self.audio_processor.process_audio(input_video)
        
        # Step 2: Create chunks
        print("\n📂 Creating audio chunks...")
        chunk_paths = self.audio_processor.create_audio_chunks(audio_paths.cleaned_wav)
        print(f"Created {len(chunk_paths)} audio chunks")
        
        # Step 3: Load speaker references (optional)
        if speakers:
            print("\n🎭 Loading speaker references...")
            self.speaker_manager.load_speaker_references(speakers)
        
        # Step 4: Transcribe with diarization
        print("\n📝 Starting transcription with diarization...")
        transcript_data = self.transcription_engine.transcribe_all_chunks(chunk_paths)
        
        # Step 5: Clean speaker names
        if speaker_mapping:
            print("\n🧹 Cleaning speaker names...")
            transcript_data = self.meeting_summarizer.clean_speaker_names(transcript_data, speaker_mapping)
            
            # Save cleaned version
            cleaned_path = self.config.transcript_dir / "transcript_diarized_cleaned.json"
            cleaned_path.write_text(json.dumps(transcript_data, indent=2), encoding="utf-8")
        
        # Step 6: Generate meeting summary
        print("\n📊 Generating meeting summary...")
        summary = self.meeting_summarizer.generate_meeting_summary(transcript_data)
        
        # Save summary
        summary_path = self.config.transcript_dir / "meeting_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        
        print(f"\n✅ Pipeline complete!")
        print(f"Results saved to: {self.config.transcript_dir}")
        
        return transcript_data, summary

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="OpenAI Diarization Pipeline")
    parser.add_argument("--input", "-i", type=Path, required=True, help="Input video file")
    parser.add_argument("--output", "-o", type=Path, help="Output directory")
    parser.add_argument("--speakers", nargs="*", help="Known speaker names")
    parser.add_argument("--speaker-mapping", help="JSON string for speaker name mapping")
    
    args = parser.parse_args()
    
    # Setup config
    config = PipelineConfig()
    if args.output:
        config.work_dir = args.output
        config.audio_dir = args.output / "audio"
        config.transcript_dir = args.output / "transcripts"
    
    # Parse speaker mapping
    speaker_mapping = None
    if args.speaker_mapping:
        try:
            speaker_mapping = json.loads(args.speaker_mapping)
        except json.JSONDecodeError:
            print("Warning: Invalid JSON for speaker mapping")
    
    # Check API key
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY environment variable not set")
        sys.exit(1)
    
    # Run pipeline
    pipeline = OpenAIPipeline(config)
    pipeline.run_pipeline(args.input, args.speakers, speaker_mapping)

if __name__ == "__main__":
    main()