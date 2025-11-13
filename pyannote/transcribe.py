#!/usr/bin/env python3
"""
OpenAI Transcription Script

Transcribes PyAnnote diarized segments using OpenAI's Whisper model.

Author: Naman Goyal
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

# Load environment variables
load_dotenv()

class OpenAITranscriber:
    """Handles OpenAI Whisper transcription"""
    
    def __init__(self, 
                 model: str = "whisper-1",
                 language: str = "en",
                 max_workers: int = 4):
        self.model = model
        self.language = language
        self.max_workers = max_workers
        self.client = OpenAI()
        
        # Verify API key
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY environment variable not set")
    
    def transcribe_segment(self, segment_info: Dict[str, Any]) -> Dict[str, Any]:
        """Transcribe a single audio segment"""
        i, seg = segment_info["index"], segment_info["segment"]
        wav_file = segment_info["wav_file"]
        
        if not wav_file.exists():
            raise FileNotFoundError(f"Audio file not found: {wav_file}")
        
        seg_start_time = time.time()
        
        try:
            with open(wav_file, "rb") as audio_file:
                transcript = self.client.audio.transcriptions.create(
                    model=self.model,
                    file=audio_file,
                    response_format="verbose_json",
                    timestamp_granularities=["word"],
                    language=self.language
                )
            
            # Convert words to dictionary format
            words_dict = []
            if hasattr(transcript, 'words') and transcript.words:
                words_dict = [
                    word.__dict__ if hasattr(word, "__dict__") else dict(word) 
                    for word in transcript.words
                ]
            
            elapsed = time.time() - seg_start_time
            
            result = {
                "index": i,
                "speaker": seg["speaker"],
                "start": seg["start"],
                "end": seg["end"],
                "duration": seg["end"] - seg["start"],
                "audio_file": str(wav_file),
                "text": transcript.text,
                "words": words_dict,
                "time_taken": elapsed,
                "confidence": getattr(transcript, 'confidence', None)
            }
            
            return result
            
        except Exception as e:
            print(f"❌ Error transcribing segment {i}: {e}")
            return {
                "index": i,
                "speaker": seg["speaker"],
                "start": seg["start"],
                "end": seg["end"],
                "duration": seg["end"] - seg["start"],
                "audio_file": str(wav_file),
                "text": "",
                "words": [],
                "time_taken": time.time() - seg_start_time,
                "error": str(e)
            }
    
    def transcribe_segments(self, 
                           segments: List[Dict],
                           segments_dir: Path,
                           output_path: Path,
                           save_interval: int = 10) -> List[Dict[str, Any]]:
        """Transcribe all segments using threading"""
        print(f"🎙️ Starting transcription of {len(segments)} segments...")
        print(f"Using {self.max_workers} workers")
        
        # Prepare segment info for processing
        segment_tasks = []
        for i, seg in enumerate(segments):
            wav_file = segments_dir / f"speaker_{seg['speaker']}_{i:03d}.wav"
            if not wav_file.exists():
                # Try alternative naming convention
                wav_file = segments_dir / f"speaker_{seg['speaker']}_{i}.wav"
            
            segment_tasks.append({
                "index": i,
                "segment": seg,
                "wav_file": wav_file
            })
        
        results = []
        completed_count = 0
        
        # Process segments with threading
        start_time = time.time()
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all tasks
            future_to_segment = {
                executor.submit(self.transcribe_segment, task): task["index"]
                for task in segment_tasks
            }
            
            # Process completed tasks
            for future in tqdm(as_completed(future_to_segment), 
                             total=len(future_to_segment), 
                             desc="Transcribing"):
                segment_idx = future_to_segment[future]
                
                try:
                    result = future.result()
                    results.append(result)
                    completed_count += 1
                    
                    # Periodic progress update
                    if completed_count % save_interval == 0:
                        print(f"✅ Completed {completed_count}/{len(segments)} segments")
                        self._save_intermediate_results(results, output_path)
                    
                except Exception as e:
                    print(f"❌ Segment {segment_idx} failed: {e}")
                    # Add error result
                    seg = segment_tasks[segment_idx]["segment"]
                    results.append({
                        "index": segment_idx,
                        "speaker": seg["speaker"],
                        "start": seg["start"],
                        "end": seg["end"],
                        "text": "",
                        "error": str(e)
                    })
        
        # Sort results by index to maintain order
        results.sort(key=lambda x: x["index"])
        
        # Final save
        self._save_results(results, output_path)
        
        total_time = time.time() - start_time
        success_count = len([r for r in results if "error" not in r])
        
        print(f"\n🎉 Transcription complete!")
        print(f"- Total segments: {len(segments)}")
        print(f"- Successful: {success_count}")
        print(f"- Failed: {len(results) - success_count}")
        print(f"- Total time: {total_time/60:.1f} minutes")
        print(f"- Results saved to: {output_path}")
        
        return results
    
    def _save_intermediate_results(self, results: List[Dict], output_path: Path):
        """Save intermediate results during processing"""
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=4, ensure_ascii=False)
        except Exception as e:
            print(f"⚠️ Failed to save intermediate results: {e}")
    
    def _save_results(self, results: List[Dict], output_path: Path):
        """Save final transcription results"""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Calculate statistics
        total_duration = sum(r.get("duration", 0) for r in results)
        total_words = sum(len(r.get("words", [])) for r in results)
        successful_results = [r for r in results if "error" not in r]
        
        # Create comprehensive output
        output_data = {
            "metadata": {
                "total_segments": len(results),
                "successful_segments": len(successful_results),
                "failed_segments": len(results) - len(successful_results),
                "total_duration_seconds": total_duration,
                "total_words": total_words,
                "model_used": self.model,
                "language": self.language,
                "processing_date": time.strftime("%Y-%m-%d %H:%M:%S")
            },
            "segments": results
        }
        
        # Save JSON
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=4, ensure_ascii=False)
        
        print(f"💾 Full results saved to: {output_path}")

class TranscriptProcessor:
    """Process and enhance transcription results"""
    
    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def create_conversation_transcript(self, results: List[Dict]) -> str:
        """Create a readable conversation transcript"""
        print("📝 Creating conversation transcript...")
        
        # Sort by start time
        sorted_results = sorted([r for r in results if "error" not in r], 
                              key=lambda x: x["start"])
        
        transcript_lines = []
        transcript_lines.append("CONVERSATION TRANSCRIPT")
        transcript_lines.append("=" * 50)
        transcript_lines.append("")
        
        for result in sorted_results:
            start_time = self._format_timestamp(result["start"])
            end_time = self._format_timestamp(result["end"])
            speaker = result["speaker"]
            text = result["text"].strip()
            
            if text:  # Only include non-empty transcriptions
                transcript_lines.append(f"[{start_time} - {end_time}] {speaker}: {text}")
                transcript_lines.append("")
        
        transcript_content = "\n".join(transcript_lines)
        
        # Save transcript
        transcript_path = self.output_dir / "conversation_transcript.txt"
        with open(transcript_path, "w", encoding="utf-8") as f:
            f.write(transcript_content)
        
        print(f"💾 Conversation transcript saved: {transcript_path}")
        return transcript_content
    
    def create_speaker_summary(self, results: List[Dict]) -> Dict[str, Any]:
        """Create per-speaker statistics"""
        print("📊 Creating speaker summary...")
        
        speaker_stats = {}
        
        for result in results:
            if "error" in result:
                continue
                
            speaker = result["speaker"]
            if speaker not in speaker_stats:
                speaker_stats[speaker] = {
                    "total_segments": 0,
                    "total_duration": 0,
                    "total_words": 0,
                    "average_segment_duration": 0,
                    "longest_segment": 0,
                    "segments": []
                }
            
            stats = speaker_stats[speaker]
            duration = result.get("duration", 0)
            word_count = len(result.get("words", []))
            
            stats["total_segments"] += 1
            stats["total_duration"] += duration
            stats["total_words"] += word_count
            stats["longest_segment"] = max(stats["longest_segment"], duration)
            stats["segments"].append({
                "start": result["start"],
                "end": result["end"],
                "duration": duration,
                "text": result["text"]
            })
        
        # Calculate averages
        for speaker, stats in speaker_stats.items():
            if stats["total_segments"] > 0:
                stats["average_segment_duration"] = stats["total_duration"] / stats["total_segments"]
        
        # Save summary
        summary_path = self.output_dir / "speaker_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(speaker_stats, f, indent=4, ensure_ascii=False)
        
        print(f"💾 Speaker summary saved: {summary_path}")
        return speaker_stats
    
    def _format_timestamp(self, seconds: float) -> str:
        """Format seconds as MM:SS or HH:MM:SS"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        
        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"
        else:
            return f"{minutes:02d}:{secs:02d}"

class TranscriptionPipeline:
    """Complete transcription pipeline"""
    
    def __init__(self, 
                 output_dir: Path,
                 model: str = "whisper-1",
                 language: str = "en",
                 max_workers: int = 4):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.transcriber = OpenAITranscriber(model, language, max_workers)
        self.processor = TranscriptProcessor(self.output_dir)
    
    def run_transcription(self, 
                         diarization_file: Path,
                         segments_dir: Path) -> Dict[str, Any]:
        """Run complete transcription pipeline"""
        print(f"🚀 Starting transcription pipeline")
        print(f"Diarization file: {diarization_file}")
        print(f"Segments directory: {segments_dir}")
        print(f"Output directory: {self.output_dir}")
        
        # Load diarization results
        if not diarization_file.exists():
            raise FileNotFoundError(f"Diarization file not found: {diarization_file}")
        
        with open(diarization_file, "r", encoding="utf-8") as f:
            diarization_data = json.load(f)
        
        segments = diarization_data.get("segments", [])
        if not segments:
            raise ValueError("No segments found in diarization file")
        
        print(f"Found {len(segments)} segments to transcribe")
        
        # Check segments directory
        if not segments_dir.exists():
            raise FileNotFoundError(f"Segments directory not found: {segments_dir}")
        
        # Run transcription
        output_path = self.output_dir / "raw_transcription.json"
        results = self.transcriber.transcribe_segments(segments, segments_dir, output_path)
        
        # Process results
        conversation_transcript = self.processor.create_conversation_transcript(results)
        speaker_summary = self.processor.create_speaker_summary(results)
        
        # Create final summary
        summary = {
            "pipeline_summary": {
                "total_segments": len(segments),
                "transcribed_segments": len([r for r in results if "error" not in r]),
                "failed_segments": len([r for r in results if "error" in r]),
                "speakers_detected": list(speaker_summary.keys()),
                "total_duration_minutes": sum(s.get("duration", 0) for s in segments) / 60
            },
            "speaker_statistics": speaker_summary,
            "output_files": {
                "raw_transcription": str(output_path),
                "conversation_transcript": str(self.output_dir / "conversation_transcript.txt"),
                "speaker_summary": str(self.output_dir / "speaker_summary.json")
            }
        }
        
        # Save pipeline summary
        summary_path = self.output_dir / "transcription_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=4, ensure_ascii=False)
        
        print(f"\n✅ Transcription pipeline complete!")
        print(f"- Transcribed: {summary['pipeline_summary']['transcribed_segments']}/{summary['pipeline_summary']['total_segments']} segments")
        print(f"- Speakers: {', '.join(summary['pipeline_summary']['speakers_detected'])}")
        print(f"- Duration: {summary['pipeline_summary']['total_duration_minutes']:.1f} minutes")
        
        return summary

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="OpenAI Transcription Pipeline for PyAnnote Segments")
    parser.add_argument("--diarization", "-d", type=Path, 
                       default="final_diarization_vad.json",
                       help="Diarization results file")
    parser.add_argument("--segments", "-s", type=Path,
                       default="final_segments",
                       help="Directory containing audio segments")
    parser.add_argument("--output", "-o", type=Path,
                       default="transcripts",
                       help="Output directory")
    parser.add_argument("--model", "-m", default="whisper-1",
                       help="OpenAI model to use")
    parser.add_argument("--language", "-l", default="en",
                       help="Language code")
    parser.add_argument("--workers", "-w", type=int, default=4,
                       help="Number of worker threads")
    
    args = parser.parse_args()
    
    # Check API key
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ Error: OPENAI_API_KEY environment variable not set")
        sys.exit(1)
    
    # Validate inputs
    if not args.diarization.exists():
        print(f"❌ Error: Diarization file not found: {args.diarization}")
        sys.exit(1)
    
    if not args.segments.exists():
        print(f"❌ Error: Segments directory not found: {args.segments}")
        sys.exit(1)
    
    try:
        # Run transcription pipeline
        pipeline = TranscriptionPipeline(
            output_dir=args.output,
            model=args.model,
            language=args.language,
            max_workers=args.workers
        )
        
        result = pipeline.run_transcription(
            diarization_file=args.diarization,
            segments_dir=args.segments
        )
        
        print("\n🎉 Transcription completed successfully!")
        
    except Exception as e:
        print(f"❌ Transcription failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()