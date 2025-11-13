#!/usr/bin/env python3
"""
Example: PyAnnote + OpenAI Pipeline Usage

This script demonstrates how to use the PyAnnote diarization + OpenAI transcription pipeline.
"""

import os
import sys
from pathlib import Path

# Add parent directories to path
sys.path.append(str(Path(__file__).parent.parent))

from pyannote.diarize import PyAnnotePipeline
from pyannote.transcribe import TranscriptionPipeline

def main():
    """Example usage of PyAnnote + OpenAI pipeline"""
    
    # Check API keys
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ Error: Please set OPENAI_API_KEY in your .env file")
        return
    
    if not os.getenv("HUGGINGFACE_API_KEY"):
        print("❌ Error: Please set HUGGINGFACE_API_KEY in your .env file")
        return
    
    # Input file (replace with your file)
    input_video = Path("data/example_meeting.mp4")
    
    if not input_video.exists():
        print(f"❌ Error: Input file not found: {input_video}")
        print("Please place your video/audio file in the data/ directory")
        return
    
    # Output directory
    output_dir = Path("output/pyannote_example")
    
    print("🚀 Starting PyAnnote + OpenAI Pipeline Example")
    
    try:
        # Step 1: Diarization with PyAnnote
        print("\n🎭 Step 1: Speaker Diarization with PyAnnote")
        
        diarization_pipeline = PyAnnotePipeline(
            output_dir=output_dir,
            model_name="pyannote/speaker-diarization-3.1",  # Use latest model
            apply_denoise=True,
            apply_highpass=True,
            apply_loudness_norm=True
        )
        
        diarization_result = diarization_pipeline.run_diarization(
            input_path=input_video,
            num_speakers=2,  # Adjust as needed
            export_segments=True
        )
        
        print(f"✅ Diarization complete: {len(diarization_result['optimized_segments'])} segments")
        
        # Step 2: Transcription with OpenAI
        print("\n🎙️ Step 2: Transcription with OpenAI Whisper")
        
        transcription_pipeline = TranscriptionPipeline(
            output_dir=output_dir / "transcripts",
            model="whisper-1",
            language="en",  # Change as needed
            max_workers=4
        )
        
        transcription_result = transcription_pipeline.run_transcription(
            diarization_file=output_dir / "final_diarization_vad.json",
            segments_dir=output_dir / "final_segments"
        )
        
        print(f"✅ Transcription complete!")
        
        # Print summary
        summary = transcription_result["pipeline_summary"]
        print(f"\nPipeline Summary:")
        print(f"- Total segments: {summary['total_segments']}")
        print(f"- Successfully transcribed: {summary['transcribed_segments']}")
        print(f"- Speakers detected: {', '.join(summary['speakers_detected'])}")
        print(f"- Total duration: {summary['total_duration_minutes']:.1f} minutes")
        print(f"\nResults saved to: {output_dir}")
        
        # Show output files
        print(f"\nOutput files:")
        for name, path in transcription_result["output_files"].items():
            print(f"- {name}: {path}")
        
    except Exception as e:
        print(f"❌ Pipeline failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()