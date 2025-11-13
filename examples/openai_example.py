#!/usr/bin/env python3
"""
Example: OpenAI Pipeline Usage

This script demonstrates how to use the OpenAI diarization pipeline.
"""

import os
from pathlib import Path
from openai.openai_pipeline import OpenAIPipeline, PipelineConfig

def main():
    """Example usage of OpenAI pipeline"""
    
    # Check API key
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ Error: Please set OPENAI_API_KEY in your .env file")
        return
    
    # Configuration
    config = PipelineConfig()
    config.work_dir = Path("output/openai_example")
    config.audio_dir = config.work_dir / "audio"
    config.transcript_dir = config.work_dir / "transcripts"
    
    # Input file (replace with your file)
    input_video = Path("data/example_meeting.mp4")
    
    if not input_video.exists():
        print(f"❌ Error: Input file not found: {input_video}")
        print("Please place your video/audio file in the data/ directory")
        return
    
    # Known speakers (optional)
    known_speakers = ["Alice", "Bob"]  # Replace with your speaker names
    
    # Speaker name mapping (optional)
    speaker_mapping = {
        "SPEAKER_00": "Alice",
        "SPEAKER_01": "Bob"
    }
    
    # Initialize and run pipeline
    print("🚀 Starting OpenAI Pipeline Example")
    
    pipeline = OpenAIPipeline(config)
    
    try:
        transcript_data, summary = pipeline.run_pipeline(
            input_video=input_video,
            speakers=known_speakers,
            speaker_mapping=speaker_mapping
        )
        
        print(f"\n✅ Processing complete!")
        print(f"Results saved to: {config.work_dir}")
        
        # Print summary
        if "error" not in summary:
            print(f"\nMeeting Summary:")
            print(f"- Overview: {summary.get('meeting_overview', {}).get('meeting_type', 'N/A')}")
            print(f"- Participants: {', '.join(summary.get('meeting_overview', {}).get('participants', []))}")
            print(f"- Key topics: {len(summary.get('key_topics_discussed', []))} topics discussed")
            print(f"- Action items: {len(summary.get('action_items', []))} actions identified")
        
    except Exception as e:
        print(f"❌ Pipeline failed: {e}")

if __name__ == "__main__":
    main()