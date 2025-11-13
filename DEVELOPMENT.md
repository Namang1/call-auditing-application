# Development Guide

This guide provides detailed information for developers working with the OpenAI Diarize project.

## Project Structure

```
openai-diarize/
├── openai/                          # OpenAI-based pipeline
│   ├── OpenAI_Diarized_Pipeline.ipynb  # Original notebook
│   ├── openai_pipeline.py           # Converted Python script
│   └── pyproject.toml               # Poetry dependencies
├── pyannote/                        # PyAnnote + OpenAI pipeline  
│   ├── Diarize.ipynb               # Diarization notebook
│   ├── transcribe.ipynb            # Transcription notebook
│   ├── diarize.py                  # Diarization script
│   ├── transcribe.py               # Transcription script
│   └── pyproject.toml              # Poetry dependencies
├── examples/                        # Usage examples
│   ├── openai_example.py
│   └── pyannote_example.py
├── requirements.txt                 # Combined dependencies
├── setup.py                        # Setup script
├── .env.example                    # Environment template
├── .gitignore
├── LICENSE
└── README.md
```

## Development Setup

### Prerequisites

1. **Python 3.11+**
2. **FFmpeg** - Required for audio processing
3. **Git** - For version control
4. **API Keys**:
   - OpenAI API key
   - Hugging Face API key (for PyAnnote)

### Installation

1. **Clone and setup**:
   ```bash
   git clone <repository-url>
   cd openai-diarize
   python setup.py
   ```

2. **Configure environment**:
   ```bash
   cp .env.example .env
   # Edit .env with your API keys
   ```

3. **Install dependencies**:
   ```bash
   # Option 1: pip
   pip install -r requirements.txt
   
   # Option 2: Poetry (for development)
   cd openai && poetry install
   cd ../pyannote && poetry install
   ```

## Architecture Overview

### OpenAI Pipeline (`openai/`)

The OpenAI pipeline uses OpenAI's Whisper model for both transcription and speaker diarization in a single step.

**Key Components**:
- `AudioProcessor`: Handles audio extraction, noise reduction, and VAD
- `SpeakerManager`: Manages speaker references and voice encoding
- `TranscriptionEngine`: Interfaces with OpenAI's diarization API
- `MeetingSummarizer`: Generates meeting summaries and insights
- `OpenAIPipeline`: Main orchestrator

**Workflow**:
1. Extract and preprocess audio from video
2. Apply noise reduction and Voice Activity Detection
3. Split audio into manageable chunks
4. Send chunks to OpenAI with speaker references
5. Combine results and adjust timestamps
6. Generate meeting summaries and insights

### PyAnnote Pipeline (`pyannote/`)

The PyAnnote pipeline uses PyAnnote.audio for high-accuracy speaker diarization, then OpenAI Whisper for transcription.

**Key Components**:

**Diarization (`diarize.py`)**:
- `AudioPreprocessor`: Advanced audio preprocessing
- `PyAnnoteDiarizer`: PyAnnote.audio integration
- `SegmentOptimizer`: Merges and optimizes speaker segments
- `SegmentExporter`: Exports individual audio segments

**Transcription (`transcribe.py`)**:
- `OpenAITranscriber`: Whisper transcription with threading
- `TranscriptProcessor`: Creates readable transcripts and summaries
- `TranscriptionPipeline`: Complete transcription workflow

**Workflow**:
1. Preprocess audio (denoise, normalize, filter)
2. Run PyAnnote speaker diarization
3. Optimize segments (merge, VAD trimming)
4. Export individual speaker segments
5. Transcribe segments with OpenAI Whisper
6. Generate conversation transcripts and speaker analytics

## API Integration

### OpenAI Integration

The project uses OpenAI's API for:
- **Whisper transcription**: `whisper-1` model
- **Diarization**: `gpt-4o-transcribe-diarize` model (when available)
- **Meeting summaries**: `gpt-4o-mini` model

**Key Features**:
- Supports speaker references for better accuracy
- Word-level timestamps
- Multi-language support
- Batch processing with proper rate limiting

### Hugging Face Integration

PyAnnote models are hosted on Hugging Face:
- **Speaker Diarization**: `pyannote/speaker-diarization-3.1`
- **Alternative**: `pyannote/speaker-diarization-community-1`

**Requirements**:
- Hugging Face API token
- Accept model license agreements
- GPU recommended (falls back to CPU)

## Configuration

### Environment Variables

```bash
# Required
OPENAI_API_KEY=your_openai_key_here
HUGGINGFACE_API_KEY=your_hf_key_here

# Optional
OPENAI_INSIGHT_MODEL=gpt-4o-mini
MAX_WORKERS=4
SAMPLE_RATE=16000
```

### Pipeline Configuration

**OpenAI Pipeline**:
```python
config = PipelineConfig(
    sample_rate=16000,
    overlap_seconds=0.5,
    vad_min_silence_ms=500,
    vad_padding_ms=150
)
```

**PyAnnote Pipeline**:
```python
# Preprocessing options
apply_denoise=True
apply_highpass=True  
apply_loudness_norm=True
target_loudness_lufs=-23.0

# Segment optimization
max_gap=1.0              # Max gap to merge (seconds)
target_max_len=20.0      # Target segment length
min_duration=1.5         # Minimum segment duration
```

## Testing

### Unit Tests

```bash
# Run tests for specific pipeline
cd openai
python -m pytest tests/

cd ../pyannote  
python -m pytest tests/
```

### Integration Tests

```bash
# Test with sample audio
python examples/openai_example.py
python examples/pyannote_example.py
```

### Performance Testing

```bash
# Benchmark processing times
python scripts/benchmark.py --input sample.mp4 --iterations 5
```

## Performance Optimization

### OpenAI Pipeline

1. **Chunk Size**: Adjust chunk duration based on content
2. **Parallel Processing**: Use multiple workers for API calls
3. **Speaker References**: Provide good quality reference audio
4. **Rate Limiting**: Respect OpenAI API limits

### PyAnnote Pipeline

1. **GPU Acceleration**: Use CUDA if available
2. **Model Selection**: Choose appropriate PyAnnote model
3. **Preprocessing**: Balance quality vs speed
4. **Threading**: Optimize worker count for transcription

### General Optimizations

1. **Audio Quality**: Higher quality input = better results
2. **Segment Length**: 10-20 second segments work best
3. **Memory Management**: Monitor memory usage for long files
4. **Caching**: Cache preprocessed audio when possible

## Error Handling

### Common Issues

1. **API Rate Limits**: Implement exponential backoff
2. **Memory Issues**: Process in smaller chunks
3. **Audio Format**: Ensure proper format conversion
4. **Model Loading**: Handle PyAnnote model download failures

### Debug Mode

```bash
# Enable verbose logging
export LOG_LEVEL=DEBUG
python openai/openai_pipeline.py --input file.mp4 --debug
```

### Error Recovery

- **Partial Results**: Save intermediate results
- **Retry Logic**: Implement smart retry for API failures
- **Fallbacks**: Graceful degradation when models fail

## Contributing

### Code Style

- Follow PEP 8 guidelines
- Use type hints
- Add docstrings for all functions
- Write comprehensive error messages

### Git Workflow

1. Create feature branch: `git checkout -b feature/new-feature`
2. Make changes and test thoroughly
3. Commit with descriptive messages
4. Push and create pull request

### Adding New Features

1. **New Pipeline**: Extend base pipeline classes
2. **New Models**: Add model configurations
3. **New Formats**: Update audio processors
4. **New APIs**: Create new integration modules

## Deployment

### Production Setup

1. **Environment**: Use production-grade Python environment
2. **Dependencies**: Pin exact versions
3. **Secrets**: Use secure secret management
4. **Monitoring**: Add logging and metrics
5. **Scaling**: Consider containerization

### Docker Deployment

```dockerfile
FROM python:3.11-slim

# Install system dependencies
RUN apt-get update && apt-get install -y ffmpeg

# Copy and install requirements
COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy application
COPY . /app
WORKDIR /app

# Run pipeline
CMD ["python", "openai/openai_pipeline.py"]
```

## Troubleshooting

### Common Problems

1. **FFmpeg not found**: Install FFmpeg system-wide
2. **API authentication**: Check API keys and permissions
3. **Memory errors**: Reduce chunk size or batch size
4. **Model loading**: Clear model cache and retry
5. **Audio format**: Convert to supported formats

### Performance Issues

1. **Slow processing**: Check GPU availability
2. **High memory**: Monitor and optimize chunk sizes
3. **API timeouts**: Implement proper retry logic
4. **Quality issues**: Review preprocessing settings

## Future Enhancements

### Planned Features

1. **Real-time Processing**: Stream processing capabilities
2. **More Models**: Additional diarization models
3. **Multi-language**: Enhanced language support
4. **Web Interface**: Browser-based interface
5. **Batch Processing**: Large-scale file processing

### Research Areas

1. **Custom Models**: Fine-tuned models for specific domains
2. **Voice Cloning**: Advanced speaker identification
3. **Emotion Detection**: Sentiment analysis integration
4. **Video Analysis**: Visual speaker detection