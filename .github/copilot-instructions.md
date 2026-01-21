# Copilot Instructions for AI Coding Agents

## Project Overview
- This project is an audio-to-summary pipeline using Whisper for transcription and a language model (Ollama/llama3.2:3b) for summarization.
- The main workflow is defined in `main.py` using a `StateGraph` (from `langgraph`) with two main nodes: transcription and summarization.
- Audio files (e.g., `.mp3`) are expected in the `data/` directory.

## Architecture & Data Flow
- The entry point is `main.py`. The user provides an audio file path (relative or absolute).
- The pipeline:
  1. **Transcription Node**: Loads the Whisper model (`small`), splits audio into 30-second chunks, transcribes each, and concatenates results.
  2. **Summarization Node**: Sends the transcript to the LLM with a Japanese prompt for concise summarization and typo correction.
- The `StateGraph` manages state transitions and data passing between nodes.

## Key Files & Directories
- `main.py`: Core logic for the pipeline, node definitions, and execution flow.
- `pyproject.toml`: Python dependencies (notably: `langchain`, `langchain-community`, `langgraph`, `openai-whisper`).
- `data/`: Place audio files here for processing.

## Developer Workflows
- **Run the pipeline**: Execute `python main.py` and input the audio file path when prompted.
- **Dependencies**: Install via `pip install -e .` (editable mode) after ensuring Python 3.9+.
- **Model requirements**: Downloads Whisper model weights on first run; ensure internet access.
- **LLM**: Uses Ollama with `llama3.2:3b`—ensure the model is available and properly configured.

## Project Conventions
- All state is passed via a `GraphState` TypedDict.
- Transcription is chunked for long audio files (30s per chunk).
- Summarization prompt is in Japanese and expects typo correction.
- Print statements are used for language detection and output.

## Integration Points
- External dependencies: Whisper, LangChain, LangGraph, Ollama LLM.
- No explicit test or build scripts; extend as needed.

## Example Usage
```sh
python main.py
# Enter the path to the audio file: data/sample.mp3
```

---

Update this file if you add new nodes, change the pipeline, or introduce new conventions.
