# GAIA agent with LangGraph

Final project of the Hugging Face Agents Course (Unit 4): an agent that answers
GAIA level-1 questions.

## How it works
LangGraph `StateGraph`: `agent` (LLM with tools) -> `tools` (ToolNode) -> back to `agent`,
until the model answers; then `finalize` cleans the text for exact-match scoring.

Tools: web search (DuckDuckGo), page fetch, Python execution, attached-file reader
(Excel/CSV/PDF/text), image analysis (vision model), audio transcription (faster-whisper),
YouTube transcripts.

LLM: any OpenAI-compatible endpoint. Default: a local Ollama serving `gpt-oss:120b-cloud`
(vision: `gemma4:cloud`). Configure with `LLM_BASE_URL`, `LLM_MODEL`, `VISION_MODEL`.

## Run
```bash
./run.sh          # answers all questions into answers.json (no submission)
./run.sh submit   # submits answers to the course scorer
```
`app.py` is the Gradio version for a Hugging Face Space.
