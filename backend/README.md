# Backend Setup Guide

## Prerequisites

- Python 3.9 or higher
- pip (Python package manager)
- Ollama running locally (`ollama pull gemma4:26b`, `ollama pull granite-embedding:278m` and `ollama pull kev:4b-q4_K_M`)

## Installation Steps

### 1. Create Virtual Environment

```bash
# Navigate to backend directory
cd backend

# Create virtual environment
python -m venv venv
```

### 2. Activate Virtual Environment

**Windows (PowerShell):**
```powershell
venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
venv\Scripts\activate.bat
```

**macOS/Linux:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment

```bash
# Copy the example environment file
copy .env.example .env  # Windows
# or
cp .env.example .env    # macOS/Linux

# Optional: override OLLAMA_* settings
# OLLAMA_BASE_URL=http://localhost:11434
```

### 5. Ensure Qdrant is Running

Before starting the backend, make sure Qdrant is running:

```bash
# Check if Qdrant is running
docker ps | grep qdrant

# If not running, start it
cd ../docker
docker-compose up -d
```

### 6. Add Data

Put your knowledge base files in `~/source-data/` (i.e. `$HOME/source-data`). Every `.txt`, `.md`, `.csv`, `.docx`, `.pptx` and `.xlsx` file in that folder (README files excluded, other types such as images skipped) is indexed for both semantic (vector) and BM25 search.

- **Images are indexed too.** Image files (`.jpg`, `.jpeg`, `.png`, `.webp`, `.gif`, `.bmp`) and pictures inside `.docx` / `.pptx` files (charts, exhibits, screenshots) are described by an Ollama vision model (default `qwen2.5vl:7b`, set `OLLAMA_VISION_MODEL` to change it, or set it to an empty string to disable). The description (transcribed text, chart titles, axes and data values) is indexed for both BM25 and vector search.
  - Run `ollama pull qwen2.5vl:7b` first.
  - Descriptions are made in the background, so the server starts straight away and images become searchable as they finish. On a CPU-only machine this takes about 2-3 minutes per image. Progress is in the log (`[Images]`) and `GET /api/stats` (`images`).
  - Descriptions are cached in `backend/.image_cache/`, so each unique image is only processed once. Repeated pictures are indexed once.
- The folder is outside the repo on purpose, so private documents never end up in git. To use a different folder, set the `SOURCE_DATA_DIR` environment variable, and keep it outside the repo too (the backend logs a warning if it is inside).
- To try the demo, copy the demo data, kept in `~/tracked-demo-data` (`$HOME/tracked-demo-data`, outside the repo): `mkdir -p ~/source-data && cp ~/tracked-demo-data/diverse_it_kb.csv ~/source-data/`.
- The index is rebuilt from scratch on every startup, so **restart the backend after adding, changing or removing files**.
- Install the parsers with the rest of the dependencies: `pip install -r requirements.txt` (adds `python-docx`, `python-pptx`, `openpyxl`).

### 7. Run the Backend

```bash
# From the backend directory with venv activated
python main.py

# Or using uvicorn directly
uvicorn main:app --host 0.0.0.0 --port 8000
```

Reload mode is off on purpose: restart the server after changing the code.

The backend will:
1. Load the IT knowledge base data
2. Create embeddings for all documents
3. Store embeddings in Qdrant
4. Start the API server

**Note:** The first startup takes 1-2 minutes as it processes and indexes all documents.

## Verify Backend is Working

### Check Health Endpoint

Open a browser or use curl:

```bash
curl http://localhost:8000/
```

Expected response:
```json
{
  "status": "healthy",
  "message": "IT Knowledge Base RAG API is running",
  "version": "1.0.0"
}
```

### Test Query Endpoint

```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"How do I fix VPN issues?\"}"
```

### Check Stats

```bash
curl http://localhost:8000/api/stats
```

## API Documentation

Once running, visit:
- **Interactive API Docs**: http://localhost:8000/docs
- **Alternative Docs**: http://localhost:8000/redoc

## Troubleshooting

### Module Not Found Errors

```bash
# Ensure virtual environment is activated
# You should see (venv) in your terminal prompt

# Reinstall dependencies
pip install -r requirements.txt
```

### Qdrant Connection Errors

```bash
# Verify Qdrant is running
docker ps

# Check Qdrant logs
docker logs qdrant-it-kb

# Restart Qdrant if needed
docker restart qdrant-it-kb
```

### Ollama errors

- Verify `OLLAMA_BASE_URL` in `.env` (if set)
- Check Ollama is running and models are pulled

### Data Loading Errors

- Check that `~/source-data/` (or `SOURCE_DATA_DIR`) exists and contains at least one supported file
- Restart the backend after changing files in the folder
- Verify the files are not corrupted (unreadable files are skipped with a warning in the log)
- Ensure file has proper headers

### Port Already in Use

If port 8000 is already in use:

```bash
# Change port in main.py or use uvicorn with custom port
uvicorn main:app --port 8001
```

## Development Tips

### Restarting After Code Changes

The server does not reload itself: stop it (Ctrl+C) and start it again after
editing the code. Avoid `--reload`. In reload mode uvicorn reserves port 8000
straight away but only starts answering once the index is built, a few minutes
later. Under WSL's mirrored networking (`networkingMode=mirrored`) that leaves
`localhost:8000` unreachable for the whole run, while the machine's network
address still works.

### Logging

View detailed logs in the terminal. Adjust log level in `main.py`:

```python
logging.basicConfig(level=logging.DEBUG)  # More verbose
```

### Testing Changes

After modifying `rag_engine_optimized.py`, restart the server to rebuild the index with new settings.

## Next Steps

After the backend is running successfully:
1. Set up the frontend (see `frontend/README.md`)
2. Test the full-stack application
3. Experiment with different queries
4. Adjust RAG parameters for better results

