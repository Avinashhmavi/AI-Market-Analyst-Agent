# Quick Run Commands & URLs

Quick reference guide for running the AI Market Analyst application.

## Setup Commands

### 1. Activate Virtual Environment
```bash
source venv/bin/activate  # On macOS/Linux
# OR
venv\Scripts\activate  # On Windows
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Ingest Documents
```bash
python -m app.ingestion
```

## Run Commands

### Start FastAPI Backend
```bash
python -m app.main
```

**OR using uvicorn directly:**
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Start Streamlit UI
```bash
streamlit run ui/streamlit_app.py
```

## URLs

### API Endpoints
- **API Base URL**: `http://localhost:8000`
- **Health Check**: `http://localhost:8000/health`
- **Test Gemini**: `http://localhost:8000/test-gemini`
- **API Documentation (Swagger)**: `http://localhost:8000/docs`
- **API Documentation (ReDoc)**: `http://localhost:8000/redoc`

### UI
- **Streamlit Dashboard**: `http://localhost:8501`

## API Endpoints

### Q&A
```bash
curl -X POST "http://localhost:8000/qa" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the market size?", "top_k": 5}'
```

### Summary
```bash
curl -X POST "http://localhost:8000/summary" \
  -H "Content-Type: application/json" \
  -d '{"top_k": 10}'
```

### Extract
```bash
curl -X POST "http://localhost:8000/extract" \
  -H "Content-Type: application/json" \
  -d '{}'
```

### Auto-Route
```bash
curl -X POST "http://localhost:8000/route" \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the competitors?"}'
```

## Quick Start Workflow

1. **Activate environment**: `source venv/bin/activate`
2. **Ingest documents**: `python -m app.ingestion`
3. **Start backend** (Terminal 1): `python -m app.main`
4. **Start UI** (Terminal 2): `streamlit run ui/streamlit_app.py`
5. **Access UI**: Open `http://localhost:8501` in browser
6. **Access API docs**: Open `http://localhost:8000/docs` in browser

