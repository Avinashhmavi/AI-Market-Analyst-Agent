# AI Market Analyst - RAG-Based Market Research System

A Retrieval-Augmented Generation (RAG) system that enables intelligent Q&A, market summaries, and structured data extraction from market research documents using Gemini 2.5 Flash/Pro, Pinecone vector database, and Sentence Transformers.

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Setup & Run Instructions](#setup--run-instructions)
- [Design Decisions](#design-decisions)
- [API Usage](#api-usage)
- [Project Structure](#project-structure)

## Features

- **Q&A System**: Answer factual questions about market research documents using semantic search
- **Market Summary**: Generate comprehensive summaries with market overview, trends, competitive landscape, and SWOT analysis
- **Structured Extraction**: Extract structured JSON data (company info, market metrics, competitors, SWOT) from documents
- **Auto-Routing**: Intelligent query classification that automatically routes queries to the appropriate endpoint
- **Streamlit UI**: User-friendly web interface for interacting with all features

## Architecture

```
┌─────────────┐
│  Streamlit  │
│     UI      │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│  FastAPI    │
│   Backend   │
└──────┬──────┘
       │
   ┌───┴───┐
   │       │
   ▼       ▼
   ┌──────┐ ┌──────────┐
│Gemini│ │ Pinecone │
│ 2.5  │ │   Vector │
│Flash │ │    DB    │
└──────┘ └──────────┘
```

## Setup & Run Instructions

### Prerequisites

- Python 3.8 or higher
- Pinecone account (free tier available)
- Google Gemini API key
- Virtual environment (recommended)

### Step 1: Clone and Navigate to Project

```bash
cd /
```

### Step 2: Create Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Set Up Environment Variables

Create a `.env` file in the project root with the following variables:

```env
# Gemini API Key 
GEMINI_API_KEY=your_gemini_api_key_here

# Pinecone Configuration
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_ENVIRONMENT=your_environment  # Optional for newer Pinecone API
PINECONE_INDEX_NAME=market-analyst-index  # Optional, defaults to this

```

### Step 5: Create Pinecone Index

1. Log in to your Pinecone dashboard
2. Create a new index with the following settings:
   - **Index Name**: `market-analyst-index` (or match your `PINECONE_INDEX_NAME`)
   - **Dimensions**: `384` (for all-MiniLM-L6-v2 embeddings)
   - **Metric**: `cosine`
   - **Pod Type**: `s1.x1` (or any available pod type)

Alternatively, the index will be created automatically on first use if your Pinecone API key has permissions.

### Step 6: Ingest Documents

Place your market research document in the `data/` directory (e.g., `data/innovate_report.txt`), then run:

```bash
python -m app.ingestion
```

This will:
- Read the document
- Chunk it into overlapping segments
- Generate embeddings
- Upload to Pinecone

### Step 7: Start the FastAPI Backend

```bash
python -m app.main
```

Or using uvicorn directly:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`

### Step 8: Start the Streamlit UI (Optional)

In a new terminal:

```bash
streamlit run ui/streamlit_app.py
```

The UI will be available at `http://localhost:8501`

### Step 9: Verify Setup

Test the API health endpoint:

```bash
curl http://localhost:8000/health
```

Test Gemini API key:

```bash
curl http://localhost:8000/test-gemini
```

## Design Decisions

### Chunking Strategy

**Choice**: Word-based chunking with `chunk_size=500` words and `overlap=50` words

**Rationale**:
1. **500-word chunks**: This size balances context preservation with retrieval precision. Smaller chunks (100-200 words) would fragment related information, while larger chunks (1000+ words) would dilute semantic relevance and increase noise in retrieval results.

2. **50-word overlap**: The overlap ensures that important information spanning chunk boundaries isn't lost. This is particularly crucial for market research documents where key metrics or company information might be split across sentences. The 10% overlap ratio (50/500) is a proven standard in RAG systems.

3. **Word-based vs. Token-based**: We use word-based chunking for simplicity and consistency. While token-based chunking (using tiktoken or similar) would be more accurate for LLM context windows, word-based chunking is sufficient for our embedding model (all-MiniLM-L6-v2) which operates on word-level semantics.

4. **No semantic chunking**: We chose fixed-size chunks over semantic chunking (e.g., splitting on paragraphs/sentences) because:
   - Market research documents have variable paragraph lengths
   - Fixed-size chunks provide consistent embedding dimensions
   - Semantic boundaries are preserved through overlap
   - Simpler implementation with predictable performance


### Embedding Model

**Choice**: `all-MiniLM-L6-v2` from Sentence Transformers

**Rationale**:
1. **Performance vs. Speed**: This model provides an excellent balance between embedding quality and inference speed. It's a distilled version of larger models, offering 80% of the performance at 5x the speed.

2. **Dimension Size (384)**: The 384-dimensional embeddings are:
   - Small enough for fast similarity computation
   - Large enough to capture semantic nuances
   - Cost-effective for Pinecone storage and querying

3. **General Purpose**: `all-MiniLM-L6-v2` is trained on diverse text corpora, making it suitable for domain-specific documents like market research without requiring fine-tuning.

4. **Production Ready**: This model is:
   - Battle-tested in production systems
   - Lightweight (80MB) and easy to deploy
   - Compatible with all major vector databases
   - Supports multiple languages

**Alternatives Considered**:
- **OpenAI text-embedding-ada-002**: Better quality but requires API calls, adds latency and cost
- **all-mpnet-base-v2**: Higher quality but slower and larger (768 dimensions)


### Vector Database

**Choice**: Pinecone

**Rationale**:
1. **Managed Service**: Pinecone is a fully managed vector database, eliminating the need for:
   - Infrastructure setup and maintenance
   - Scaling and sharding logic
   - Index optimization
   - Backup and recovery systems

2. **Performance**: Pinecone offers:
   - Sub-100ms query latency at scale
   - Built-in index optimization
   - Automatic scaling
   - High availability

3. **Developer Experience**: 
   - Simple Python SDK
   - Easy index management
   - Good documentation and community support
   - Free tier for development

4. **Production Features**:
   - Metadata filtering (useful for chunk indexing)
   - Hybrid search capabilities (if needed later)
   - Multi-region support
   - Enterprise-grade security

**Alternatives Considered**:
- **Chroma**: Good for local development but requires self-hosting in production
- **Weaviate**: Feature-rich but more complex setup
- **Qdrant**: Open-source and performant but requires infrastructure management


### LLM Model

**Choice**: Gemini 2.5 Flash (primary) with Gemini 2.5 Pro (fallback)

**Rationale**:
1. **Model Selection Strategy**: The code implements a tiered fallback approach:
   - **Primary**: `gemini-2.5-flash` - Fast, cost-effective model optimized for speed
   - **Fallback**: `gemini-2.5-pro` - More capable model if Flash is unavailable
   - **Final Fallback**: Any available Gemini model from the API

2. **Why Gemini 2.5 Flash First**:
   - **Speed**: Significantly faster response times (critical for RAG applications)
   - **Cost**: Lower API costs while maintaining good quality
   - **Sufficient Capability**: Handles Q&A, summarization, and JSON extraction well
   - **Production Ready**: Stable and reliable for production workloads

3. **Why Gemini 2.5 Pro as Fallback**:
   - **Higher Quality**: Better reasoning and more nuanced responses
   - **Better JSON Generation**: More reliable structured output
   - **Comprehensive Understanding**: Better for complex multi-step reasoning

4. **Automatic Fallback**: The system gracefully handles model unavailability:
   - If `gemini-2.5-flash` is unavailable, automatically tries `gemini-2.5-pro`
   - If both fail, falls back to any available model from the API
   - Ensures the system continues working even if specific models are deprecated

**Model Availability**:
- The code checks for model availability at initialization
- Uses `genai.list_models()` to discover available models
- Ensures compatibility with future Gemini model versions


### Data Extraction Prompt

**Choice**: Strict JSON schema with retry logic and regex-based JSON extraction

**Design Elements**:

1. **Explicit Schema Definition**: The prompt includes a complete JSON schema example:
   ```json
   {
     "company": "",
     "product": "",
     "market_size_usd_billion": 0,
     ...
   }
   ```
   This gives the LLM a clear template to follow, reducing hallucination and ensuring consistent output structure.

2. **Strict Instructions**: The prompt explicitly states:
   - "Return ONLY valid JSON"
   - "Do NOT include any extra text or explanations"
   - "Return ONLY the JSON object"
   
   This minimizes the chance of getting markdown code blocks or explanatory text.

3. **Low Temperature (0.3)**: We use `temperature=0.3` for JSON generation to ensure:
   - Deterministic, structured output
   - Reduced creativity (which can introduce invalid JSON)
   - Higher consistency across runs

4. **Retry Logic with Stricter Prompt**: If the first attempt fails to parse as JSON:
   - We retry with an even stricter prompt: "Return ONLY valid JSON. No explanations, no markdown, no code blocks."
   - Temperature is lowered to 0.1 for maximum determinism
   - This handles edge cases where the model adds formatting

5. **Regex-Based JSON Extraction**: Before parsing, we use regex to extract JSON from the response:
   ```python
   json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
   ```
   This handles cases where the model adds preamble text like "Here's the JSON:" or wraps it in markdown.

6. **Comprehensive Context**: For extraction, we retrieve chunks from multiple diverse queries:
   - "market size revenue growth"
   - "competitors market share"
   - "strengths weaknesses opportunities threats"
   - "company product performance"
   
   This ensures we have comprehensive coverage of all required fields.

**Why This Works**:
- **Schema-first approach**: By showing the exact structure, we guide the LLM to produce valid JSON
- **Defense in depth**: Multiple layers (strict prompt → low temperature → regex extraction → retry) ensure reliability
- **Error recovery**: Retry logic handles the 5-10% of cases where the first attempt fails

## API Usage

### Base URL

All endpoints are available at: `http://localhost:8000`

### 1. Q&A Endpoint

**Endpoint**: `POST /qa`

**Description**: Answer factual questions about the market research document using RAG.

**Request Body**:
```json
{
  "question": "What is Innovate Inc.'s current market share?",
  "top_k": 5
}
```

**Parameters**:
- `question` (string, required): The question to answer
- `top_k` (integer, optional, default=5): Number of document chunks to retrieve (1-20)

**Example Request**:
```bash
curl -X POST "http://localhost:8000/qa" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the projected market size in 2030?",
    "top_k": 5
  }'
```

**Example Response**:
```json
{
  "answer": "Based on the document, the projected market size in 2030 is $15.2 billion USD, representing a CAGR of 12.5% over the next 5 years.",
  "sources": [
    {
      "text": "The market is projected to reach $15.2 billion by 2030...",
      "score": 0.892,
      "chunk_index": 12
    },
    {
      "text": "With a compound annual growth rate (CAGR) of 12.5%...",
      "score": 0.856,
      "chunk_index": 15
    }
  ],
  "query_type": "QA"
}
```

**Python Example**:
```python
import requests

response = requests.post(
    "http://localhost:8000/qa",
    json={
        "question": "Who are Innovate Inc.'s main competitors?",
        "top_k": 5
    }
)
data = response.json()
print(data["answer"])
```

### 2. Summary Endpoint

**Endpoint**: `POST /summary`

**Description**: Generate a comprehensive market research summary including market overview, growth trends, competitive landscape, SWOT analysis, and recommendations.

**Request Body**:
```json
{
  "top_k": 10
}
```

**Parameters**:
- `top_k` (integer, optional, default=10): Number of document chunks to retrieve (1-50)

**Example Request**:
```bash
curl -X POST "http://localhost:8000/summary" \
  -H "Content-Type: application/json" \
  -d '{
    "top_k": 10
  }'
```

**Example Response**:
```json
{
  "summary": "## Market Overview\n\nThe market for innovative technology solutions...\n\n## Growth Trends\n\n- Market size: $8.5B in 2024, projected to reach $15.2B by 2030\n- CAGR: 12.5% over 5 years\n...",
  "query_type": "SUMMARY"
}
```

**Python Example**:
```python
import requests

response = requests.post(
    "http://localhost:8000/summary",
    json={"top_k": 15}
)
data = response.json()
print(data["summary"])
```

### 3. Extract Endpoint

**Endpoint**: `POST /extract`

**Description**: Extract structured JSON data from the market research document, including company information, market metrics, competitors, and SWOT analysis.

**Request Body**:
```json
{}
```

**Note**: No parameters required. The endpoint automatically retrieves comprehensive context from the document.

**Example Request**:
```bash
curl -X POST "http://localhost:8000/extract" \
  -H "Content-Type: application/json" \
  -d '{}'
```

**Example Response**:
```json
{
  "data": {
    "company": "Innovate Inc.",
    "product": "AI-Powered Analytics Platform",
    "market_size_usd_billion": 8.5,
    "cagr_percent_5yr": 12.5,
    "projected_size_2030_usd_billion": 15.2,
    "current_market_share_percent": 18.5,
    "competitors": [
      {
        "name": "TechCorp Solutions",
        "market_share_percent": 22.3,
        "notes": "Leading competitor with strong enterprise presence"
      },
      {
        "name": "DataVision Inc.",
        "market_share_percent": 15.8,
        "notes": "Fast-growing startup with innovative features"
      }
    ],
    "strengths": [
      "Advanced AI capabilities",
      "Strong customer retention",
      "Scalable infrastructure"
    ],
    "weaknesses": [
      "Limited international presence",
      "Higher pricing than competitors"
    ],
    "opportunities": [
      "Growing demand for AI solutions",
      "Expansion into emerging markets"
    ],
    "threats": [
      "Increased competition",
      "Regulatory changes"
    ],
    "conclusion": "Innovate Inc. is well-positioned in a growing market..."
  },
  "query_type": "EXTRACT"
}
```

**Python Example**:
```python
import requests
import json

response = requests.post(
    "http://localhost:8000/extract",
    json={}
)
data = response.json()
extracted = data["data"]

print(f"Company: {extracted['company']}")
print(f"Market Share: {extracted['current_market_share_percent']}%")
print(f"Competitors: {len(extracted['competitors'])}")
```

### 4. Route Endpoint (Auto-Routing)

**Endpoint**: `POST /route`

**Description**: Automatically classify a user query and route it to the appropriate endpoint (QA, SUMMARY, or EXTRACT).

**Request Body**:
```json
{
  "query": "Give me the competitors and their market shares"
}
```

**Parameters**:
- `query` (string, required): User query to classify and process

**Example Request**:
```bash
curl -X POST "http://localhost:8000/route" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the market size?"
  }'
```

**Example Response**:
```json
{
  "route": "QA",
  "result": {
    "answer": "The current market size is $8.5 billion USD...",
    "sources": [...]
  }
}
```

**Python Example**:
```python
import requests

response = requests.post(
    "http://localhost:8000/route",
    json={"query": "Summarize the market research report"}
)
data = response.json()

print(f"Detected intent: {data['route']}")
print(f"Result: {data['result']}")
```

### Additional Endpoints

#### Health Check

```bash
curl http://localhost:8000/health
```

Response:
```json
{"status": "healthy"}
```

#### Test Gemini API

```bash
curl http://localhost:8000/test-gemini
```

#### API Documentation

Interactive API documentation (Swagger UI) is available at:
- `http://localhost:8000/docs`
- `http://localhost:8000/redoc` (ReDoc format)

## Project Structure

```
AI_MARKET_Analyst/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI application and endpoints
│   ├── generator.py         # Gemini LLM wrapper
│   ├── retriever.py         # Pinecone vector retrieval
│   ├── ingestion.py         # Document ingestion pipeline
│   ├── router.py            # Query classification and routing
│   ├── models.py            # Pydantic request/response models
│   └── utils.py             # Utility functions (chunking, text cleaning)
├── ui/
│   └── streamlit_app.py     # Streamlit web interface
├── data/
│   └── innovate_report.txt  # Sample market research document
├── eval/
│   └── compare_embeddings.py # Evaluation scripts
├── requirements.txt         # Python dependencies
├── Dockerfile              # Docker configuration
└── README.md              
```

## Troubleshooting

### Common Issues

1. **"PINECONE_API_KEY must be set"**
   - Ensure your `.env` file exists and contains `PINECONE_API_KEY`
   - Check that the `.env` file is in the project root directory

2. **"GEMINI_API_KEY not found"**
   - Verify your `.env` file has the correct `GEMINI_API_KEY`
   - Test your API key at `http://localhost:8000/test-gemini`

3. **"Index not found" in Pinecone**
   - Create the index manually in Pinecone dashboard, or
   - Ensure your API key has permissions to create indices

4. **Empty retrieval results**
   - Verify documents have been ingested: check Pinecone dashboard
   - Ensure the index name matches your `PINECONE_INDEX_NAME` environment variable

5. **JSON parsing errors in /extract**
   - The endpoint has automatic retry logic
   - If issues persist, check the Gemini API response format
   - Verify your document contains the required information

## License

This project is provided for demonstration purposes.

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

---

Built by Avinash with ❤️ for VAIA - Agentic AI Residency Program
