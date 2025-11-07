from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from app.models import (
    QARequest, QAResponse,
    SummaryRequest, SummaryResponse,
    ExtractRequest, ExtractResponse,
    RouteRequest, RouteResponse
)
from app.retriever import VectorRetriever
from app.generator import GeminiGenerator
from app.router import QueryRouter
import os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(
    title="AI Market Analyst API",
    description="RAG-based market analysis system using Gemini and Pinecone",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
retriever = VectorRetriever()
generator = GeminiGenerator()
router = QueryRouter()


# Prompt templates
QA_PROMPT_TEMPLATE = """SYSTEM: You are an expert market analyst. Answer based only on the context below.

If the answer is not found in the context, reply "Not in document."

CONTEXT:
{context}

QUESTION:
{question}

Answer:"""

SUMMARY_PROMPT_TEMPLATE = """SYSTEM: Summarize this market research report into:

1. Market Overview
2. Growth Trends
3. Competitive Landscape
4. SWOT (Strengths, Weaknesses, Opportunities, Threats)
5. Recommendations

Use bullet points and one short conclusion paragraph.

CONTEXT:
{context}

Summary:"""

EXTRACT_PROMPT_TEMPLATE = """SYSTEM: You are a strict JSON extractor. Return ONLY valid JSON following this schema:

{{
  "company": "",
  "product": "",
  "market_size_usd_billion": 0,
  "cagr_percent_5yr": 0,
  "projected_size_2030_usd_billion": 0,
  "current_market_share_percent": 0,
  "competitors": [{{"name": "", "market_share_percent": 0, "notes": ""}}],
  "strengths": [],
  "weaknesses": [],
  "opportunities": [],
  "threats": [],
  "conclusion": ""
}}

Do NOT include any extra text or explanations. Return ONLY the JSON object.

CONTEXT:
{context}

JSON:"""


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "AI Market Analyst API",
        "version": "1.0.0",
        "endpoints": ["/qa", "/summary", "/extract", "/route"]
    }


@app.post("/qa", response_model=QAResponse)
async def answer_question(request: QARequest):
    """
    Answer a factual question using RAG.
    """
    try:
        # Retrieve relevant chunks
        chunks = retriever.retrieve(request.question, top_k=request.top_k)
        
        if not chunks:
            return QAResponse(
                answer="No relevant information found in the document.",
                sources=[],
                query_type="QA"
            )
        
        # Build context from chunks
        context = "\n\n".join([chunk['text'] for chunk in chunks])
        
        # Build prompt
        prompt = QA_PROMPT_TEMPLATE.format(
            context=context,
            question=request.question
        )
        
        # Generate answer
        answer = generator.generate_text(prompt)
        
        # Format sources
        sources = [
            {
                "text": chunk['text'][:200] + "..." if len(chunk['text']) > 200 else chunk['text'],
                "score": chunk['score'],
                "chunk_index": chunk['metadata'].get('chunk_index', -1)
            }
            for chunk in chunks
        ]
        
        return QAResponse(
            answer=answer,
            sources=sources,
            query_type="QA"
        )
    except Exception as e:
        error_msg = str(e)
        # Return a more user-friendly error response
        if "API key" in error_msg or "leaked" in error_msg.lower() or "authentication" in error_msg.lower():
            raise HTTPException(
                status_code=401,
                detail={
                    "error": "API Key Error",
                    "message": error_msg,
                    "help": "Please check your GEMINI_API_KEY in the .env file and ensure it's valid."
                }
            )
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/summary", response_model=SummaryResponse)
async def generate_summary(request: SummaryRequest):
    """
    Generate market research summary.
    """
    try:
        # Retrieve more chunks for summary (broader context)
        # Use a generic query to get diverse chunks
        chunks = retriever.retrieve("market overview growth trends competitive landscape", top_k=request.top_k)
        
        if not chunks:
            # Try alternative query
            chunks = retriever.retrieve("innovate inc market research", top_k=request.top_k)
        
        # Build context
        context = "\n\n".join([chunk['text'] for chunk in chunks])
        
        # Build prompt
        prompt = SUMMARY_PROMPT_TEMPLATE.format(context=context)
        
        # Generate summary
        summary = generator.generate_text(prompt)
        
        return SummaryResponse(
            summary=summary,
            query_type="SUMMARY"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/extract", response_model=ExtractResponse)
async def extract_structured_data(request: ExtractRequest):
    """
    Extract structured JSON data from the report.
    """
    try:
        # For extraction, we want comprehensive context
        # Retrieve many chunks with diverse queries
        all_chunks = []
        
        # Multiple queries to get comprehensive coverage
        queries = [
            "market size revenue growth",
            "competitors market share",
            "strengths weaknesses opportunities threats",
            "company product performance"
        ]
        
        for query in queries:
            chunks = retriever.retrieve(query, top_k=10)
            all_chunks.extend(chunks)
        
        # Remove duplicates based on chunk_index
        seen_indices = set()
        unique_chunks = []
        for chunk in all_chunks:
            idx = chunk['metadata'].get('chunk_index', -1)
            if idx not in seen_indices:
                seen_indices.add(idx)
                unique_chunks.append(chunk)
        
        # Build comprehensive context
        context = "\n\n".join([chunk['text'] for chunk in unique_chunks])
        
        # Build prompt
        prompt = EXTRACT_PROMPT_TEMPLATE.format(context=context)
        
        # Generate and parse JSON
        extracted_data = generator.generate_json(prompt)
        
        return ExtractResponse(
            data=extracted_data,
            query_type="EXTRACT"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/route", response_model=RouteResponse)
async def route_query(request: RouteRequest):
    """
    Automatically route query to appropriate endpoint.
    """
    try:
        # Classify intent
        route = router.classify_intent(request.query)
        
        # Route to appropriate handler
        result = None
        
        if route == "QA":
            qa_request = QARequest(question=request.query, top_k=5)
            qa_response = await answer_question(qa_request)
            result = {
                "answer": qa_response.answer,
                "sources": qa_response.sources
            }
        elif route == "SUMMARY":
            summary_request = SummaryRequest(top_k=10)
            summary_response = await generate_summary(summary_request)
            result = {
                "summary": summary_response.summary
            }
        elif route == "EXTRACT":
            extract_request = ExtractRequest()
            extract_response = await extract_structured_data(extract_request)
            result = {
                "data": extract_response.data
            }
        
        return RouteResponse(
            route=route,
            result=result
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.get("/test-gemini")
async def test_gemini():
    """Test Gemini API key."""
    try:
        test_response = generator.generate_text("Say 'API key is working' if you can read this.")
        return {
            "status": "success",
            "message": "Gemini API is working",
            "test_response": test_response
        }
    except Exception as e:
        error_msg = str(e)
        return {
            "status": "error",
            "message": "Gemini API key test failed",
            "error": error_msg,
            "help": "Please generate a new API key at https://makersuite.google.com/app/apikey"
        }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

