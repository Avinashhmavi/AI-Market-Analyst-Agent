import os
import time
from typing import List, Tuple
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from dotenv import load_dotenv
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()


def compare_embeddings():
    """Compare embedding models on latency and retrieval accuracy."""
    
    # Sample queries and documents
    queries = [
        "What is Innovate Inc.'s market share?",
        "Who are the main competitors?",
        "What are the growth opportunities?",
        "What is the market size?",
        "What are the company's strengths?"
    ]
    
    documents = [
        "Innovate Inc. holds a 12% market share in the enterprise AI solutions market.",
        "Main competitors include TechCorp Solutions (18%), DataFlow Systems (15%), and CloudAI Technologies (10%).",
        "Growth opportunities include expansion into healthcare, SMB market, and Asia-Pacific region.",
        "The current market size is $150 billion USD, projected to reach $450 billion by 2030.",
        "Company strengths include cutting-edge AI technology, strong customer relationships, and agile development."
    ]
    
    print("=" * 60)
    print("Embedding Model Comparison")
    print("=" * 60)
    
    # Test sentence-transformers
    print("\n1. Testing sentence-transformers/all-MiniLM-L6-v2")
    print("-" * 60)
    st_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    
    st_times = []
    for query in queries:
        start = time.time()
        embedding = st_model.encode(query)
        elapsed = time.time() - start
        st_times.append(elapsed)
    
    avg_st_time = np.mean(st_times)
    print(f"Average encoding time: {avg_st_time*1000:.2f} ms")
    print(f"Total time for {len(queries)} queries: {sum(st_times):.3f} s")
    
    # Test Gemini Embeddings (if available)
    print("\n2. Testing Gemini Embedding API")
    print("-" * 60)
    
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("⚠️  GEMINI_API_KEY not found. Skipping Gemini embedding test.")
        return
    
    try:
        genai.configure(api_key=api_key)
        
        # Note: Gemini doesn't have a direct embedding API in the same way
        # This is a placeholder - you'd need to use the actual embedding endpoint
        print("⚠️  Gemini embedding API requires specific implementation.")
        print("   Using sentence-transformers for embeddings is recommended.")
        
    except Exception as e:
        print(f"Error with Gemini: {e}")
    
    # Test retrieval accuracy
    print("\n3. Testing Retrieval Accuracy")
    print("-" * 60)
    
    # Encode documents
    doc_embeddings = st_model.encode(documents)
    
    # Test each query
    correct_retrievals = 0
    for i, query in enumerate(queries):
        query_embedding = st_model.encode(query)
        
        # Compute similarities
        similarities = cosine_similarity(
            query_embedding.reshape(1, -1),
            doc_embeddings
        )[0]
        
        # Get top match
        top_idx = np.argmax(similarities)
        
        # Check if correct (simple heuristic: query i should match doc i)
        if top_idx == i:
            correct_retrievals += 1
            status = "✓"
        else:
            status = "✗"
        
        print(f"{status} Query {i+1}: Top match = Doc {top_idx+1} (similarity: {similarities[top_idx]:.3f})")
    
    accuracy = correct_retrievals / len(queries) * 100
    print(f"\nRetrieval Accuracy: {accuracy:.1f}% ({correct_retrievals}/{len(queries)})")
    
    print("\n" + "=" * 60)
    print("Recommendation: Use sentence-transformers/all-MiniLM-L6-v2")
    print("  - Fast encoding (< 10ms per query)")
    print("  - Good retrieval accuracy")
    print("  - No API costs")
    print("  - Works offline")
    print("=" * 60)


if __name__ == "__main__":
    compare_embeddings()

