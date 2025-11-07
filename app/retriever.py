import os
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
import pinecone
from dotenv import load_dotenv

load_dotenv()


class VectorRetriever:
    """Retriever class for semantic search in Pinecone."""
    
    def __init__(self):
        """Initialize Pinecone connection and embedding model."""
        # Initialize Pinecone
        api_key = os.getenv("PINECONE_API_KEY")
        environment = os.getenv("PINECONE_ENVIRONMENT")  # Optional for newer API
        index_name = os.getenv("PINECONE_INDEX_NAME", "market-analyst-index")
        
        if not api_key:
            raise ValueError("PINECONE_API_KEY must be set")
        
        # Initialize Pinecone (try newer API first)
        try:
            pc = pinecone.Pinecone(api_key=api_key)
            self.index = pc.Index(index_name)
        except Exception:
            # Fallback to legacy API (requires environment)
            if not environment:
                raise ValueError("PINECONE_ENVIRONMENT must be set for legacy Pinecone API")
            pinecone.init(api_key=api_key, environment=environment)
            self.index = pinecone.Index(index_name)
        
        # Load embedding model
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.embedding_dim = 384  # Dimension for all-MiniLM-L6-v2
    
    def encode_query(self, query: str) -> List[float]:
        """
        Encode query text into embedding vector.
        
        Args:
            query: Query text
        
        Returns:
            Embedding vector as list of floats
        """
        embedding = self.embedding_model.encode(query, convert_to_numpy=True)
        return embedding.tolist()
    
    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve top-K similar chunks from Pinecone.
        
        Args:
            query: Query text
            top_k: Number of results to return
        
        Returns:
            List of dictionaries with 'text', 'score', and 'metadata' keys
        """
        # Encode query
        query_embedding = self.encode_query(query)
        
        # Query Pinecone
        try:
            results = self.index.query(
                vector=query_embedding,
                top_k=top_k,
                include_metadata=True
            )
            
            # Format results
            retrieved_chunks = []
            for match in results.matches:
                chunk_data = {
                    'text': match.metadata.get('text', ''),
                    'score': float(match.score),
                    'metadata': match.metadata
                }
                retrieved_chunks.append(chunk_data)
            
            return retrieved_chunks
        except Exception as e:
            raise Exception(f"Error querying Pinecone: {str(e)}")
    
    def get_all_chunks(self) -> List[str]:
        """
        Retrieve all chunks from the index (for full document operations).
        
        Returns:
            List of all chunk texts
        """
        try:
            # Query with a dummy vector to get all results
            # Note: This is a workaround; in production, you might want to store
            # all chunks separately or use a different approach
            results = self.index.query(
                vector=[0.0] * self.embedding_dim,  # Dummy vector
                top_k=10000,  # Large number to get all chunks
                include_metadata=True
            )
            
            chunks = []
            for match in results.matches:
                if 'text' in match.metadata:
                    chunks.append(match.metadata['text'])
            
            return chunks
        except Exception as e:
            # If query fails, try fetching stats and iterating
            try:
                stats = self.index.describe_index_stats()
                total_vectors = stats.total_vector_count
                
                # For now, return empty list and let ingestion handle full text
                # In production, you'd implement proper pagination
                return []
            except Exception:
                raise Exception(f"Error retrieving all chunks: {str(e)}")

