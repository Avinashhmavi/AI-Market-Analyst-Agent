import os
from typing import List
from sentence_transformers import SentenceTransformer
import pinecone
from dotenv import load_dotenv
from app.utils import chunk_text, clean_text
from tqdm import tqdm

load_dotenv()


class DocumentIngester:
    """Class for ingesting documents into Pinecone."""
    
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
    
    def read_document(self, file_path: str) -> str:
        """
        Read document from file.
        
        Args:
            file_path: Path to document file
        
        Returns:
            Document text content
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            return clean_text(content)
        except Exception as e:
            raise Exception(f"Error reading document: {str(e)}")
    
    def ingest(self, file_path: str, chunk_size: int = 500, overlap: int = 50):
        """
        Ingest document: read, chunk, embed, and upload to Pinecone.
        
        Args:
            file_path: Path to document file
            chunk_size: Target chunk size in tokens
            overlap: Number of tokens to overlap between chunks
        """
        print(f"Reading document from {file_path}...")
        text = self.read_document(file_path)
        
        print(f"Chunking text (chunk_size={chunk_size}, overlap={overlap})...")
        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        print(f"Created {len(chunks)} chunks")
        
        print("Computing embeddings...")
        embeddings = self.embedding_model.encode(chunks, show_progress_bar=True, convert_to_numpy=True)
        
        print("Uploading to Pinecone...")
        # Prepare vectors for upsert
        vectors_to_upsert = []
        for i, (chunk, embedding) in enumerate(tqdm(zip(chunks, embeddings), total=len(chunks))):
            vector_data = {
                'id': f'chunk_{i}',
                'values': embedding.tolist(),
                'metadata': {
                    'text': chunk,
                    'chunk_index': i
                }
            }
            vectors_to_upsert.append(vector_data)
        
        # Upsert in batches (Pinecone recommends batches of 100)
        batch_size = 100
        for i in tqdm(range(0, len(vectors_to_upsert), batch_size)):
            batch = vectors_to_upsert[i:i + batch_size]
            self.index.upsert(vectors=batch)
        
        print(f"Successfully ingested {len(chunks)} chunks into Pinecone!")
        return len(chunks)


def main():
    """Main function to run ingestion."""
    # Get file path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    file_path = os.path.join(project_root, 'data', 'innovate_report.txt')
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Document not found at {file_path}")
    
    # Ingest document
    ingester = DocumentIngester()
    ingester.ingest(file_path)


if __name__ == "__main__":
    main()

