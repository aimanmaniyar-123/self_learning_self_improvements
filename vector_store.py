from typing import List, Dict, Any, Optional
import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import text
from sentence_transformers import SentenceTransformer
from config import get_settings


class VectorStore:
    """Vector embeddings storage and retrieval (Groq-compatible)"""
    
    def __init__(
        self,
        session: AsyncSession,
        table_name: str = "agent_memories"
    ):
        self.session = session
        self.table_name = table_name
        settings = get_settings()
        
        # Use local sentence-transformers instead of OpenAI embeddings
        self.embedding_model = SentenceTransformer(settings.EMBEDDING_MODEL)
        self.embedding_dim = settings.EMBEDDING_DIMENSION
    
    async def create_table(self) -> None:
        """Create vector table if not exists"""
        
        query = f"""
        CREATE EXTENSION IF NOT EXISTS vector;
        
        CREATE TABLE IF NOT EXISTS {self.table_name} (
            id SERIAL PRIMARY KEY,
            content TEXT NOT NULL,
            embedding vector({self.embedding_dim}) NOT NULL,
            metadata JSONB,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        
        CREATE INDEX IF NOT EXISTS {self.table_name}_embedding_idx 
        ON {self.table_name} 
        USING ivfflat (embedding vector_cosine_ops)
        WITH (lists = 100);
        """
        
        await self.session.execute(text(query))
        await self.session.commit()
    
    def generate_embedding(self, text: str) -> np.ndarray:
        """Generate embedding using local model"""
        return self.embedding_model.encode(text)
    
    async def add_memory(
        self,
        content: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> int:
        """Add memory to vector store"""
        
        embedding = self.generate_embedding(content)
        
        query = f"""
        INSERT INTO {self.table_name} (content, embedding, metadata)
        VALUES (:content, :embedding, :metadata)
        RETURNING id;
        """
        
        result = await self.session.execute(
            text(query),
            {
                "content": content,
                "embedding": embedding.tolist(),
                "metadata": metadata or {}
            }
        )
        await self.session.commit()
        
        return result.scalar()
    
    async def search_similar(
        self,
        query: str,
        k: int = 5,
        threshold: float = 0.7
    ) -> List[Dict[str, Any]]:
        """Search for similar memories"""
        
        query_embedding = self.generate_embedding(query)
        
        sql = f"""
        SELECT 
            id,
            content,
            metadata,
            1 - (embedding <=> :embedding) AS similarity
        FROM {self.table_name}
        WHERE 1 - (embedding <=> :embedding) > :threshold
        ORDER BY similarity DESC
        LIMIT :k;
        """
        
        result = await self.session.execute(
            text(sql),
            {
                "embedding": query_embedding.tolist(),
                "threshold": threshold,
                "k": k
            }
        )
        
        memories = []
        for row in result:
            memories.append({
                "id": row.id,
                "content": row.content,
                "metadata": row.metadata,
                "similarity": row.similarity
            })
        
        return memories