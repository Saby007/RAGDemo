"""RAG Orchestrator using Microsoft Agent Framework with Hybrid Search."""

import logging
from typing import List, Dict, AsyncIterator
from azure.identity import DefaultAzureCredential
from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery
from openai import AzureOpenAI

from config import settings

logger = logging.getLogger(__name__)


class HybridRAGOrchestrator:
    """Orchestrates Hybrid RAG using Azure AI Search and Azure OpenAI."""
    
    def __init__(self):
        """Initialize with managed identity authentication."""
        self.credential = DefaultAzureCredential()
        
        # Azure AI Search client
        self.search_client = SearchClient(
            endpoint=settings.azure_search_endpoint,
            index_name=settings.azure_search_index,
            credential=self.credential
        )
        
        # Azure OpenAI client for both embeddings and chat
        self.openai_client = AzureOpenAI(
            azure_endpoint=settings.azure_openai_endpoint,
            azure_ad_token_provider=lambda: self.credential.get_token(
                "https://cognitiveservices.azure.com/.default"
            ).token,
            api_version="2024-08-01-preview"
        )
        
        # System message for the agent
        self.system_message = """You are a helpful AI assistant with access to a knowledge base.
Use the provided context to answer questions accurately and concisely.
If information is not in the context, acknowledge it clearly."""
        
        logger.info("HybridRAGOrchestrator initialized")
    
    async def _hybrid_search(self, query: str, top_k: int = 5) -> str:
        """
        Perform hybrid search (keyword + vector).
        
        Args:
            query: User query
            top_k: Number of results to retrieve
            
        Returns:
            Formatted context string
        """
        try:
            # Get query embedding for vector search
            embedding_response = self.openai_client.embeddings.create(
                model=settings.azure_openai_embedding_deployment,
                input=query
            )
            query_vector = embedding_response.data[0].embedding
            
            # Hybrid search: keyword + vector
            results = self.search_client.search(
                search_text=query,  # Keyword search
                vector_queries=[VectorizedQuery(
                    vector=query_vector,
                    k_nearest_neighbors=top_k,
                    fields="content_embedding"
                )],
                top=top_k
            )
            
            # Format results
            context_parts = []
            for idx, result in enumerate(results, 1):
                content = result.get("content_text", "")
                source = result.get("document_title", f"Doc {idx}")
                context_parts.append(f"[{source}]\n{content}")
            
            return "\n\n".join(context_parts) if context_parts else "No relevant context found."
            
        except Exception as e:
            logger.error(f"Hybrid search error: {e}")
            return f"Search error: {str(e)}"
    
    async def chat(
        self,
        query: str,
        history: List[Dict[str, str]] = None
    ) -> str:
        """
        Process chat request with RAG.
        
        Args:
            query: User query
            history: Conversation history
            
        Returns:
            Assistant response
        """
        # Retrieve context using hybrid search
        context = await self._hybrid_search(query)
        
        # Build enhanced query
        enhanced_query = f"""Context from knowledge base:
{context}

User question: {query}

Answer based on the context provided."""
        
        # Build messages
        messages = [{"role": "system", "content": self.system_message}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": enhanced_query})
        
        # Get response from OpenAI
        response = self.openai_client.chat.completions.create(
            model=settings.azure_openai_deployment,
            messages=messages,
            temperature=0.7
        )
        
        return response.choices[0].message.content
    
    async def chat_stream(
        self,
        query: str,
        history: List[Dict[str, str]] = None
    ) -> AsyncIterator[str]:
        """
        Process chat request with streaming response.
        
        Args:
            query: User query
            history: Conversation history
            
        Yields:
            Response chunks
        """
        # Retrieve context
        context = await self._hybrid_search(query)
        
        # Build enhanced query
        enhanced_query = f"""Context from knowledge base:
{context}

User question: {query}

Answer based on the context provided."""
        
        # Build messages
        messages = [{"role": "system", "content": self.system_message}]
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": enhanced_query})
        
        # Stream response from OpenAI
        stream = self.openai_client.chat.completions.create(
            model=settings.azure_openai_deployment,
            messages=messages,
            temperature=0.7,
            stream=True
        )
        
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


# Global orchestrator instance
orchestrator = HybridRAGOrchestrator()
