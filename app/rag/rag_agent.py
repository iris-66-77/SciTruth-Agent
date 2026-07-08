"""
RAG Agent Module - Support for document upload and question answering
"""
import os
import json
import hashlib
from typing import List, Dict, Any, Optional
from pathlib import Path

# In-memory vector store implementation
class SimpleVectorStore:
    """Simple in-memory vector store for RAG"""
    
    def __init__(self):
        self.documents = []  # List of {id, content, chunks, embeddings, metadata}
        self.vector_dim = 384  # Default dimension for all-MiniLM-L6-v2
    
    def add_document(self, content: str, metadata: Dict[str, Any] = None) -> str:
        """Add a document to the store"""
        doc_id = hashlib.md5(content.encode()).hexdigest()
        
        # Split content into chunks
        chunks = self._split_text(content)
        
        # Generate simple embeddings (using hash-based approach for simplicity)
        embeddings = [self._simple_embed(chunk) for chunk in chunks]
        
        document = {
            "id": doc_id,
            "content": content,
            "chunks": chunks,
            "embeddings": embeddings,
            "metadata": metadata or {},
            "created_at": os.times()[4]  # Approximate creation time
        }
        
        self.documents.append(document)
        return doc_id
    
    def _split_text(self, text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> List[str]:
        """Split text into chunks"""
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = min(start + chunk_size, text_length)
            # Try to split at sentence boundary
            if end < text_length:
                # Find the last period or newline before end
                last_period = text.rfind('. ', start, end)
                last_newline = text.rfind('\n', start, end)
                split_pos = max(last_period + 2, last_newline + 1, start)
                if split_pos > start:
                    end = split_pos
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            start = end - chunk_overlap
            if start <= 0:
                start = end
        
        return chunks
    
    def _simple_embed(self, text: str) -> List[float]:
        """Generate simple embedding using hash-based approach"""
        # Simple hash-based embedding for demonstration
        hash_val = int(hashlib.md5(text.encode()).hexdigest(), 16)
        embedding = []
        for i in range(self.vector_dim):
            embedding.append((hash_val >> (i * 8)) % 256 / 256.0)
        return embedding
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors"""
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        norm1 = sum(a * a for a in vec1) ** 0.5
        norm2 = sum(b * b for b in vec2) ** 0.5
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return dot_product / (norm1 * norm2)
    
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Search for similar documents"""
        query_embedding = self._simple_embed(query)
        
        results = []
        for doc in self.documents:
            for i, chunk in enumerate(doc["chunks"]):
                chunk_embedding = doc["embeddings"][i]
                similarity = self._cosine_similarity(query_embedding, chunk_embedding)
                
                results.append({
                    "doc_id": doc["id"],
                    "chunk": chunk,
                    "similarity": similarity,
                    "metadata": doc["metadata"],
                    "chunk_index": i
                })
        
        # Sort by similarity and take top_k
        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results[:top_k]
    
    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """Get document by ID"""
        for doc in self.documents:
            if doc["id"] == doc_id:
                return doc
        return None
    
    def delete_document(self, doc_id: str) -> bool:
        """Delete document by ID"""
        initial_count = len(self.documents)
        self.documents = [doc for doc in self.documents if doc["id"] != doc_id]
        return len(self.documents) < initial_count
    
    def list_documents(self) -> List[Dict[str, Any]]:
        """List all documents with metadata"""
        return [{
            "id": doc["id"],
            "metadata": doc["metadata"],
            "chunk_count": len(doc["chunks"]),
            "created_at": doc["created_at"]
        } for doc in self.documents]
    
    def clear_all(self):
        """Clear all documents"""
        self.documents = []


class DocumentParser:
    """Document parser for various file formats"""
    
    @staticmethod
    def parse(file_path: str, file_content: bytes = None) -> str:
        """Parse file content based on extension"""
        ext = Path(file_path).suffix.lower()
        
        if ext in ['.txt']:
            return DocumentParser._parse_txt(file_content)
        elif ext in ['.json']:
            return DocumentParser._parse_json(file_content)
        elif ext in ['.md', '.markdown']:
            return DocumentParser._parse_md(file_content)
        else:
            # Default: try to decode as text
            return DocumentParser._parse_txt(file_content)
    
    @staticmethod
    def _parse_txt(content: bytes) -> str:
        """Parse plain text file"""
        try:
            return content.decode('utf-8')
        except:
            try:
                return content.decode('gbk')
            except:
                return content.decode('utf-8', errors='ignore')
    
    @staticmethod
    def _parse_json(content: bytes) -> str:
        """Parse JSON file and extract text content"""
        try:
            data = json.loads(content.decode('utf-8'))
            return json.dumps(data, ensure_ascii=False, indent=2)
        except:
            return DocumentParser._parse_txt(content)
    
    @staticmethod
    def _parse_md(content: bytes) -> str:
        """Parse Markdown file"""
        return DocumentParser._parse_txt(content)


class RAGAgent:
    """
    RAG Agent for document-based question answering
    Supports:
    - Document upload and storage
    - Question answering over uploaded documents
    - Summarization of multiple documents
    """
    
    def __init__(self, llm_client=None):
        self.vector_store = SimpleVectorStore()
        self.llm_client = llm_client
    
    def upload_document(self, file_name: str, content: bytes, metadata: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Upload a document to the RAG system
        
        Args:
            file_name: Name of the file
            content: File content as bytes
            metadata: Additional metadata (author, date, etc.)
        
        Returns:
            Document info with ID
        """
        # Parse document content
        text_content = DocumentParser.parse(file_name, content)
        
        # Add metadata
        doc_metadata = metadata or {}
        doc_metadata["file_name"] = file_name
        doc_metadata["content_length"] = len(text_content)
        
        # Add to vector store
        doc_id = self.vector_store.add_document(text_content, doc_metadata)
        
        return {
            "doc_id": doc_id,
            "file_name": file_name,
            "content_length": len(text_content),
            "message": "Document uploaded successfully"
        }
    
    def delete_document(self, doc_id: str) -> Dict[str, Any]:
        """Delete a document by ID"""
        success = self.vector_store.delete_document(doc_id)
        return {
            "success": success,
            "doc_id": doc_id,
            "message": "Document deleted successfully" if success else "Document not found"
        }
    
    def list_documents(self) -> List[Dict[str, Any]]:
        """List all uploaded documents"""
        return self.vector_store.list_documents()
    
    def retrieve_context(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Retrieve relevant context from uploaded documents"""
        return self.vector_store.search(query, top_k)
    
    def format_context(self, results: List[Dict[str, Any]]) -> str:
        """Format retrieved results into context string"""
        if not results:
            return "未找到相关文档内容。"
        
        context_parts = []
        for i, result in enumerate(results, 1):
            source_name = result["metadata"].get("file_name", "未知来源")
            part = f"【来源 {i} - {source_name}】\n"
            part += f"内容: {result['chunk']}\n"
            context_parts.append(part)
        
        return "\n\n".join(context_parts)
    
    async def answer(self, query: str, top_k: int = 5, use_llm: bool = True) -> Dict[str, Any]:
        """
        Answer a question based on uploaded documents
        
        Args:
            query: User question
            top_k: Number of chunks to retrieve
            use_llm: Whether to use LLM for summarization
        
        Returns:
            Answer with context and sources
        """
        # Retrieve relevant context
        results = self.retrieve_context(query, top_k)
        
        if not results:
            return {
                "query": query,
                "answer": "未找到与问题相关的文档内容。",
                "context": "",
                "sources": [],
                "confidence": 0.0
            }
        
        context = self.format_context(results)
        
        if use_llm and self.llm_client:
            # Generate answer using LLM
            prompt = f"""
基于以下文档内容，回答用户的问题：

【文档内容】
{context}

【问题】
{query}

请根据以上文档内容，给出准确的回答。如果文档内容不足以回答问题，请说明。
"""
            try:
                answer = await self.llm_client.generate(prompt)
            except Exception as e:
                answer = f"生成回答时出错: {str(e)}"
        else:
            # Direct context summary without LLM
            answer = f"根据文档内容，关于'{query}'的相关信息如下：\n\n{context}"
        
        # Extract unique sources
        sources = []
        seen_sources = set()
        for result in results:
            source_name = result["metadata"].get("file_name", "未知来源")
            if source_name not in seen_sources:
                seen_sources.add(source_name)
                sources.append({
                    "file_name": source_name,
                    "doc_id": result["doc_id"]
                })
        
        # Calculate confidence based on similarity
        avg_similarity = sum(r["similarity"] for r in results) / len(results) if results else 0.0
        
        return {
            "query": query,
            "answer": answer,
            "context": context,
            "sources": sources,
            "confidence": round(avg_similarity * 100, 2)
        }
    
    async def summarize_documents(self, doc_ids: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Summarize uploaded documents
        
        Args:
            doc_ids: List of document IDs to summarize (None = all documents)
        
        Returns:
            Summary of documents
        """
        all_docs = self.vector_store.list_documents()
        
        if doc_ids:
            docs_to_summarize = [d for d in all_docs if d["id"] in doc_ids]
        else:
            docs_to_summarize = all_docs
        
        if not docs_to_summarize:
            return {
                "summary": "没有找到需要总结的文档。",
                "document_count": 0,
                "documents": []
            }
        
        # Collect all content for summarization
        full_content = ""
        for doc_info in docs_to_summarize:
            doc = self.vector_store.get_document(doc_info["id"])
            if doc:
                full_content += f"【文档: {doc['metadata'].get('file_name', '未知')}】\n{doc['content'][:3000]}\n\n"
        
        if self.llm_client:
            prompt = f"""
请总结以下文档内容：

{full_content}

请提供一份详细的总结报告，包括：
1. 主要发现和结论
2. 关键数据和实验结果（如果有）
3. 研究假设和方法论（如果有）
4. 文档之间的联系和共同点
"""
            try:
                summary = await self.llm_client.generate(prompt)
            except Exception as e:
                summary = f"生成总结时出错: {str(e)}"
        else:
            summary = f"已上传 {len(docs_to_summarize)} 个文档，总内容约 {len(full_content)} 字符。\n\n如需详细总结，请配置LLM客户端。"
        
        return {
            "summary": summary,
            "document_count": len(docs_to_summarize),
            "documents": docs_to_summarize,
            "content_length": len(full_content)
        }
    
    async def analyze_hypothesis(self, doc_ids: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Analyze hypotheses from uploaded experimental data documents
        
        Args:
            doc_ids: List of document IDs to analyze (None = all documents)
        
        Returns:
            Analysis of hypotheses
        """
        all_docs = self.vector_store.list_documents()
        
        if doc_ids:
            docs_to_analyze = [d for d in all_docs if d["id"] in doc_ids]
        else:
            docs_to_analyze = all_docs
        
        if not docs_to_analyze:
            return {
                "analysis": "没有找到需要分析的文档。",
                "document_count": 0,
                "hypotheses": [],
                "documents": []
            }
        
        # Collect all content for analysis
        full_content = ""
        doc_names = []
        for doc_info in docs_to_analyze:
            doc = self.vector_store.get_document(doc_info["id"])
            if doc:
                file_name = doc["metadata"].get("file_name", "未知")
                doc_names.append(file_name)
                full_content += f"【文档: {file_name}】\n{doc['content'][:5000]}\n\n"
        
        if self.llm_client:
            prompt = f"""
请分析以下实验数据文档中的研究假设：

{full_content}

请分析：
1. 每篇文档提出的主要研究假设是什么？
2. 这些假设之间有什么联系或差异？
3. 实验设计如何检验这些假设？
4. 实验结果支持或反驳了哪些假设？
5. 不同文档之间的假设是否一致或存在矛盾？

请以结构化的方式呈现分析结果。
"""
            try:
                analysis = await self.llm_client.generate(prompt)
            except Exception as e:
                analysis = f"分析时出错: {str(e)}"
        else:
            analysis = f"已上传 {len(docs_to_analyze)} 个文档。\n文档列表: {', '.join(doc_names)}\n\n如需分析假设，请配置LLM客户端。"
        
        return {
            "analysis": analysis,
            "document_count": len(docs_to_analyze),
            "documents": docs_to_analyze,
            "doc_names": doc_names
        }
    
    def clear_all_documents(self) -> Dict[str, Any]:
        """Clear all uploaded documents"""
        self.vector_store.clear_all()
        return {
            "success": True,
            "message": "All documents cleared successfully"
        }


# Global instance
_rag_agent = None


def get_rag_agent(llm_client=None) -> RAGAgent:
    """Get or create RAG agent instance"""
    global _rag_agent
    if _rag_agent is None:
        _rag_agent = RAGAgent(llm_client=llm_client)
    return _rag_agent


# Example usage
if __name__ == "__main__":
    import asyncio
    
    async def test():
        agent = RAGAgent()
        
        doc_content1 = """Experiment 1: Vitamin C and colds
        
Hypothesis: Vitamin C can shorten cold duration.

Method: Randomized double-blind controlled trial with 500 participants taking 1000mg vitamin C or placebo daily for 3 months.

Result: Vitamin C group had 1.5 days shorter cold duration on average, p<0.05.

Conclusion: Vitamin C has significant effect on shortening cold duration."""
        
        doc1 = agent.upload_document(
            "experiment1.txt",
            doc_content1.encode('utf-8'),
            {"author": "Zhang et al.", "year": "2023"}
        )
        print("Uploaded doc1:", doc1)
        
        doc_content2 = """Experiment 2: Vitamin C dosage study
        
Hypothesis: High-dose vitamin C (2000mg/day) is more effective than standard dose (1000mg/day).

Method: Three-arm RCT with 900 participants divided into placebo, 1000mg, and 2000mg groups.

Result: 2000mg group had 20% lower cold incidence, 1000mg group had 15% lower.

Conclusion: High-dose vitamin C is superior but difference is not significant."""
        
        doc2 = agent.upload_document(
            "experiment2.txt",
            doc_content2.encode('utf-8'),
            {"author": "Wang et al.", "year": "2022"}
        )
        print("Uploaded doc2:", doc2)
        
        docs = agent.list_documents()
        print("\nDocuments:", docs)
        
        results = agent.retrieve_context("vitamin C cold", top_k=3)
        print("\nRetrieval results:", results)
        
        answer = await agent.answer("What effect does vitamin C have on colds?", use_llm=False)
        print("\nAnswer:", answer)
        
        summary = await agent.summarize_documents()
        print("\nSummary:", summary)
        
        analysis = await agent.analyze_hypothesis()
        print("\nHypothesis Analysis:", analysis)
    
    asyncio.run(test())