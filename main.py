"""
SciTruth Agent - FastAPI Main Application
"""
import logging

logger = logging.getLogger("scitruth.api")

from fastapi import FastAPI, HTTPException, BackgroundTasks, File, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, Dict, Any, List
import sqlite3
import uuid
from datetime import datetime
import json
import asyncio
import tempfile
import shutil

# Import Agent modules (sci_truth architecture)
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
app = FastAPI(title="SciTruth Agent API")

from sci_truth.core.config import get_settings
from sci_truth.core.llm import get_llm
from sci_truth.agents import SimpleAgent, ReActAgent, ReflectionAgent, PlanSolveAgent
from sci_truth.memory import MemoryManager

settings = get_settings()

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATABASE = "rumor_radar.db"

# Mount static files for frontend
app.mount("/static", StaticFiles(directory="public"), name="static")

# Initialize RAG Engine (lazy - may fail if old dependencies missing)
rag_engine = None

# Lazy initialization for LLM clients to avoid blocking startup
# API keys read from environment variables via pydantic Settings — NO hardcoded keys
DEEPSEEK_API_KEY = settings.deepseek_api_key
QWEN_API_KEY = settings.qwen_api_key

deepseek_client = None
qwen_client = None
rag_agent = None

def init_deepseek():
    """Initialize DeepSeek client lazily"""
    global deepseek_client
    if deepseek_client is None:
        try:
            deepseek_client = DeepSeekClient(api_key=DEEPSEEK_API_KEY)
            logger.info("DeepSeek client initialized successfully")
        except Exception as e:
            logger.error("DeepSeek client initialization failed: %s", str(e))
    return deepseek_client

def init_qwen():
    """Initialize Qwen multimodal client lazily"""
    global qwen_client
    if qwen_client is None:
        try:
            qwen_client = QwenMultimodalClient(api_key=QWEN_API_KEY)
            logger.info("Qwen multimodal client initialized successfully")
        except Exception as e:
            qwen_client = None
            logger.error("Qwen multimodal client initialization failed: %s", str(e))
    return qwen_client

def init_rag_agent():
    """Initialize RAG Agent lazily"""
    global rag_agent
    if rag_agent is None:
        ds_client = init_deepseek()
        rag_agent = get_rag_agent(llm_client=ds_client)
        logger.info("RAG Agent initialized successfully")
    return rag_agent


# Pydantic models
class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    message: str
    metadata: Optional[Dict[str, Any]] = None


class ChatResponse(BaseModel):
    session_id: str
    task_id: str
    status: str
    created_at: str


class TaskResponse(BaseModel):
    task_id: str
    session_id: str
    status: str
    result: Optional[Dict[str, Any]] = None
    created_at: str
    updated_at: str


class MessageResponse(BaseModel):
    id: str
    task_id: str
    role: str
    content: str
    created_at: str


class SessionResponse(BaseModel):
    session_id: str
    created_at: str
    updated_at: str
    messages: List[MessageResponse]


# Database helper functions
def get_db():
    """Get database connection"""
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initialize database tables"""
    conn = get_db()
    cursor = conn.cursor()
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            metadata TEXT
        )
    """)
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS tasks (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            result TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (session_id) REFERENCES sessions (id)
        )
    """)
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id TEXT PRIMARY KEY,
            task_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (task_id) REFERENCES tasks (id)
        )
    """)
    
    conn.commit()
    conn.close()


async def process_task(task_id: str, user_message: str, session_id: str):
    """
    Background task to process the user's query
    """
    try:
        # Step 1: Analyze query
        plan = analyze_query(user_message)
        
        # Step 2: Execute search across sources
        search_results = await execute_search(plan)
        
        # Step 3: Aggregate results
        aggregated = aggregate_results(user_message, search_results, plan.query_type.value)
        
        # Step 4: Save result to database
        result_data = {
            "verdict": aggregated.verdict.value,
            "confidence": aggregated.confidence,
            "summary": aggregated.summary,
            "evidence": aggregated.evidence,
            "sources": aggregated.sources,
            "query_type": plan.query_type.value,
            "keywords": plan.keywords
        }
        
        conn = get_db()
        cursor = conn.cursor()
        now = datetime.utcnow().isoformat()
        
        # Update task status
        cursor.execute(
            "UPDATE tasks SET status = ?, result = ?, updated_at = ? WHERE id = ?",
            ("completed", json.dumps(result_data), now, task_id)
        )
        
        # Add assistant response message
        assistant_message = f"【结论】{'真实' if aggregated.verdict == Verdict.TRUE else '虚假' if aggregated.verdict == Verdict.FALSE else '部分真实' if aggregated.verdict == Verdict.PARTIALLY_TRUE else '无法判断'} (置信度: {aggregated.confidence}%)\n\n{aggregated.summary}"
        message_id = str(uuid.uuid4())
        cursor.execute(
            "INSERT INTO messages (id, task_id, role, content, created_at) VALUES (?, ?, ?, ?, ?)",
            (message_id, task_id, "assistant", assistant_message, now)
        )
        
        # Update session updated_at
        cursor.execute(
            "UPDATE sessions SET updated_at = ? WHERE id = ?",
            (now, session_id)
        )
        
        conn.commit()
        conn.close()
        
    except Exception as e:
        # Handle errors
        conn = get_db()
        cursor = conn.cursor()
        now = datetime.utcnow().isoformat()
        
        result_data = {
            "error": str(e),
            "verdict": "error",
            "confidence": 0,
            "summary": f"处理时发生错误: {str(e)}"
        }
        
        cursor.execute(
            "UPDATE tasks SET status = ?, result = ?, updated_at = ? WHERE id = ?",
            ("error", json.dumps(result_data), now, task_id)
        )
        
        conn.commit()
        conn.close()


@app.post("/chat")
async def chat(request: dict):
    """
    Enterprise-grade fact verification endpoint
    Uses the new Evidence Verification Engine with GRADE assessment,
    cross-validation, and LLM synthesis.

    Args:
        message: 用户查询消息
        session_id: 会话ID
        filter_journals: 是否只返回知名期刊论文
        use_llm_enhancement: 是否使用LLM增强搜索（默认True）
    """
    message = request.get("message", "")
    session_id = request.get("session_id", "")
    filter_journals = request.get("filter_journals", False)
    use_llm_enhancement = request.get("use_llm_enhancement", True)

    if not message:
        raise HTTPException(status_code=400, detail="Message is required")

    try:
        # ── RAG 加速层：先查缓存，命中则直接返回 ──
        from app.rag_accelerator import RAGAccelerator
        rag = RAGAccelerator()
        rag.initialize()

        rag_result = rag.query(message, similarity_threshold=0.75, min_confidence=60.0)
        if rag_result and rag_result.is_cache_hit:
            logger.info("[RAG] 缓存命中 (%s), 跳过实时搜索", rag_result.match_type)
            result = {
                "query": message,
                "answer": rag_result.summary,
                "verdict": rag_result.verdict,
                "verdict_label": rag_result.verdict_label,
                "confidence": rag_result.confidence,
                "rag_cache_hit": True,
                "rag_match_type": rag_result.match_type,
                "rag_similarity": round(rag_result.similarity, 3),
                "正面观点": {
                    "summary": f"RAG缓存: {len([p for p in rag_result.papers if p.stance == 'support'])} 条支持证据",
                    "evidence": [
                        {"claim": p.title, "abstract": p.abstract[:300], "type": p.source_type,
                         "source": p.url, "strength": p.strength}
                        for p in rag_result.papers if p.stance == "support"
                    ]
                },
                "反面观点/限制条件": {
                    "summary": f"RAG缓存: {len([p for p in rag_result.papers if p.stance == 'refute'])} 条反对证据",
                    "evidence": [
                        {"claim": p.title, "abstract": p.abstract[:300], "type": p.source_type,
                         "source": p.url, "strength": p.strength}
                        for p in rag_result.papers if p.stance == "refute"
                    ]
                },
                "综合结论": rag_result.summary,
                "置信度评估": {
                    "整体可信度": "高" if float(rag_result.confidence) >= 80 else "中" if float(rag_result.confidence) >= 50 else "低",
                    "共识程度": "RAG缓存命中",
                    "推理说明": f"RAG缓存结果（匹配方式: {rag_result.match_type}，相似度: {rag_result.similarity:.0%}）"
                },
                "推荐阅读": [
                    {"title": p.title, "link": p.url,
                     "relevance": f"{p.source_name} | 等级: {p.strength}"}
                    for p in rag_result.papers[:5] if p.url
                ],
                "keyword_suggestion": "",
                "total_found": len(rag_result.papers),
                "cnki_urls": {},
                "term_mapping": {},
                "pubmed_query": "",
            }
            return result

        # ── RAG 未命中，走正常 ReAct 验证流程 ──
        logger.info("[RAG] 缓存未命中，走 ReAct 验证流程")

        # Primary path: use the new ReAct + Reflection Agent
        agent = _get_agent()
        verification = await agent.run(message)

        # Agent.run() 返回 dict 或 VerificationResult 对象，统一处理
        if isinstance(verification, dict):
            result = dict(verification)  # 浅拷贝
            ev_list = result.get("evidence", [])
            support_count = sum(1 for e in ev_list if isinstance(e, dict) and e.get("stance") == "support")
            refute_count = sum(1 for e in ev_list if isinstance(e, dict) and e.get("stance") == "refute")
            evidence_for_rag = [
                {
                    "title": e.get("title", ""),
                    "source_type": e.get("source_type", ""),
                    "source_name": e.get("source_name", ""),
                    "abstract": e.get("content", e.get("abstract", "")),
                    "url": e.get("url", ""),
                    "authors": e.get("authors", []),
                    "journal": e.get("journal", ""),
                    "stance": e.get("stance", ""),
                    "strength": e.get("strength", ""),
                }
                for e in ev_list if isinstance(e, dict)
            ]
            support_evidence = [e for e in ev_list if isinstance(e, dict) and e.get("stance") == "support"]
            refute_evidence = [e for e in ev_list if isinstance(e, dict) and e.get("stance") == "refute"]
        else:
            result = verification.to_dict()
            support_count = getattr(verification, 'support_count', 0)
            refute_count = getattr(verification, 'refute_count', 0)
            evidence_for_rag = [
                {
                    "title": e.title,
                    "source_type": e.source_type,
                    "source_name": e.source_name,
                    "abstract": e.content,
                    "url": e.url,
                    "authors": e.authors,
                    "journal": e.journal,
                    "stance": e.stance,
                    "strength": e.strength,
                }
                for e in verification.evidence
            ]
            support_evidence = [e for e in verification.evidence if e.stance == "support"]
            refute_evidence = [e for e in verification.evidence if e.stance == "refute"]

        # Add backward-compatible fields for old frontend
        result["正面观点"] = {
            "summary": f"支持证据 {support_count} 条",
            "evidence": [
                {"claim": e.get("title", ""), "abstract": e.get("content", e.get("abstract", "")),
                 "type": e.get("source_type", ""), "source": e.get("url", ""),
                 "authors": e.get("authors", []), "journal": e.get("journal", ""),
                 "strength": e.get("strength", "")}
                for e in support_evidence
            ]
        }
        result["反面观点/限制条件"] = {
            "summary": f"反对证据 {refute_count} 条",
            "evidence": [
                {"claim": e.get("title", ""), "abstract": e.get("content", e.get("abstract", "")),
                 "type": e.get("source_type", ""), "source": e.get("url", ""),
                 "authors": e.get("authors", []), "journal": e.get("journal", ""),
                 "strength": e.get("strength", "")}
                for e in refute_evidence
            ]
        }
        result["综合结论"] = result.get("detailed_conclusion", result.get("summary", ""))
        result["置信度评估"] = {
            "整体可信度": result.get("confidence_level", "中"),
            "共识程度": result.get("consensus", "分析完成"),
            "推理说明": f"ReAct 推理完成"
        }
        result["推荐阅读"] = result.get("recommendations", [])
        result["keyword_suggestion"] = ""
        result["total_found"] = len(ev_list)
        result["cnki_urls"] = {}
        result["term_mapping"] = result.get("term_mapping", {})
        result["pubmed_query"] = result.get("pubmed_query", "")
        result["rag_cache_hit"] = False

        # ── RAG 写入：将验证结果和论文存入缓存 ──
        try:
            rag.store_verification(
                query=message,
                verdict=result.get("verdict", "UNVERIFIABLE"),
                verdict_label=result.get("verdict_label", "无法判断"),
                confidence=float(result.get("confidence", 0)),
                summary=result.get("summary", ""),
                evidence_list=evidence_for_rag,
            )
            logger.info("[RAG] 验证结果已写入缓存")
        except Exception as rag_err:
            logger.warning("[RAG] 缓存写入失败: %s", rag_err)

        return result

    except Exception as e:
        import traceback
        logger.error("Error in /chat endpoint: %s", str(e))
        logger.error(traceback.format_exc())
        return {
            "query": message,
            "answer": f"处理错误: {str(e)}",
            "papers": [],
            "paper_count": 0,
            "正面观点": {"summary": "处理错误", "evidence": []},
            "反面观点/限制条件": {"summary": "处理错误", "evidence": []},
            "综合结论": f"处理错误: {str(e)}",
            "置信度评估": {
                "整体可信度": "低",
                "共识程度": "证据不足",
                "推理说明": f"处理时发生错误: {str(e)}"
            },
            "推荐阅读": [],
            "term_mapping": {},
            "pubmed_query": "",
        }


@app.post("/chat/multimodal")
async def chat_multimodal(
    file: UploadFile = File(...),
    message: Optional[str] = "",
    session_id: Optional[str] = None
):
    """
    Multimodal chat endpoint - supports text + image/video for rumor verification
    
    Args:
        file: Uploaded image or video file
        message: Optional text message
        session_id: Optional session ID
        
    Returns:
        Verification result with multimodal analysis
    """
    qwen_client = init_qwen()
    if not qwen_client:
        raise HTTPException(status_code=500, detail="Qwen multimodal client not initialized")
    
    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as temp_file:
        shutil.copyfileobj(file.file, temp_file)
        temp_path = temp_file.name
    
    try:
        filename = file.filename.lower()
        
        # Determine file type and analyze
        if filename.endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp', '.webp')):
            file_type = "image"
            # Use multimodal model to analyze image
            analysis_prompt = f"这张图片中声称的内容是什么？请详细描述图片中的文字、图表或任何声称信息。"
            multimodal_result = qwen_client.analyze_image(temp_path, analysis_prompt)
        elif filename.endswith(('.mp4', '.mov', '.avi', '.mkv', '.webm')):
            file_type = "video"
            analysis_prompt = f"这段视频中声称的内容是什么？请详细描述视频中的文字、场景或任何声称信息。"
            multimodal_result = qwen_client.analyze_video(temp_path, analysis_prompt)
        else:
            raise HTTPException(status_code=400, detail="Unsupported file type")
        
        # Combine multimodal analysis with user message
        combined_query = f"{multimodal_result}"
        if message:
            combined_query = f"{message}\n\n图片来源信息：{multimodal_result}"
        
        # Step 1: Analyze combined query
        plan = analyze_query(combined_query)
        
        # Step 2: Execute search across sources
        search_results = await execute_search(plan)
        
        # Step 3: Aggregate results
        aggregated = aggregate_results(combined_query, search_results, plan.query_type.value)
        
        # Return result with multimodal context
        return {
            "truth": aggregated.verdict.value == "true",
            "explanation": aggregated.summary,
            "source": aggregated.sources[0] if aggregated.sources else "",
            "confidence": aggregated.confidence,
            "verdict": aggregated.verdict.value,
            "evidence": aggregated.evidence[:5] if aggregated.evidence else [],
            "multimodal_analysis": {
                "file_type": file_type,
                "filename": file.filename,
                "analysis": multimodal_result
            }
        }
        
    except HTTPException:
        raise
    except Exception as e:
        return {
            "truth": None,
            "explanation": f"处理错误: {str(e)}",
            "source": "",
            "confidence": 0,
            "verdict": "error",
            "evidence": [],
            "multimodal_analysis": {
                "file_type": file_type if 'file_type' in dir() else "unknown",
                "filename": file.filename,
                "analysis": "",
                "error": str(e)
            }
        }
    
    finally:
        # Clean up temp file
        os.unlink(temp_path)


@app.post("/chat/async", response_model=ChatResponse)
async def chat_async(request: ChatRequest, background_tasks: BackgroundTasks):
    """
    Create a new chat task and process it in background (async version)
    """
    conn = get_db()
    cursor = conn.cursor()
    
    # Create or use existing session
    if request.session_id:
        cursor.execute("SELECT id FROM sessions WHERE id = ?", (request.session_id,))
        session = cursor.fetchone()
        if not session:
            conn.close()
            raise HTTPException(status_code=404, detail="Session not found")
        session_id = request.session_id
    else:
        session_id = str(uuid.uuid4())
        now = datetime.utcnow().isoformat()
        metadata_json = json.dumps(request.metadata) if request.metadata else None
        cursor.execute(
            "INSERT INTO sessions (id, created_at, updated_at, metadata) VALUES (?, ?, ?, ?)",
            (session_id, now, now, metadata_json)
        )
    
    # Create task
    task_id = str(uuid.uuid4())
    now = datetime.utcnow().isoformat()
    cursor.execute(
        "INSERT INTO tasks (id, session_id, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
        (task_id, session_id, "pending", now, now)
    )
    
    # Create user message
    message_id = str(uuid.uuid4())
    cursor.execute(
        "INSERT INTO messages (id, task_id, role, content, created_at) VALUES (?, ?, ?, ?, ?)",
        (message_id, task_id, "user", request.message, now)
    )
    
    conn.commit()
    conn.close()
    
    # Add background task to process the query
    background_tasks.add_task(process_task, task_id, request.message, session_id)
    
    return ChatResponse(
        session_id=session_id,
        task_id=task_id,
        status="pending",
        created_at=now
    )


@app.get("/task/{task_id}", response_model=TaskResponse)
async def get_task(task_id: str):
    """
    Get task status and result
    """
    conn = get_db()
    cursor = conn.cursor()
    
    cursor.execute(
        "SELECT id, session_id, status, result, created_at, updated_at FROM tasks WHERE id = ?",
        (task_id,)
    )
    task = cursor.fetchone()
    conn.close()
    
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    
    result = json.loads(task["result"]) if task["result"] else None
    
    return TaskResponse(
        task_id=task["id"],
        session_id=task["session_id"],
        status=task["status"],
        result=result,
        created_at=task["created_at"],
        updated_at=task["updated_at"]
    )


@app.get("/session/{session_id}", response_model=SessionResponse)
async def get_session(session_id: str):
    """
    Get session with all messages
    """
    conn = get_db()
    cursor = conn.cursor()
    
    cursor.execute("SELECT id, created_at, updated_at FROM sessions WHERE id = ?", (session_id,))
    session = cursor.fetchone()
    
    if not session:
        conn.close()
        raise HTTPException(status_code=404, detail="Session not found")
    
    cursor.execute("""
        SELECT id, task_id, role, content, created_at 
        FROM messages 
        WHERE task_id IN (SELECT id FROM tasks WHERE session_id = ?)
        ORDER BY created_at ASC
    """, (session_id,))
    
    messages = []
    for row in cursor.fetchall():
        messages.append(MessageResponse(
            id=row["id"],
            task_id=row["task_id"],
            role=row["role"],
            content=row["content"],
            created_at=row["created_at"]
        ))
    
    conn.close()
    
    return SessionResponse(
        session_id=session["id"],
        created_at=session["created_at"],
        updated_at=session["updated_at"],
        messages=messages
    )


@app.get("/sessions")
async def list_sessions():
    """
    List all sessions
    """
    conn = get_db()
    cursor = conn.cursor()
    
    cursor.execute("SELECT id, created_at, updated_at FROM sessions ORDER BY created_at DESC")
    
    sessions = []
    for row in cursor.fetchall():
        sessions.append({
            "session_id": row["id"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"]
        })
    
    conn.close()
    return {"sessions": sessions}


@app.delete("/session/{session_id}")
async def delete_session(session_id: str):
    """
    Delete a session and all related tasks and messages
    """
    conn = get_db()
    cursor = conn.cursor()
    
    cursor.execute("DELETE FROM messages WHERE task_id IN (SELECT id FROM tasks WHERE session_id = ?)", (session_id,))
    cursor.execute("DELETE FROM tasks WHERE session_id = ?", (session_id,))
    cursor.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
    
    conn.commit()
    conn.close()
    
    return {"message": "Session deleted successfully"}


# RAG Retrieval Endpoints
@app.post("/rag/search")
async def rag_search(request: dict):
    """
    RAG retrieval endpoint - search across multiple sources
    
    Request:
    {
        "query": "search query",
        "top_k": 5
    }
    
    Response:
    {
        "query": "...",
        "results": [...],
        "context": "formatted context string"
    }
    """
    query = request.get("query", "")
    top_k = request.get("top_k", 5)
    
    if not query:
        raise HTTPException(status_code=400, detail="Query is required")
    
    try:
        results = await rag_engine.retrieve(query, top_k)
        context = rag_engine.format_results(results)
        
        return {
            "query": query,
            "results": results,
            "context": context,
            "count": len(results)
        }
        
    except Exception as e:
        return {
            "query": query,
            "results": [],
            "context": f"检索失败: {str(e)}",
            "count": 0,
            "error": str(e)
        }


@app.get("/rag/sources")
async def rag_sources():
    """
    Get available RAG data sources
    """
    return {
        "sources": [
            {
                "name": "PubMed",
                "type": "academic",
                "description": "学术论文数据库"
            },
            {
                "name": "Wikipedia",
                "type": "encyclopedia",
                "description": "维基百科百科全书"
            },
            {
                "name": "DuckDuckGo",
                "type": "web",
                "description": "互联网网页搜索"
            }
        ]
    }


@app.get("/")
async def root():
    """
    Serve the frontend application
    """
    return FileResponse("public/index.html")


# Health check endpoint
@app.get("/health")
async def health():
    """
    Health check endpoint
    """
    return {
        "status": "running", 
        "service": "RumorRadar API",
        "deepseek_connected": init_deepseek() is not None
    }


# Verify endpoint for frontend fact-checking
@app.post("/verify")
async def verify(request: dict):
    """
    Fact verification endpoint for frontend
    Returns papers and paper_count for frontend display
    """
    query = request.get("query", "")
    
    if not query:
        raise HTTPException(status_code=400, detail="Query is required")
    
    # Call the existing chat endpoint logic
    result = await chat({"message": query})
    
    # Build papers list from evidence
    papers = []
    positive_evidence = result.get("正面观点", {}).get("evidence", [])
    negative_evidence = result.get("反面观点/限制条件", {}).get("evidence", [])
    
    for ev in positive_evidence + negative_evidence:
        papers.append({
            "title": ev.get("claim", ""),
            "source": ev.get("type", ""),
            "url": ev.get("source", ""),
            "year": "",
            "authors": ev.get("authors", []),
            "abstract": ev.get("abstract", ""),
            "journal": ev.get("journal", ""),
            "strength": ev.get("strength", "")
        })
    
    # Format response for frontend
    return {
        "query": query,
        "result": result.get("综合结论", "暂无结果"),
        "answer": result.get("综合结论", "暂无结果"),
        "papers": papers,
        "paper_count": len(papers),
        "positive_evidence": positive_evidence,
        "negative_evidence": negative_evidence,
        "confidence": result.get("置信度评估", {}).get("整体可信度", "低"),
        "consensus": result.get("置信度评估", {}).get("共识程度", "证据不足"),
        "recommendations": result.get("推荐阅读", [])
    }


# RAG query endpoint for frontend
@app.post("/rag/query")
async def rag_query(request: dict):
    """
    RAG query endpoint for frontend document QA
    """
    query = request.get("query", "")
    
    if not query:
        raise HTTPException(status_code=400, detail="Query is required")
    
    # Call the existing rag_qa endpoint
    result = await rag_qa({"query": query})
    
    # Format response for frontend
    return {
        "query": query,
        "answer": result.get("answer", "暂无答案"),
        "context": result.get("context", ""),
        "sources": result.get("sources", []),
        "confidence": result.get("confidence", 0)
    }


# Documents upload endpoint
@app.post("/documents/upload")
async def documents_upload(files: List[UploadFile] = File(...)):
    """
    Upload documents for RAG
    """
    return await rag_documents_upload(files)


# DeepSeek LLM Endpoints
@app.post("/llm/generate")
async def llm_generate(request: dict):
    """
    Generate response using DeepSeek LLM
    
    Request:
    {
        "prompt": "your prompt",
        "model": "deepseek-chat",
        "max_tokens": 1024,
        "temperature": 0.7
    }
    
    Response:
    {
        "response": "...",
        "model": "deepseek-chat"
    }
    """
    deepseek_client = init_deepseek()
    if not deepseek_client:
        raise HTTPException(status_code=500, detail="DeepSeek client not initialized")
    
    prompt = request.get("prompt", "")
    model = request.get("model", "deepseek-chat")
    max_tokens = request.get("max_tokens", 1024)
    temperature = request.get("temperature", 0.7)
    
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt is required")
    
    try:
        response = await deepseek_client.generate(
            prompt=prompt,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature
        )
        
        return {
            "response": response,
            "model": model,
            "success": True
        }
        
    except Exception as e:
        return {
            "response": f"Error: {str(e)}",
            "model": model,
            "success": False,
            "error": str(e)
        }


@app.post("/llm/rag")
async def llm_rag(request: dict):
    """
    RAG-enhanced LLM response
    
    Request:
    {
        "query": "your question",
        "top_k": 5
    }
    
    Response:
    {
        "query": "...",
        "context": "...",
        "response": "...",
        "sources": [...]
    }
    """
    deepseek_client = init_deepseek()
    if not deepseek_client:
        raise HTTPException(status_code=500, detail="DeepSeek client not initialized")
    
    query = request.get("query", "")
    top_k = request.get("top_k", 5)
    
    if not query:
        raise HTTPException(status_code=400, detail="Query is required")
    
    try:
        # Step 1: Retrieve relevant documents
        results = await rag_engine.retrieve(query, top_k)
        context = rag_engine.format_results(results)
        
        # Step 2: Generate response with context
        response = await deepseek_client.rag_generate(context, query)
        
        return {
            "query": query,
            "context": context,
            "response": response,
            "sources": results,
            "success": True
        }
        
    except Exception as e:
        return {
            "query": query,
            "context": "",
            "response": f"Error: {str(e)}",
            "sources": [],
            "success": False,
            "error": str(e)
        }


@app.get("/llm/status")
async def llm_status():
    """
    Check LLM connection status
    """
    return {
        "connected": deepseek_client is not None,
        "provider": "DeepSeek",
        "api_key_configured": bool(DEEPSEEK_API_KEY)
    }


# Multimodal Endpoints
@app.post("/multimodal/analyze")
async def analyze_multimodal(
    file: UploadFile = File(...),
    prompt: Optional[str] = "分析这个文件的内容"
):
    """
    Analyze an image, audio, or video file using Qwen3.7-Plus
    
    Args:
        file: Uploaded file (image, audio, or video)
        prompt: Analysis prompt
        
    Returns:
        Analysis result
    """
    qwen_client = init_qwen()
    if not qwen_client:
        raise HTTPException(status_code=500, detail="Qwen multimodal client not initialized")
    
    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as temp_file:
        shutil.copyfileobj(file.file, temp_file)
        temp_path = temp_file.name
    
    try:
        # Determine file type
        filename = file.filename.lower()
        
        if filename.endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp', '.webp')):
            result = qwen_client.analyze_image(temp_path, prompt)
            file_type = "image"
        elif filename.endswith(('.mp3', '.wav', '.ogg', '.flac', '.m4a')):
            result = qwen_client.analyze_audio(temp_path, prompt)
            file_type = "audio"
        elif filename.endswith(('.mp4', '.mov', '.avi', '.mkv', '.webm')):
            result = qwen_client.analyze_video(temp_path, prompt)
            file_type = "video"
        else:
            raise HTTPException(status_code=400, detail="Unsupported file type")
        
        return {
            "success": True,
            "file_type": file_type,
            "filename": file.filename,
            "result": result
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "filename": file.filename
        }
    
    finally:
        # Clean up temp file
        os.unlink(temp_path)


@app.post("/multimodal/chat")
async def multimodal_chat(request: dict):
    """
    Chat with Qwen3.7-Plus model
    
    Request:
    {
        "messages": [{"role": "user", "content": "..."}],
        "max_tokens": 1024,
        "temperature": 0.7
    }
    
    Response:
    {
        "response": "...",
        "model": "qwen3.7-plus"
    }
    """
    qwen_client = init_qwen()
    if not qwen_client:
        raise HTTPException(status_code=500, detail="Qwen multimodal client not initialized")
    
    messages = request.get("messages", [])
    max_tokens = request.get("max_tokens", 1024)
    temperature = request.get("temperature", 0.7)
    
    if not messages:
        raise HTTPException(status_code=400, detail="Messages are required")
    
    try:
        response = qwen_client.chat(messages, max_tokens, temperature)
        
        return {
            "response": response,
            "model": "qwen3.7-plus",
            "success": True
        }
        
    except Exception as e:
        return {
            "response": f"Error: {str(e)}",
            "model": "qwen3.7-plus",
            "success": False,
            "error": str(e)
        }


@app.get("/multimodal/status")
async def multimodal_status():
    """
    Check multimodal service status
    """
    return {
        "connected": qwen_client is not None,
        "provider": "Alibaba Cloud DashScope",
        "model": "qwen3.7-plus",
        "api_key_configured": bool(QWEN_API_KEY),
        "supported_types": ["image", "audio", "video"]
    }


# Paper Writing Assistant Endpoints
@app.post("/paper/evaluate")
async def evaluate_paper(paper: Dict[str, Any]):
    """
    Evaluate a paper's evidence level
    
    Request:
    {
        "title": "Paper title",
        "abstract": "Abstract text",
        "journal": "Journal name",
        "publication_date": "2023",
        "authors": ["Author1", "Author2"]
    }
    
    Response:
    {
        "score": 85,
        "level": "高",
        "reasoning": ["...", "..."],
        "study_type": "rct"
    }
    """
    evaluator = PaperEvaluator()
    result = evaluator.evaluate(paper)
    return result


@app.post("/paper/review")
async def generate_review(request: Dict[str, Any]):
    """
    Generate a literature review based on search query
    
    Request:
    {
        "topic": "COVID-19 vaccine efficacy",
        "max_papers": 10
    }
    
    Response:
    {
        "review": "Markdown formatted review..."
    }
    """
    topic = request.get("topic", "")
    max_papers = request.get("max_papers", 10)
    
    if not topic:
        raise HTTPException(status_code=400, detail="Topic is required")
    
    # Search PubMed for relevant papers
    papers = await rag_engine.retriever.search_pubmed(topic, max_results=max_papers)
    
    # Generate review
    generator = LiteratureReviewGenerator()
    review = generator.generate_review(papers, topic)
    
    return {
        "topic": topic,
        "paper_count": len(papers),
        "review": review
    }


@app.post("/paper/abstract")
async def generate_abstract(request: Dict[str, Any]):
    """
    Generate structured abstract from paper information
    
    Request:
    {
        "title": "Paper title",
        "abstract": "Original abstract text"
    }
    
    Response:
    {
        "structured_abstract": "Markdown formatted abstract..."
    }
    """
    title = request.get("title", "")
    abstract = request.get("abstract", "")
    
    if not abstract:
        raise HTTPException(status_code=400, detail="Abstract is required")
    
    generator = AbstractGenerator()
    structured_abstract = generator.generate(title, abstract)
    
    return {
        "title": title,
        "structured_abstract": structured_abstract
    }


@app.post("/paper/compare")
async def compare_papers(request: Dict[str, Any]):
    """
    Compare two papers
    
    Request:
    {
        "paper1": {
            "title": "Paper 1 title",
            "abstract": "Abstract 1",
            "journal": "Journal 1",
            "publication_date": "2023"
        },
        "paper2": {
            "title": "Paper 2 title",
            "abstract": "Abstract 2",
            "journal": "Journal 2",
            "publication_date": "2022"
        }
    }
    
    Response:
    {
        "comparison": "Markdown comparison table..."
    }
    """
    paper1 = request.get("paper1", {})
    paper2 = request.get("paper2", {})
    
    if not paper1.get("title") or not paper2.get("title"):
        raise HTTPException(status_code=400, detail="Both papers need titles")
    
    comparer = PaperComparer()
    comparison = comparer.compare(paper1, paper2)
    
    return {
        "paper1_title": paper1.get("title"),
        "paper2_title": paper2.get("title"),
        "comparison": comparison
    }


@app.get("/paper/evaluate/sample")
async def evaluate_sample_paper():
    """
    Test endpoint with a sample paper
    """
    sample_paper = {
        "title": "Randomized Controlled Trial of COVID-19 Vaccine Efficacy",
        "abstract": "Background: COVID-19 vaccines have been developed rapidly. Methods: We conducted a randomized controlled trial with 10,000 participants. Results: Vaccine efficacy was 95% with no severe adverse events. Conclusion: The vaccine is safe and effective.",
        "journal": "New England Journal of Medicine",
        "publication_date": "2023",
        "authors": ["Smith", "Johnson", "Williams"]
    }
    
    evaluator = PaperEvaluator()
    result = evaluator.evaluate(sample_paper)
    
    return {
        "paper": sample_paper,
        "evaluation": result
    }


# Scholarly Origin Tracing Endpoints
@app.post("/scholarly/trace")
async def trace_scholarly_origin(request: Dict[str, Any]):
    """
    Trace the academic origin of a claim
    
    Request:
    {
        "claim": "维生素C能预防新冠",
        "max_papers": 20
    }
    
    Response:
    {
        "claim": "...",
        "earliest_paper": {...},
        "key_papers": [...],
        "research_evolution": [...],
        "search_hint": "...",
        "copyright_notice": "..."
    }
    """
    claim = request.get("claim", "")
    max_papers = request.get("max_papers", 20)
    
    if not claim:
        raise HTTPException(status_code=400, detail="Claim is required")
    
    # Search PubMed for relevant papers
    papers = await rag_engine.retriever.search_pubmed(claim, max_results=max_papers)
    
    # Also search Wikipedia for context
    wiki_results = await rag_engine.retriever.search_wikipedia(claim, max_results=5)
    
    # Combine results
    all_results = papers + wiki_results
    
    # Trace origin
    tracer = ScholarlyOriginTracer()
    tracing_result = tracer.trace_origin(claim, all_results)
    
    return tracing_result


@app.post("/scholarly/store")
async def store_knowledge(request: Dict[str, Any]):
    """
    Store traced knowledge for future reference
    
    Request:
    {
        "claim": "...",
        "tracing_result": {...}
    }
    
    Response:
    {
        "knowledge_id": "xxx",
        "stored_at": "2024-..."
    }
    """
    claim = request.get("claim", "")
    tracing_result = request.get("tracing_result", {})
    
    if not claim:
        raise HTTPException(status_code=400, detail="Claim is required")
    
    storage = KnowledgeStorage()
    knowledge_id = storage.store(claim, tracing_result)
    
    return {
        "knowledge_id": knowledge_id,
        "claim": claim,
        "stored_at": datetime.now().isoformat(),
        "message": "知识已存储，可通过 knowledge_id 检索"
    }


@app.get("/scholarly/retrieve/{knowledge_id}")
async def retrieve_knowledge(knowledge_id: str):
    """
    Retrieve stored knowledge by ID
    
    Response:
    {
        "knowledge_id": "xxx",
        "claim": "...",
        "tracing_result": {...},
        "stored_at": "...",
        "access_count": 5
    }
    """
    storage = KnowledgeStorage()
    knowledge = storage.retrieve(knowledge_id)
    
    if not knowledge:
        raise HTTPException(status_code=404, detail="Knowledge not found")
    
    return knowledge


@app.get("/scholarly/search")
async def search_knowledge(query: str):
    """
    Search stored knowledge by keywords
    
    Response:
    {
        "results": [
            {
                "knowledge_id": "xxx",
                "claim": "...",
                "stored_at": "..."
            }
        ]
    }
    """
    storage = KnowledgeStorage()
    results = storage.search_by_claim(query)
    
    return {
        "query": query,
        "results": results,
        "count": len(results)
    }


@app.get("/scholarly/list")
async def list_all_knowledge():
    """
    List all stored knowledge
    
    Response:
    {
        "knowledge_base": [...]
    }
    """
    storage = KnowledgeStorage()
    all_knowledge = storage.list_all()
    
    return {
        "knowledge_base": all_knowledge,
        "total_count": len(all_knowledge)
    }


@app.get("/scholarly/status")
async def scholarly_status():
    """
    Check scholarly tracing service status
    """
    return {
        "service": "Scholarly Origin Tracer",
        "version": "1.0",
        "features": [
            "学术起源追溯",
            "知识存储与检索",
            "研究演进时间线",
            "论文元数据提取"
        ],
        "copyright_policy": "仅提供元数据和摘要片段，不提供全文下载",
        "supported_sources": ["PubMed", "Wikipedia (作为参考)", "官方报告"]
    }


# RAG Document Upload and QA Endpoints
@app.post("/rag/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a document to the RAG system for question answering
    
    Supported formats: .txt, .md, .json
    
    Response:
    {
        "doc_id": "xxx",
        "file_name": "...",
        "content_length": 1000,
        "message": "Document uploaded successfully"
    }
    """
    rag_agent = init_rag_agent()
    try:
        content = await file.read()
        result = rag_agent.upload_document(
            file_name=file.filename,
            content=content,
            metadata={"content_type": file.content_type}
        )
        return result
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "message": "文件上传失败"
        }


@app.post("/rag/documents/batch")
async def upload_multiple_documents(files: List[UploadFile] = File(...)):
    """
    Upload multiple documents at once
    
    Response:
    {
        "success_count": 3,
        "failed_count": 0,
        "results": [...]
    }
    """
    rag_agent = init_rag_agent()
    results = []
    success_count = 0
    failed_count = 0
    
    for file in files:
        try:
            content = await file.read()
            result = rag_agent.upload_document(
                file_name=file.filename,
                content=content,
                metadata={"content_type": file.content_type}
            )
            results.append(result)
            success_count += 1
        except Exception as e:
            results.append({
                "file_name": file.filename,
                "success": False,
                "error": str(e)
            })
            failed_count += 1
    
    return {
        "success_count": success_count,
        "failed_count": failed_count,
        "results": results
    }


@app.delete("/rag/documents/{doc_id}")
async def delete_document(doc_id: str):
    """
    Delete a document from the RAG system
    
    Response:
    {
        "success": true,
        "doc_id": "xxx",
        "message": "Document deleted successfully"
    }
    """
    rag_agent = init_rag_agent()
    return rag_agent.delete_document(doc_id)


@app.get("/rag/documents")
async def list_documents():
    """
    List all uploaded documents
    
    Response:
    {
        "documents": [...],
        "total_count": 5
    }
    """
    rag_agent = init_rag_agent()
    documents = rag_agent.list_documents()
    return {
        "documents": documents,
        "total_count": len(documents)
    }


@app.post("/rag/qa")
async def rag_qa(request: dict):
    """
    Question answering over uploaded documents
    
    Request:
    {
        "query": "维生素C对感冒有什么效果？",
        "top_k": 5
    }
    
    Response:
    {
        "query": "...",
        "answer": "...",
        "context": "...",
        "sources": [...],
        "confidence": 85.5
    }
    """
    rag_agent = init_rag_agent()
    query = request.get("query", "")
    top_k = request.get("top_k", 5)
    
    if not query:
        raise HTTPException(status_code=400, detail="Query is required")
    
    result = await rag_agent.answer(query, top_k=top_k)
    return result


@app.post("/rag/summarize")
async def rag_summarize(request: dict = None):
    """
    Summarize all uploaded documents or specific documents
    
    Request (optional):
    {
        "doc_ids": ["doc1_id", "doc2_id"]
    }
    
    Response:
    {
        "summary": "...",
        "document_count": 3,
        "documents": [...]
    }
    """
    rag_agent = init_rag_agent()
    doc_ids = request.get("doc_ids", None) if request else None
    result = await rag_agent.summarize_documents(doc_ids=doc_ids)
    return result


@app.post("/rag/analyze-hypothesis")
async def rag_analyze_hypothesis(request: dict = None):
    """
    Analyze hypotheses from uploaded experimental data documents
    
    Request (optional):
    {
        "doc_ids": ["doc1_id", "doc2_id"]
    }
    
    Response:
    {
        "analysis": "...",
        "document_count": 3,
        "doc_names": [...],
        "documents": [...]
    }
    """
    rag_agent = init_rag_agent()
    doc_ids = request.get("doc_ids", None) if request else None
    result = await rag_agent.analyze_hypothesis(doc_ids=doc_ids)
    return result


@app.delete("/rag/documents")
async def clear_all_documents():
    """
    Clear all uploaded documents from the RAG system
    
    Response:
    {
        "success": true,
        "message": "All documents cleared successfully"
    }
    """
    rag_agent = init_rag_agent()
    return rag_agent.clear_all_documents()


@app.get("/rag/status")
async def rag_status():
    """
    Check RAG service status
    """
    rag_agent = init_rag_agent()
    documents = rag_agent.list_documents()
    return {
        "service": "RAG Document QA",
        "version": "1.0",
        "documents_count": len(documents),
        "llm_connected": init_deepseek() is not None,
        "supported_formats": ["txt", "md", "json"]
    }


# Paper Summarizer Endpoints
@app.post("/summarize/papers")
async def summarize_papers(request: dict):
    """
    Summarize multiple papers intelligently
    
    Request:
    {
        "papers": [
            {
                "title": "Paper title",
                "abstract": "Abstract text",
                "source": "PubMed",
                "year": "2023"
            }
        ],
        "user_query": "Your question"
    }
    
    Response:
    {
        "success": true,
        "summary": "...",
        "paper_count": 5,
        "all_papers": [...]
    }
    """
    papers = request.get("papers", [])
    user_query = request.get("user_query", "")
    
    if not papers:
        raise HTTPException(status_code=400, detail="No papers provided")
    
    if not user_query:
        raise HTTPException(status_code=400, detail="User query is required")
    
    # Initialize summarizer with DeepSeek client
    ds_client = init_deepseek()
    summarizer = get_paper_summarizer(llm_client=ds_client)
    
    result = await summarizer.summarize(papers, user_query)
    return result


@app.post("/summarize/query")
async def summarize_by_query(request: dict):
    """
    Search papers and summarize them based on user query
    
    Request:
    {
        "query": "Your research question",
        "max_papers": 10
    }
    
    Response:
    {
        "success": true,
        "summary": "...",
        "paper_count": 5,
        "all_papers": [...]
    }
    """
    query = request.get("query", "")
    max_papers = request.get("max_papers", 10)
    
    if not query:
        raise HTTPException(status_code=400, detail="Query is required")
    
    # Analyze query to get search plan
    plan = analyze_query(query)
    
    # Execute search
    search_result = await execute_search(plan, query)
    
    # Extract papers from search result
    papers = []
    
    # Get papers from PubMed
    if "pubmed_results" in search_result:
        for item in search_result["pubmed_results"]:
            papers.append({
                "title": item.get("title", ""),
                "abstract": item.get("abstract", ""),
                "source": "PubMed",
                "year": item.get("year", "")
            })
    
    # Get papers from CNKI (if available)
    if "cnki_results" in search_result:
        for item in search_result["cnki_results"]:
            papers.append({
                "title": item.get("title", ""),
                "abstract": item.get("abstract", "") if item.get("abstract") else item.get("summary", ""),
                "source": "CNKI",
                "year": item.get("year", "")
            })
    
    # Limit papers
    papers = papers[:max_papers]
    
    if not papers:
        return {
            "success": False,
            "error": "未找到相关论文",
            "paper_count": 0,
            "all_papers": []
        }
    
    # Initialize summarizer with DeepSeek client
    ds_client = init_deepseek()
    summarizer = get_paper_summarizer(llm_client=ds_client)
    
    result = await summarizer.summarize(papers, query)
    return result


# Folder Management Endpoints
@app.post("/folders")
async def create_folder_endpoint(request: dict):
    """
    Create a new folder
    
    Request:
    {
        "name": "Folder name"
    }
    
    Response:
    {
        "id": "folder_id",
        "name": "Folder name",
        "created_at": "..."
    }
    """
    name = request.get("name", "").strip()
    
    if not name:
        raise HTTPException(status_code=400, detail="文件夹名称不能为空")
    
    try:
        folder = create_folder(name)
        return folder
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/folders")
async def get_all_folders_endpoint():
    """
    Get all folders for the current user
    
    Response:
    {
        "folders": [...],
        "stats": {...}
    }
    """
    folders = get_all_folders()
    stats = get_folder_stats()
    return {"folders": folders, "stats": stats}


@app.get("/folders/{folder_id}")
async def get_folder_endpoint(folder_id: str):
    """
    Get a specific folder by ID
    
    Response:
    {
        "id": "...",
        "name": "...",
        "session_count": 0
    }
    """
    folder = get_folder(folder_id)
    
    if not folder:
        raise HTTPException(status_code=404, detail="文件夹不存在")
    
    return folder


@app.put("/folders/{folder_id}")
async def update_folder_endpoint(folder_id: str, request: dict):
    """
    Rename a folder
    
    Request:
    {
        "name": "New folder name"
    }
    """
    name = request.get("name", "").strip()
    
    if not name:
        raise HTTPException(status_code=400, detail="文件夹名称不能为空")
    
    try:
        updated = update_folder(folder_id, name)
        
        if not updated:
            raise HTTPException(status_code=404, detail="文件夹不存在")
        
        return updated
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.delete("/folders/{folder_id}")
async def delete_folder_endpoint(folder_id: str):
    """
    Delete a folder (sessions will be moved to "未分类")
    
    Response:
    {
        "success": true,
        "message": "Folder deleted, sessions moved to '未分类'"
    }
    """
    try:
        success = delete_folder(folder_id)
        
        if not success:
            raise HTTPException(status_code=404, detail="文件夹不存在")
        
        return {
            "success": True,
            "message": "文件夹已删除，会话已移至'未分类'"
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/folders/{folder_id}/sessions")
async def get_sessions_in_folder_endpoint(folder_id: str):
    """
    Get all sessions in a folder
    """
    folder = get_folder(folder_id)
    
    if not folder:
        raise HTTPException(status_code=404, detail="文件夹不存在")
    
    sessions = get_sessions_in_folder(folder_id)
    return {
        "folder": folder,
        "sessions": sessions,
        "count": len(sessions)
    }


@app.post("/folders/{folder_id}/export")
async def export_folder_endpoint(folder_id: str):
    """
    Export folder content to Markdown
    
    Response:
    {
        "success": true,
        "content": "Markdown content..."
    }
    """
    try:
        md_content = export_folder_to_markdown(folder_id)
        return {
            "success": True,
            "content": md_content,
            "folder_id": folder_id
        }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/sessions/{session_id}/folder")
async def get_session_folder_endpoint(session_id: str):
    """
    Get the folder a session belongs to
    """
    folder = get_session_folder(session_id)
    
    if not folder:
        # Return default folder if not assigned
        default_id = ensure_default_folder()
        folder = get_folder(default_id)
    
    return folder


@app.post("/sessions/{session_id}/folder/{folder_id}")
async def assign_session_to_folder_endpoint(session_id: str, folder_id: str):
    """
    Assign a session to a folder
    """
    try:
        success = assign_session_to_folder(session_id, folder_id)
        
        if not success:
            raise HTTPException(status_code=404, detail="操作失败")
        
        folder = get_folder(folder_id)
        return {
            "success": True,
            "session_id": session_id,
            "folder": folder
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


# Style Analysis endpoints
class StyleAnalysisRequest(BaseModel):
    description: str


@app.post("/style/analyze")
async def analyze_style_endpoint(request: StyleAnalysisRequest):
    """
    Analyze design style based on description
    """
    try:
        result = await analyze_style(request.description)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class ColorSchemeRequest(BaseModel):
    theme: str = "professional"


@app.post("/style/color-scheme")
async def get_color_scheme_endpoint(request: ColorSchemeRequest):
    """
    Get color scheme recommendation
    """
    try:
        result = await get_color_scheme(request.theme)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class StyleSuggestionRequest(BaseModel):
    context: str


@app.post("/style/suggestion")
async def generate_style_suggestion_endpoint(request: StyleSuggestionRequest):
    """
    Generate style suggestion based on context
    """
    try:
        result = await generate_style_suggestion(request.context)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class TasteProfileRequest(BaseModel):
    preferences: List[str]


@app.post("/style/taste")
async def analyze_taste_profile_endpoint(request: TasteProfileRequest):
    """
    Analyze taste preferences
    """
    try:
        result = await analyze_taste_profile(request.preferences)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ========== Rumor Radar API Endpoints ==========

# Import rumor monitoring services
# Global variables for rumor monitoring
rumor_analyzer = None


def get_rumor_analyzer():
    """Get or initialize rumor analyzer"""
    global rumor_analyzer
    if rumor_analyzer is None:
        ds_client = init_deepseek()
        rumor_analyzer = RumorAnalyzer(ds_client)
    return rumor_analyzer


@app.get("/api/rumor/daily")
async def get_daily_rumors():
    """
    Get today's suspicious rumor candidates
    """
    try:
        candidates = get_daily_rumor_candidates()
        return {
            "success": True,
            "data": candidates,
            "count": len(candidates),
            "last_updated": datetime.utcnow().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class RumorCheckRequest(BaseModel):
    claim: str
    candidate_id: Optional[int] = None


@app.post("/api/rumor/check")
async def check_rumor(request: RumorCheckRequest):
    """
    Check a single rumor claim using multiple sources
    Priority: 1. Fact-check platforms 2. Academic literature 3. News 4. Web search
    """
    if not request.claim:
        raise HTTPException(status_code=400, detail="Claim is required")
    
    try:
        # Initialize multi-source searcher
        llm_client = init_deepseek()
        searcher = MultiSourceSearcher(llm_client)
        
        # Get academic results from existing chat endpoint
        academic_result = await chat({"message": request.claim})
        
        papers = []
        positive_evidence = academic_result.get("正面观点", {}).get("evidence", [])
        negative_evidence = academic_result.get("反面观点/限制条件", {}).get("evidence", [])
        
        for ev in positive_evidence + negative_evidence:
            papers.append({
                "title": ev.get("claim", ""),
                "source": ev.get("type", ""),
                "abstract": ev.get("abstract", ""),
                "strength": ev.get("strength", "")
            })
        
        # Get multi-source results
        all_sources = await searcher.get_consolidated_results(request.claim, papers)
        
        conclusion = academic_result.get("综合结论", "暂无结果")
        confidence = academic_result.get("置信度评估", {}).get("整体可信度", "低")
        
        # Determine support level
        support_level = "neutral"
        if "支持" in conclusion or "正面证据" in conclusion:
            support_level = "supported"
        elif "反对" in conclusion or "反面证据" in conclusion:
            support_level = "opposed"
        
        # Update database if candidate_id provided
        if request.candidate_id:
            update_rumor_check(request.candidate_id, conclusion)
        
        # Add check record
        add_rumor_check(request.claim, conclusion, str(all_sources[:5]))
        
        # Format sources for frontend
        formatted_sources = []
        for source in all_sources:
            formatted_sources.append({
                "title": source.get("title", ""),
                "url": source.get("url", ""),
                "source_type": source.get("source_type", "web"),
                "source_name": source.get("source_name", ""),
                "summary": source.get("summary", "") or source.get("abstract", "") or source.get("claim", ""),
                "priority": source.get("priority", 4)
            })
        
        return {
            "success": True,
            "claim": request.claim,
            "conclusion": conclusion,
            "confidence": confidence,
            "support_level": support_level,
            "sources": formatted_sources,
            "source_count": len(formatted_sources),
            "papers": papers,
            "paper_count": len(papers),
            "positive_evidence": positive_evidence,
            "negative_evidence": negative_evidence,
            "recommendations": academic_result.get("推荐阅读", [])
        }
    except Exception as e:
        logger.error("Error in check_rumor: %s", e)
        # Fallback: return basic response even if multi-source search fails
        try:
            result = await chat({"message": request.claim})
            papers = []
            positive_evidence = result.get("正面观点", {}).get("evidence", [])
            negative_evidence = result.get("反面观点/限制条件", {}).get("evidence", [])
            
            for ev in positive_evidence + negative_evidence:
                papers.append({
                    "title": ev.get("claim", ""),
                    "source": ev.get("type", ""),
                    "abstract": ev.get("abstract", ""),
                    "strength": ev.get("strength", "")
                })
            
            return {
                "success": True,
                "claim": request.claim,
                "conclusion": result.get("综合结论", "暂无结果"),
                "confidence": result.get("置信度评估", {}).get("整体可信度", "低"),
                "support_level": "neutral",
                "sources": [],
                "source_count": 0,
                "papers": papers,
                "paper_count": len(papers)
            }
        except Exception as fallback_e:
            raise HTTPException(status_code=500, detail=str(fallback_e))


class RumorTraceRequest(BaseModel):
    claim: str


@app.post("/api/rumor/trace")
async def trace_rumor(request: RumorTraceRequest):
    """
    Trace the origin of a rumor claim
    """
    if not request.claim:
        raise HTTPException(status_code=400, detail="Claim is required")
    
    try:
        result = await RumorTraceService.trace_origin(request.claim)
        return {
            "success": True,
            "data": result
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/rumor/scan")
async def scan_rumors():
    """
    Manually trigger a rumor scan (admin use)
    """
    try:
        await scan_rumors_task()
        return {
            "success": True,
            "message": "扫描完成"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


async def scan_rumors_task():
    """
    Main rumor scanning task:
    1. Fetch hotspots from multiple platforms
    2. Analyze each claim for suspiciousness
    3. Save suspicious claims to database
    """
    # Fetch hotspots
    hotspots = await HotSpotFetcher.fetch_all_hotspots()
    logger.info("Fetched %d hotspots", len(hotspots))
    
    # Get rumor analyzer
    analyzer = get_rumor_analyzer()
    
    # Analyze each hotspot
    for hotspot in hotspots:
        claim = hotspot.get('title', '')
        source = hotspot.get('source', 'unknown')
        
        if not claim or len(claim) < 5:
            continue
        
        # Analyze suspiciousness
        result = await analyzer.analyze_suspicious(claim)
        
        # Only save if suspicious score > 50%
        if result['is_suspicious']:
            candidate_id = add_rumor_candidate(
                claim=claim,
                source=source,
                suspicious_score=result['suspicious_score'],
                reason=result['reason']
            )
            if candidate_id:
                logger.info("Added suspicious claim: %s... (score: %s)", claim[:30], result['suspicious_score'])
    
    logger.info("Rumor scan completed")


# Database helper functions for rumors
def add_rumor_candidate(claim: str, source: str, suspicious_score: int, reason: str):
    """Add a new rumor candidate to database"""
    conn = get_db()
    cursor = conn.cursor()
    now = datetime.utcnow().isoformat()
    
    cursor.execute("SELECT id FROM rumor_candidates WHERE claim = ?", (claim,))
    if cursor.fetchone():
        conn.close()
        return None
    
    cursor.execute(
        "INSERT INTO rumor_candidates (claim, source, suspicious_score, reason, fetch_time) VALUES (?, ?, ?, ?, ?)",
        (claim, source, suspicious_score, reason, now)
    )
    conn.commit()
    candidate_id = cursor.lastrowid
    conn.close()
    return candidate_id


def get_daily_rumor_candidates(date_str: str = None):
    """Get rumor candidates for today"""
    conn = get_db()
    cursor = conn.cursor()
    
    if not date_str:
        date_str = datetime.utcnow().strftime("%Y-%m-%d")
    
    cursor.execute("""
        SELECT * FROM rumor_candidates 
        WHERE fetch_time LIKE ? 
        ORDER BY suspicious_score DESC
    """, (f"{date_str}%",))
    
    candidates = []
    for row in cursor.fetchall():
        candidates.append({
            'id': row['id'],
            'claim': row['claim'],
            'source': row['source'],
            'suspicious_score': row['suspicious_score'],
            'reason': row['reason'],
            'fetch_time': row['fetch_time'],
            'checked': bool(row['checked']),
            'check_result': row['check_result'],
            'check_time': row['check_time']
        })
    
    conn.close()
    return candidates


def update_rumor_check(candidate_id: int, check_result: str):
    """Update rumor candidate with check result"""
    conn = get_db()
    cursor = conn.cursor()
    now = datetime.utcnow().isoformat()
    
    cursor.execute(
        "UPDATE rumor_candidates SET checked = 1, check_result = ?, check_time = ? WHERE id = ?",
        (check_result, now, candidate_id)
    )
    conn.commit()
    conn.close()
    return cursor.rowcount > 0


def add_rumor_check(claim: str, result: str, evidence: str = None):
    """Add a rumor check record"""
    conn = get_db()
    cursor = conn.cursor()
    now = datetime.utcnow().isoformat()
    
    cursor.execute(
        "INSERT INTO rumor_checks (claim, result, evidence, created_at) VALUES (?, ?, ?, ?)",
        (claim, result, evidence, now)
    )
    conn.commit()
    conn.close()
    return cursor.lastrowid


# ========== Scheduled Task Setup ==========
import schedule
import threading
import time

def scheduled_scan():
    """Scheduled rumor scan - runs every day at 8:00 AM"""
    while True:
        schedule.run_pending()
        time.sleep(60)


# Schedule daily scan at 8:00 AM
schedule.every().day.at("08:00").do(lambda: asyncio.run(scan_rumors_task()))

# Start scheduler thread
scheduler_thread = threading.Thread(target=scheduled_scan, daemon=True)
scheduler_thread.start()


# ─────────────────────────────────────────────────────────────────
#  SciTruth Agent —— 谣言鉴别端点（新架构）
#  使用 sci_truth 包中的四种 Agent 范式
# ─────────────────────────────────────────────────────────────────

from sci_truth.core.llm import get_llm
from sci_truth.agents import SimpleAgent, ReActAgent, ReflectionAgent, PlanSolveAgent
import importlib

from sci_truth.memory import MemoryManager
memory_manager = None

def get_memory_manager():
    """Get or initialize memory manager"""
    global memory_manager
    if memory_manager is None:
        try:
            memory_manager = MemoryManager()
            memory_manager.initialize()
            logger.info("Memory manager initialized successfully")
        except Exception as e:
            logger.error("Memory manager initialization failed: %s", str(e))
            memory_manager = None
    return memory_manager


# Agent 缓存（带版本号，支持热重载后重建）
_agent = None
_agent_type_cache = "react"
_agent_code_version = 0  # 递增以强制重建


def _get_agent(agent_type: str = None):
    """获取 Agent 实例（每次都重建，确保使用最新代码）"""
    global _agent, _agent_type_cache, _agent_code_version
    atype = agent_type or _agent_type_cache

    # 强制重建：确保工具代码是最新版本
    llm = get_llm()
    agent_map = {
        "simple": SimpleAgent(llm=llm),
        "react": ReActAgent(llm=llm),
        "reflection": ReflectionAgent(llm=llm),
        "plan_solve": PlanSolveAgent(llm=llm),
    }
    _agent = agent_map.get(atype)
    _agent_type_cache = atype
    return _agent


@app.post("/agent/verify")
async def agent_verify(request: dict):
    """
    [SciTruth Agent] 谣言鉴别端点（非流式）
    Request:  { "claim": "待核查说法", "agent_type": "react" (可选) }
    Response: VerificationResult JSON
    """
    claim = request.get("claim", "").strip()
    agent_type = request.get("agent_type", "react")
    if not claim:
        raise HTTPException(status_code=400, detail="claim 不能为空")
    try:
        agent = _get_agent(agent_type)
        result = await agent.run(claim)
        return result if isinstance(result, dict) else result
    except Exception as e:
        import traceback
        logger.error("[agent/verify] error: %s", traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/agent/verify/stream")
async def agent_verify_stream(request: dict):
    """
    [SciTruth Agent] 谣言鉴别流式端点（SSE）
    Request:  { "claim": "待核查说法", "agent_type": "react" (可选) }
    Response: text/event-stream，每个事件为 data: <json>\n\n
    """
    claim = request.get("claim", "").strip()
    agent_type = request.get("agent_type", "react")
    if not claim:
        raise HTTPException(status_code=400, detail="claim 不能为空")

    async def event_generator():
        try:
            agent = _get_agent(agent_type)
            async for event in agent.run_stream(claim):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception as e:
            import traceback
            err = {"type": "error", "message": str(e)}
            yield f"data: {json.dumps(err, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Access-Control-Allow-Origin": "*",
        }
    )




# ── 记忆管理 API 端点 ──

@app.get("/api/memory/stats")
async def memory_stats():
    """获取记忆统计信息"""
    mm = get_memory_manager()
    if not mm:
        return {"success": False, "error": "记忆模块未初始化"}
    try:
        stats = mm.get_stats()
        return {"success": True, **stats}
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.get("/api/memory/recent")
async def memory_recent(limit: int = 10):
    """获取最近访问的记忆"""
    mm = get_memory_manager()
    if not mm:
        return {"success": False, "error": "记忆模块未初始化", "entries": []}
    try:
        entries = mm.get_recent(limit)
        return {
            "success": True,
            "entries": [e.to_dict() for e in entries],
            "count": len(entries),
        }
    except Exception as e:
        return {"success": False, "error": str(e), "entries": []}


@app.post("/api/memory/search")
async def memory_search(request: dict):
    """搜索相似记忆"""
    mm = get_memory_manager()
    if not mm:
        return {"success": False, "error": "记忆模块未初始化", "results": []}

    query = request.get("query", "")
    top_k = request.get("top_k", 3)
    threshold = request.get("threshold", 0.55)

    if not query:
        raise HTTPException(status_code=400, detail="query is required")

    try:
        results = mm.retrieve(query, top_k=top_k, similarity_threshold=threshold)
        return {
            "success": True,
            "query": query,
            "results": [r.to_dict() for r in results],
            "count": len(results),
        }
    except Exception as e:
        return {"success": False, "error": str(e), "results": []}


@app.delete("/api/memory/{claim:path}")
async def memory_delete(claim: str):
    """删除指定说法的记忆"""
    mm = get_memory_manager()
    if not mm:
        raise HTTPException(status_code=500, detail="记忆模块未初始化")
    try:
        success = mm.delete(claim)
        if success:
            return {"success": True, "message": f"已删除「{claim[:50]}」的记忆"}
        else:
            raise HTTPException(status_code=404, detail="未找到该说法的记忆")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/memory/clear")
async def memory_clear():
    """清空所有记忆"""
    mm = get_memory_manager()
    if not mm:
        raise HTTPException(status_code=500, detail="记忆模块未初始化")
    try:
        mm.clear_all()
        return {"success": True, "message": "已清空所有记忆"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



if __name__ == "__main__":
    import uvicorn
    # Configure logging
    log_level = get_settings().log_level
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logger.info("SciTruth Agent starting (log_level=%s)", log_level)
    init_db()
    init_folders()
    uvicorn.run(app, host="0.0.0.0", port=8000)