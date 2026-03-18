# api/rag_routes.py
from fastapi import APIRouter
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import sys
import os
import json
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.rag.rag_pipeline import RAGPipeline
from backend.rag.cache import get_redis_client, make_cache_key
from backend.rag.metrics import rag_requests_total, rag_request_duration_seconds

router = APIRouter(prefix="/rag", tags=["RAG"])

# 全局 RAG 实例（将在主应用中初始化）
rag_pipeline = None

def init_rag_pipeline():
    """初始化 RAG 管道的函数"""
    global rag_pipeline
    if rag_pipeline is None:
        try:
            print("📚 初始化 RAG 管道...")
            rag_pipeline = RAGPipeline()
            print("✅ RAG 管道初始化成功")
        except Exception as e:
            print(f"❌ RAG 初始化失败: {e}")
    return rag_pipeline

class RAGRequest(BaseModel):
    query: str
    model_type: str = "mock"
    api_key: Optional[str] = None
    top_k: int = 3

class RAGResponse(BaseModel):
    success: bool
    answer: str
    docs: List[Dict]
    model: str
    time: float
    error: Optional[str] = None

@router.post("/query", response_model=RAGResponse)
async def rag_query(request: RAGRequest):
    """完整 RAG 查询"""
    start_time = time.time()
    cached_flag = "false"
    cache_enabled = os.getenv("ENABLE_REDIS_CACHE", "true").lower() != "false"
    cache_ttl = int(os.getenv("REDIS_CACHE_TTL", "600"))
    cache_key = None
    if cache_enabled:
        try:
            cache_payload = {
                "query": request.query,
                "model_type": request.model_type,
                "top_k": request.top_k,
            }
            cache_key = make_cache_key("rag", cache_payload)
            redis_client = get_redis_client()
            cached = redis_client.get(cache_key)
            if cached:
                print(f"命中 Redis 缓存: {cache_key}")
                cached_flag = "true"
                result = json.loads(cached)
                elapsed = time.time() - start_time
                rag_requests_total.labels(status="success", cached=cached_flag).inc()
                rag_request_duration_seconds.observe(elapsed)
                return result
        except Exception as e:
            print(f"Redis 缓存读取失败: {e}")

    # 每次查询时确保 RAG 已初始化
    rag = init_rag_pipeline()
    
    if rag is None:
        return RAGResponse(
            success=False,
            answer="RAG 系统初始化失败",
            docs=[],
            model=request.model_type,
            time=0,
            error="RAG 系统未初始化"
        )
    
    try:
        result = rag.query(
            question=request.query,
            model_type=request.model_type,
            api_key=request.api_key,
            top_k=request.top_k
        )

        # 写入缓存（只缓存成功结果）
        if cache_enabled and cache_key and result.get("success"):
            try:
                redis_client = get_redis_client()
                redis_client.setex(cache_key, cache_ttl, json.dumps(result, ensure_ascii=False))
                print(f"写入 Redis 缓存: {cache_key}, TTL={cache_ttl}s")
            except Exception as e:
                print(f"Redis 缓存写入失败: {e}")

        elapsed = time.time() - start_time
        status_label = "success" if result.get("success") else "error"
        rag_requests_total.labels(status=status_label, cached=cached_flag).inc()
        rag_request_duration_seconds.observe(elapsed)
        return result
    except Exception as e:
        elapsed = time.time() - start_time
        rag_requests_total.labels(status="error", cached=cached_flag).inc()
        rag_request_duration_seconds.observe(elapsed)
        return RAGResponse(
            success=False,
            answer=str(e),
            docs=[],
            model=request.model_type,
            time=0,
            error=str(e)
        )

@router.get("/status")
async def rag_status():
    """RAG 系统状态"""
    rag = init_rag_pipeline()
    if rag:
        return {
            "initialized": True,
            "documents_count": len(rag.vector_store.docs),
            "model_loaded": rag.vector_store._model is not None
        }
    else:
        return {
            "initialized": False,
            "documents_count": 0,
            "model_loaded": False
        }