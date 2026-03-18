# backend/rag/rag_pipeline.py
from backend.rag.vector_store import VectorStore
from backend.rag.sparse_index import SparseIndex
import requests
import json
from typing import List, Dict, Any, Optional
import time
import os
from pathlib import Path

class RAGPipeline:
    """RAG 完整流程：检索 + 生成"""
    
    def __init__(self, vector_store_path: str = "vector_store.pkl"):
        print("初始化 RAG 管道...")
        
        # 只加载向量库，不加载模型
        project_root = Path(__file__).resolve().parents[2]
        default_path = project_root / "vector_store.pkl"
        resolved_path = Path(os.getenv("VECTOR_STORE_PATH", vector_store_path))
        if not resolved_path.is_absolute() and str(resolved_path) == vector_store_path:
            resolved_path = default_path
        self.vector_store = VectorStore.load(str(resolved_path))
        self._reranker = None
        self.sparse_index = SparseIndex(self.vector_store.docs)
        
        # 重要：不在这里加载 embedding 模型，让 vector_store 的延迟加载机制处理
        print(f"RAG 管道初始化完成，共 {len(self.vector_store.docs)} 个文档")
        print("Embedding 模型将在首次检索时自动加载（使用已配置的镜像）")

    def _lazy_load_reranker(self, model_name: str = "BAAI/bge-reranker-large"):
        """延迟加载 Cross-Encoder 精排模型。"""
        if self._reranker is None:
            print("首次使用，加载精排模型...")
            os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
            from sentence_transformers import CrossEncoder
            resolved = os.getenv("RERANKER_MODEL_NAME", model_name)
            self._reranker = CrossEncoder(resolved)
            print(f"精排模型加载完成: {resolved}")
        return self._reranker

    def retrieve(self, question: str, top_k: int = 3) -> List[Dict]:
        """步骤1：检索相关文档（向量 + BM25 混合召回，再可选精排）"""
        print("检索相关文档...")

        # 1) 稠密召回（向量）
        dense_k = max(top_k * 4, 20)
        dense_docs = self.vector_store.search(question, top_k=dense_k)

        # 2) 稀疏召回（BM25）
        sparse_k = max(top_k * 4, 20)
        sparse_docs = self.sparse_index.search(question, top_k=sparse_k)

        if not dense_docs and not sparse_docs:
            return []

        def key_fn(d: Dict) -> str:
            return d.get("source") or d.get("name", "")

        dense_map = {key_fn(d): d for d in dense_docs}
        sparse_map = {key_fn(d): d for d in sparse_docs}
        all_keys = set(dense_map.keys()) | set(sparse_map.keys())

        alpha = float(os.getenv("HYBRID_ALPHA", "0.6"))  # 稠密检索权重

        fused: List[Dict] = []
        for k_ in all_keys:
            d_dense = dense_map.get(k_)
            d_sparse = sparse_map.get(k_)
            dense_score = (d_dense or {}).get("score", 0.0)
            sparse_score = (d_sparse or {}).get("bm25_score", 0.0)

            base = dict(d_dense or d_sparse or {})
            base["dense_score"] = float(dense_score)
            base["bm25_score"] = float(sparse_score)
            base["hybrid_score"] = float(alpha * dense_score + (1 - alpha) * sparse_score)
            fused.append(base)

        if not fused:
            return []

        fused.sort(key=lambda d: d["hybrid_score"], reverse=True)
        candidates = fused[: max(top_k * 2, 10)]

        # 可通过环境变量关闭精排：ENABLE_RERANK=false
        enable_rerank = os.getenv("ENABLE_RERANK", "true").lower() != "false"
        if not enable_rerank:
            return candidates[:top_k]

        # 3) 使用 Cross-Encoder 对候选进行精排
        reranker = self._lazy_load_reranker()
        pairs = [(question, doc["text"]) for doc in candidates]
        scores = reranker.predict(pairs)

        for doc, s in zip(candidates, scores):
            doc["rerank_score"] = float(s)

        candidates.sort(key=lambda d: d["rerank_score"], reverse=True)
        return candidates[:top_k]
    
    def build_prompt(self, question: str, contexts: List[Dict]) -> str:
        """步骤2：构建提示词"""
        
        # 格式化上下文
        context_text = "\n\n".join([
            f"【文档{i+1}】{doc['text']}" 
            for i, doc in enumerate(contexts)
        ])
        
        # 构建完整的 prompt
        prompt = f"""你是一个专业的企业知识库助手。请基于以下提供的文档内容，准确、专业地回答问题。

【已知信息】
{context_text}

【用户问题】
{question}

【回答要求】
1. 只使用提供的文档内容回答，不要编造信息
2. 如果文档中没有相关信息，请明确说明"文档库中没有找到相关信息"
3. 回答要简洁、专业、有条理
4. 可以引用文档编号

【回答】"""
        
        return prompt
    
    def call_llm(self, prompt: str, model_type: str = "mock", api_key: str = None, temperature: float = 0.7) -> Dict:
        """步骤3：调用大语言模型"""
        # 从环境变量读取 API Key（如果没传）
        if not api_key:
            from dotenv import load_dotenv
            import os
            load_dotenv()
            api_key = os.getenv("DEEPSEEK_API_KEY")
        
        if model_type == "mock":
            # 模拟模式
            return {
                "success": True,
                "answer": f"【模拟回答】\n\n这是基于检索到的文档生成的模拟回答。",
                "model": "mock"
            }
        
        elif model_type == "deepseek" or model_type == "deepseek-chat":
            # DeepSeek API
            if not api_key:
                return {
                    "success": False,
                    "answer": "请提供 DeepSeek API Key（可在 .env 文件中设置）",
                    "model": "deepseek"
                }
            
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            }
            
            # 从环境变量读取模型名称
            model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
            if model is None: # 添加安全检查
                model = "deepseek-chat"
            data = {
                "model": model,
                "messages": [
                    {"role": "system", "content": "你是一个专业的企业知识库助手，请基于提供的文档信息回答问题。"},
                    {"role": "user", "content": prompt}
                ],
                "temperature": temperature,
                "stream": False
            }
            
            try:
                response = requests.post(
                    "https://api.deepseek.com/v1/chat/completions",
                    headers=headers,
                    json=data,
                    timeout=30
                )
                
                if response.status_code == 200:
                    result = response.json()
                    answer = result["choices"][0]["message"]["content"]
                    return {
                        "success": True,
                        "answer": answer,
                        "model": "deepseek",
                        "usage": result.get("usage", {})
                    }
                else:
                    error_msg = response.json().get("error", {}).get("message", "未知错误")
                    return {
                        "success": False,
                        "answer": f"API错误: {error_msg}",
                        "model": "deepseek"
                    }
            except Exception as e:
                return {
                    "success": False,
                    "answer": f"请求失败: {str(e)}",
                    "model": "deepseek"
                }
    
    def query(self, question: str, model_type: str = "mock", api_key: str = None, top_k: int = 3, temperature: float = 0.7) -> Dict:
        """完整 RAG 查询流程"""
        
        start_time = time.time()
        
        try:
            # 1. 检索相关文档
            retrieved_docs = self.retrieve(question, top_k)
            
            if not retrieved_docs:
                return {
                    "success": False,
                    "answer": "没有找到相关文档",
                    "docs": [],
                    "time": round(time.time() - start_time, 2)
                }
            
            # 2. 构建 prompt
            prompt = self.build_prompt(question, retrieved_docs)
            
            # 3. 调用 LLM（传入 temperature）
            llm_result = self.call_llm(prompt, model_type, api_key, temperature)
            
            elapsed_time = time.time() - start_time
            
            # 4. 返回完整结果
            return {
                "success": llm_result["success"],
                "answer": llm_result["answer"],
                "docs": retrieved_docs,
                "model": llm_result["model"],
                "time": round(elapsed_time, 2),
                "usage": llm_result.get("usage")
            }
            
        except Exception as e:
            return {
                "success": False,
                "answer": f"处理失败: {str(e)}",
                "docs": [],
                "model": model_type,
                "time": round(time.time() - start_time, 2)
            }

# 测试代码
if __name__ == "__main__":
    print("="*50)
    print("🧪 测试 RAG 管道")
    print("="*50)
    
    # 初始化 RAG
    rag = RAGPipeline()
    
    # 测试问题
    test_question = "考勤制度"
    print(f"\n❓ 测试问题: {test_question}")
    
    # 执行查询
    result = rag.query(test_question, model_type="mock")
    
    print(f"\n📚 检索到 {len(result['docs'])} 个文档:")
    for i, doc in enumerate(result['docs'], 1):
        print(f"   {i}. {doc['name']} (相似度: {doc['score']:.2%})")
    
    print(f"\n💡 回答:")
    print(result['answer'])
    print(f"\n⏱️ 耗时: {result['time']}秒")