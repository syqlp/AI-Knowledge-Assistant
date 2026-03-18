# backend/rag/vector_store.py
import pickle
import os
from typing import List, Dict

import numpy as np

try:
    import faiss  # type: ignore
except Exception:
    faiss = None


class VectorStore:
    def __init__(self, docs: List[Dict] = None, vectors: List = None):
        self.docs = docs or []
        self.vectors = vectors or []
        self._model = None
        self._faiss_index = None
        self._dim = None
    
    def __getstate__(self):
        """序列化时调用"""
        vectors_list = []
        for vec in self.vectors:
            if hasattr(vec, 'tolist'):
                vectors_list.append(vec.tolist())
            else:
                vectors_list.append(vec)
        
        return {
            'docs': self.docs,
            'vectors': vectors_list,
        }
    
    def __setstate__(self, state):
        """反序列化时调用"""
        self.docs = state['docs']
        self.vectors = state['vectors']
        self._model = None
        self._faiss_index = None
        self._dim = len(self.vectors[0]) if self.vectors else None
    
    def add(self, name: str, text: str, model):
        """添加文档和向量"""
        emb = model.encode(text)
        emb = self._to_numpy(emb).astype(np.float32)
        if self._dim is None:
            self._dim = emb.shape[0]
        self.vectors.append(emb.tolist())
        self.docs.append({"name": name, "text": text})
        self._faiss_index = None  # 新增向量后需要重建索引
    
    def save(self, path: str = "vector_store.pkl"):
        """保存向量库"""
        with open(path, "wb") as f:
            pickle.dump(self, f)
        # Windows 控制台可能是 GBK，避免 emoji 导致 UnicodeEncodeError
        print(f"向量库已保存到 {path}")
    
    @classmethod
    def load(cls, path: str = "vector_store.pkl"):
        """从文件加载向量库"""
        with open(path, "rb") as f:
            obj = pickle.load(f)
        return obj
    
    def lazy_load_model(self, model_name: str = 'BAAI/bge-large-zh'):
        """延迟加载模型"""
        if self._model is None:
            print("🔹 首次使用，加载embedding模型...")
            
            # 强制设置镜像（在导入前设置）
            os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
            print(f"🌐 强制使用镜像: {os.environ['HF_ENDPOINT']}")
            
            # 现在导入并加载模型
            from sentence_transformers import SentenceTransformer
            resolved_model_name = os.getenv("EMBEDDING_MODEL_NAME", model_name)
            self._model = SentenceTransformer(resolved_model_name)
            print("✅ 模型加载完成")
        return self._model
    
    def _to_numpy(self, vec):
        """转换为numpy数组"""
        if isinstance(vec, list):
            return np.array(vec)
        return vec

    # --------- FAISS 相关工具方法 ----------

    def _build_faiss_ivf_index(self, nlist: int = 100) -> None:
        """构建或重建 IVF 索引（适合 10 万级向量的近似检索）。"""
        if faiss is None:
            self._faiss_index = None
            return

        if not self.vectors:
            self._faiss_index = None
            return

        xb = np.array([self._to_numpy(v) for v in self.vectors], dtype=np.float32)
        dim = xb.shape[1]
        self._dim = dim

        nlist = min(nlist, xb.shape[0])
        if nlist <= 1:
            # 向量太少时退化为 Flat
            self._faiss_index = faiss.IndexFlatIP(dim)
            faiss.normalize_L2(xb)
            self._faiss_index.add(xb)
            return

        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)

        # 先归一化，使 inner product 等价于 cosine
        faiss.normalize_L2(xb)
        index.train(xb)
        index.add(xb)

        # 设置检索时探测的簇数，权衡速度和精度
        index.nprobe = max(1, min(nlist // 8, 16))
        self._faiss_index = index

    def build_faiss(self, nlist: int = 100) -> None:
        """对外暴露的构建接口，可在离线脚本中调用。"""
        self._build_faiss_ivf_index(nlist=nlist)
        if self._faiss_index is not None:
            print(f"FAISS IVF 索引已构建：向量数={len(self.vectors)}, nlist={getattr(self._faiss_index, 'nlist', 1)}")

    def search(self, query: str, top_k: int = 3):
        """搜索相似文档。

        优先使用 FAISS IVF 索引（如已构建且 faiss 可用），否则回退到简单余弦。
        """
        model = self.lazy_load_model()
        q = self._to_numpy(model.encode(query)).astype(np.float32)
        q_vec = q.flatten()
        dim = q_vec.shape[0]

        # 若存在 FAISS 索引，优先走 IVF
        if self._faiss_index is not None and faiss is not None and self._dim == dim:
            qn = q_vec.astype(np.float32).reshape(1, -1)
            faiss.normalize_L2(qn)
            scores, idx = self._faiss_index.search(qn, top_k)
            results = []
            for j, i in enumerate(idx[0]):
                if i < 0 or i >= len(self.docs):
                    continue
                results.append({
                    "name": self.docs[i]["name"],
                    "text": self.docs[i]["text"],
                    "score": float(scores[0][j]),
                    **({k: v for k, v in self.docs[i].items() if k not in {"name", "text"}}),
                })
            return results

        # 回退：简单余弦，相同维度才参与计算
        norm_q = float(np.linalg.norm(q_vec)) or 1.0

        scores = []
        valid_indices = []
        for i, doc_vec in enumerate(self.vectors):
            dv = self._to_numpy(doc_vec).astype(np.float32).flatten()
            if dv.shape[0] != dim:
                continue
            norm_doc = float(np.linalg.norm(dv)) or 1.0
            score = float(np.dot(q_vec, dv) / (norm_q * norm_doc))
            scores.append(score)
            valid_indices.append(i)

        if not scores:
            return []

        idx_local = np.argsort(scores)[::-1][:top_k]
        results = []
        for li in idx_local:
            i = valid_indices[li]
            results.append({
                "name": self.docs[i]["name"],
                "text": self.docs[i]["text"],
                "score": float(scores[li]),
                **({k: v for k, v in self.docs[i].items() if k not in {"name", "text"}}),
            })
        return results
    
    def get_stats(self):
        """获取统计信息"""
        return {
            "total_docs": len(self.docs),
            "vector_dim": len(self.vectors[0]) if self.vectors else 0,
            "model_loaded": self._model is not None
        }
    