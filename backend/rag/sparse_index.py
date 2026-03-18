from typing import List, Dict
import os
import re

from rank_bm25 import BM25Okapi

try:
    from elasticsearch import Elasticsearch
except Exception:
    Elasticsearch = None


class SparseIndex:
    """稀疏检索索引。

    优先使用 ElasticSearch（若配置了 ES_HOST/ES_INDEX 且安装了 elasticsearch 客户端），
    否则退回到本地 BM25 索引。
    """

    def __init__(self, docs: List[Dict]):
        # docs 与 VectorStore.docs 对齐，用于做 BM25 视图或 ES 索引
        self.docs = docs

        # 尝试初始化 ES 客户端
        self._use_es = False
        self._es = None
        self._es_index = None

        es_host = os.getenv("ES_HOST")
        es_index = os.getenv("ES_INDEX")

        if es_host and es_index and Elasticsearch is not None:
            try:
                self._es = Elasticsearch(es_host)
                self._es_index = es_index
                # 简单探活（不会抛异常时才认为可用）
                if self._es.ping():
                    self._use_es = True
                    print(f"稀疏检索将使用 ElasticSearch: host={es_host}, index={es_index}")
            except Exception as e:
                print(f"初始化 ElasticSearch 失败，将退回本地 BM25: {e}")
                self._use_es = False

        # 若未启用 ES，则构建本地 BM25
        self.corpus = [self._tokenize(d.get("text", "")) for d in docs]
        self.bm25 = BM25Okapi(self.corpus) if self.corpus else None

    def _tokenize(self, text: str):
        # 简单英文/数字 token 化，后续可以接入更好的中文分词
        return re.findall(r"\w+", (text or "").lower())

    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        # 优先走 ElasticSearch
        if self._use_es and self._es is not None and self._es_index:
            try:
                body = {
                    "query": {
                        "multi_match": {
                            "query": query,
                            "fields": ["text", "name"],
                            "type": "best_fields",
                        }
                    },
                    "size": top_k,
                }
                resp = self._es.search(index=self._es_index, body=body)
                hits = resp.get("hits", {}).get("hits", [])
                results: List[Dict] = []
                for h in hits:
                    src = h.get("_source", {}) or {}
                    d = dict(src)
                    d.setdefault("name", src.get("name", ""))
                    d.setdefault("text", src.get("text", ""))
                    d["bm25_score"] = float(h.get("_score", 0.0))
                    results.append(d)
                return results
            except Exception as e:
                print(f"ElasticSearch 检索失败，将退回本地 BM25: {e}")

        # 本地 BM25 兜底
        if not self.docs or self.bm25 is None:
            return []

        tokens = self._tokenize(query)
        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)
        idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        results: List[Dict] = []
        for i in idx:
            d = dict(self.docs[i])
            d["bm25_score"] = float(scores[i])
            results.append(d)
        return results

