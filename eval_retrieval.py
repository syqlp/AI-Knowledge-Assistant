import json
import os
from typing import List, Dict, Set

from backend.rag.rag_pipeline import RAGPipeline


def load_eval_file(path: str) -> List[Dict]:
    """读取 JSONL 评估文件，每行一个样本。"""
    samples: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            samples.append(json.loads(line))
    return samples

def compute_recall_at_k(rag: RAGPipeline, samples: List[Dict], k: int = 3) -> float:
    """根据标注的 relevant_sources 计算 Recall@K（评估最终检索结果，已包含精排）。"""
    if not samples:
        return 0.0

    hits = 0
    total = 0

    for sample in samples:
        query = sample.get("query", "").strip()
        relevant: Set[str] = set(sample.get("relevant_sources", []))
        if not query or not relevant:
            continue

        docs = rag.retrieve(query, top_k=k)
        retrieved_sources = {
            (d.get("source") or d.get("name", "").split("#", 1)[0])
            for d in docs
        }

        if retrieved_sources & relevant:
            hits += 1
        total += 1

    if total == 0:
        return 0.0
    return hits / total


def main():
    project_root = os.path.dirname(os.path.abspath(__file__))
    eval_path = os.path.join(project_root, "eval_retrieval.jsonl")

    if not os.path.exists(eval_path):
        print(f"评估文件不存在: {eval_path}")
        print("请创建 eval_retrieval.jsonl，每行形如：")
        print('{"query": "试用期多长？", "relevant_sources": ["corp_01_员工手册.txt"]}')
        return

    print("初始化 RAG 管道（用于评估检索+精排）...")
    rag = RAGPipeline()

    print(f"加载评估数据: {eval_path}")
    samples = load_eval_file(eval_path)
    print(f"样本数量: {len(samples)}")

    for k in (1, 3, 5):
        recall = compute_recall_at_k(rag, samples, k=k)
        print(f"Recall@{k}: {recall:.2%}")


if __name__ == "__main__":
    main()

