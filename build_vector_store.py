# build_vector_store.py
import os
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
from backend.rag.vector_store import VectorStore
from backend.rag.chunking import chunk_text

if __name__ == "__main__":
    # 设置镜像
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    os.environ["HF_HOME"] = os.path.abspath("models")

    print("正在加载 embedding 模型...")
    model_name = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-large-zh")
    model = SentenceTransformer(model_name)
    print(f"embedding 模型: {model_name}")

    vs = VectorStore()
    data_dir = os.getenv("DATA_DIR", "data")
    data_jsonl = os.getenv("DATA_JSONL", "")

    if data_jsonl:
        jsonl_path = Path(data_jsonl)
        print(f"正在处理 JSONL：{jsonl_path} ...")
        if not jsonl_path.exists():
            raise FileNotFoundError(f"JSONL 文件不存在: {jsonl_path}")

        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                doc_name = rec.get("name", "unknown")
                text = rec.get("text", "")
                source = rec.get("source", "")
                if not text.strip():
                    continue

                chunks = chunk_text(text, target_chars=900, overlap_chars=200, min_chars=200)
                for c in chunks:
                    name = f"{doc_name}#chunk{c.chunk_id}"
                    vs.add(name, c.text, model)
                    vs.docs[-1].update(
                        {
                            "source": source or str(doc_name),
                            "chunk_id": c.chunk_id,
                            "start_char": c.start_char,
                            "end_char": c.end_char,
                            "paragraph_id": c.paragraph_id,
                        }
                    )
        print(f"已处理 JSONL：{jsonl_path}")
    else:
        print(f"正在处理文档目录：{data_dir} ...")

        for f in os.listdir(data_dir):
            if f.endswith(".txt"):
                path = os.path.join(data_dir, f)
                with open(path, "r", encoding="utf-8") as file:
                    text = file.read()
                chunks = chunk_text(text, target_chars=900, overlap_chars=200, min_chars=200)
                if not chunks:
                    print(f"   跳过空文档：{f}")
                    continue

                for c in chunks:
                    name = f"{f}#chunk{c.chunk_id}"
                    vs.add(name, c.text, model)
                    # 给 docs 附加可追溯元信息（前端不会用到，但后续评估/溯源很有价值）
                    vs.docs[-1].update(
                        {
                            "source": f,
                            "chunk_id": c.chunk_id,
                            "start_char": c.start_char,
                            "end_char": c.end_char,
                            "paragraph_id": c.paragraph_id,
                        }
                    )

                print(f"   已处理文档：{f}（chunks={len(chunks)}）")

    # 构建 FAISS IVF 索引（为 10 万级向量做准备）
    try:
        vs.build_faiss(nlist=100)
    except Exception as e:
        print(f"构建 FAISS 索引失败，将退回纯向量检索: {e}")

    vs.save("vector_store.pkl")
    print("向量库生成完成，文件名：vector_store.pkl")