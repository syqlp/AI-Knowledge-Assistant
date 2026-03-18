#把文本转换成向量
from sentence_transformers import SentenceTransformer

class EmbeddingModel:
    def __init__(self, model_name="shibing624/text2vec-base-chinese"):
        self.model = SentenceTransformer(model_name)

    def encode(self, texts):
        return self.model.encode(texts)