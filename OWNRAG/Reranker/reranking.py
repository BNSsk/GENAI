from transformers import AutoModel
from pathlib import Path

class Rerank_class:
    def __init__(self):
        project_root = Path(__file__).resolve().parents[1]
        model_path = project_root / "jina-reranker-v3.5"
        self.model = AutoModel.from_pretrained(
            #'jina-reranker-v3.5',
            str(model_path),
            dtype="auto",
            trust_remote_code=True,
        )

    def rerank_func(self,query:str,documents:list[str]):
        # return documents
        model=self.model
        results = model.rerank(query, documents,top_n=5)
        return results
