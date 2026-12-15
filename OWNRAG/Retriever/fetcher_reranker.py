from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
from dotenv import load_dotenv
from Reranker.reranking import Rerank_class
import os
load_dotenv()
import json
from typing import Any

class fetcher:
    def __init__(self,embed_dim,Index_name,namespace):
        print("connection started")
        self.embed_dim=embed_dim
        self.model = SentenceTransformer(
            "google/embeddinggemma-300m",
            truncate_dim=embed_dim,
            similarity_fn_name="cosine",
        )

        pinecone_api_key = os.getenv("PINECONE_API_KEY")
        self.pc=Pinecone(api_key=pinecone_api_key)
        print("connection established")
        if not self.pc.has_index(Index_name):
            print("no Index has been created with this name")
            return
        self.index=self.pc.index(name=Index_name)
        self.namespace=namespace
        self.topk=20

    def retrieve(self,query:str,metadata_filter=None):
        self.query=query
        embedding=self.model.encode_query(
            inputs=query,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        print("embedding of query is completed")

        response=self.index.query(
            namespace=self.namespace,
            vector=embedding.tolist(),
            top_k=self.topk,    
            include_metadata=True,
            filter=metadata_filter
        )
        results=[]
        for match in response.matches:
            metadata = match.metadata or {}

            results.append(
                {
                    "id": match.id,
                    "score": float(match.score),
                    "question": metadata.get("question"),
                    "text": metadata.get("text"),
                    "document_id": metadata.get("document_id"),
                    "chunk_index": metadata.get("chunk_index"),
                    "total_chunks": metadata.get("total_chunks"),
                }
            )

        # return results
        return self.reranker(query,results)


        # with open("search_results.json", "w", encoding="utf-8") as file:
        #     json.dump(
        #         results,
        #         file,
        #         indent=4,
        #         ensure_ascii=False,
        #     )

    def reranker(self,query:str,results:list[dict[str:Any]]):
        self.query=query
        documents=[]
        for res in results:
            total_str=res['question']+'  '+res['text']
            documents.append(total_str)
        rerank_obj=Rerank_class()
        results_rank=rerank_obj.rerank_func(self.query,documents)
        return results_rank



fetch=fetcher(embed_dim=256,Index_name="rag02",namespace="bns")
results=fetch.retrieve("The outgoing inventory transaction could not be costed because a perpetual average cost was not found")
with open("reranked_results3.txt", "w", encoding="utf-8") as file:
    for result in results:
        for key, value in result.items():
            file.write(f"{key}: {value}")
            file.write("------------\n")
        # file.write(f"Text: {result.get('document')}\n")
        # file.write(f"Score: {result.get('relevance_score')}\n")
        # file.write("-" * 50 + "\n")

# # command to run this file is python -m Retriever.fetcher_reranker




# with open("search_results01.json", "w", encoding="utf-8") as file:
#     json.dump(
#         results,
#         file,
#         indent=4,
#         ensure_ascii=False,
#     )



## ADD RERANKER -- done


## jina reranker is different from other reranker check the difference and note it down
## how to add query in metadata
## HOW TO ORDER THE CHUNKS IN LARGE SCALE??