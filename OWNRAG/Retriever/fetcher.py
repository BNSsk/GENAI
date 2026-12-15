from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
from dotenv import load_dotenv
import os
load_dotenv()
import json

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

        embedding=self.model.encode_query(
            inputs=query,
            normalize_embeddings=True,
            show_progress_bar=True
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
                    "chunk_text": metadata.get("text"),
                    "document_id": metadata.get("document_id"),
                    "chunk_index": metadata.get("chunk_index"),
                    "total_chunks": metadata.get("total_chunks"),
                }
            )
        return results
        # with open("search_results.json", "w", encoding="utf-8") as file:
        #     json.dump(
        #         results,
        #         file,
        #         indent=4,
        #         ensure_ascii=False,
        #     )



# fetch=fetcher(embed_dim=256,Index_name="rag02",namespace="bns")
# lis=fetch.retrieve("The outgoing inventory transaction could not be costed because a perpetual average cost was not found")
# for li in lis:
#     print(li)


## ADD RERANKER
## HOW TO ORDER THE CHUNKS IN LARGE SCALE??