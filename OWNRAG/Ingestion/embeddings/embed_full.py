### create embedding 
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone,ServerlessSpec
from dotenv import load_dotenv
import os
load_dotenv()

class embed:

    def __init__(self,embed_dim):
        self.embed_dim=embed_dim
        self.model = SentenceTransformer(
            "google/embeddinggemma-300m",
            truncate_dim=embed_dim,
            similarity_fn_name="cosine",
        )
        pinecone_api_key = os.getenv("PINECONE_API_KEY")
        self.pc=Pinecone(api_key=pinecone_api_key)
        

    def create_embeddings(self,values:list[dict])->list[dict]:
        #document_texts = [document["text"] for document in values]
        document_texts=[f"{value['question']}\n{value['text']}" for value in values ]
        #as the maximum input context length is 2048 this should be handled at the chunk level only
        embeddings=self.model.encode_document(
            inputs=document_texts,
            batch_size=4,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        vectors=[]
        for value,embedding in zip(values,embeddings):
            #lenght of embedding should be equal to the truncate_dim or embedding diemension
            metadata = {
                key: value1
                for key, value1 in value.items()
                if key not in {"id"}
            }

            vectors.append({
                "id":f"{value['id']}",#id's can't be integers so we chnaged them into string
                "values":embedding.tolist(),
                "metadata":metadata
            })


        return vectors

    ### loding into Vector DB

    def create_connection(self,name:str):
        # pinecone_api_key = os.getenv("PINECONE_API_KEY")
        # pc=Pinecone(api_key=pinecone_api_key)
        pc=self.pc
        Index_name=name
        #creating the index
        if not pc.has_index(Index_name):
            pc.create_index(
                name=Index_name,
                dimension=self.embed_dim,
                vector_type="dense",
                metric="cosine",
                spec=ServerlessSpec(
                    cloud="aws",
                    region="us-east-1"
                )
            )

        index_description = pc.indexes.describe(Index_name)
        print("Name:", index_description.name)
        print("Dimension:", index_description.dimension)
        print("Metric:", index_description.metric)
        print("Ready:", index_description.status.ready)

        if index_description.dimension != self.embed_dim:
            raise ValueError(
                f"Index dimension is {index_description.dimension}, "
                f"but the model produces {self.embed_dim} dimensions."
        )
        index=pc.index(name=Index_name)
        return index


    def load_embeddings(self,values,name:str,namespace:str):
        index=self.create_connection(name)
        print("connection established and new DB created")
        vectors=self.create_embeddings(values)
        print("embeddings are ready for load ")
        print(len(vectors))
        upsert_response=index.upsert(
            namespace=namespace,
            vectors=vectors
        )
        
        stats = index.describe_index_stats()
        print(stats)