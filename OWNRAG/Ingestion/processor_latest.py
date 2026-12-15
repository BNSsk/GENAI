from Ingestion.Reader.pdf import pdf_read
from Ingestion.chunking.Chunker_latest import Chunker
from Ingestion.embeddings.embed_full_latest import embed


data_file_directory='data'
data_file_name='Guide00009.pdf'
data_file_path=data_file_directory+'/'+data_file_name
print(data_file_path)


values=pdf_read(data_file_path)
print("pdf read completed")
chunky=Chunker()
vectors=chunky.chunking(values)
# for val in vectors:
#     print(val["chunk_index"])
print("chunking created")
print(len(vectors))
embed_val=embed(embed_dim=256)
embed_val.load_embeddings(name="rag03",namespace="bns",values=vectors)