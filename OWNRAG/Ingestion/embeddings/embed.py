from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "google/embeddinggemma-300m",
    truncate_dim=256,
    similarity_fn_name="dot",
)

# document_embeddings=model.encode(chunk_size=200)
doc1=model.encode_document("sai krishna",normalize_embeddings=True)
doc2=model.encode_query("sai krishna",normalize_embeddings=True)
# print(doc1)
# print(doc2)
scores = model.similarity(
    doc1,
    doc2,
)
print(scores)
document1=model.encode("sai krishna",normalize_embeddings=True)
document2=model.encode("sai krishna",normalize_embeddings=True)
scores=model.similarity(document1,document2)
print(scores)