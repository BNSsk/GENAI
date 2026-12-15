This file we are creating rag application for a file specifically for giving solutions on how to solve particular error



reranker: jinaai/jina-reranker-v3.5 (the method jina reranker uses to rerank is different from other rerankers like Flash rank checkout why and what is it)
VectorDB : PINECONE
embedding model : google/embeddinggemma-300m ( from hugging face sentencetransformer so no limit or RPS)
pypdf : for reading the pdf file
chunking strategy : we are chunking by keeping the question id and order of the chunks in that particular question
retrieval strategy : when user ask question it first retrieves similar chunks from the Vector DB and we rerank them get the top chunk and it's question ID and the do one more retrieval this time with metadata filter by Question ID and ordering it by the index. in this way it will store the order of the chunks which helps us to get the exact text.


Reader :

    pdf.py : 
        our pdf file contains answer and text separated by "________________" so we are storing answer and question separatly

Chunking :

    Chunker : 
        this file takes question and answer and make sure the length of question plus answer should be less the fixated limit by us
        if the sum of question and answer is greater than limit we keeo question constant and keep tha answer in bits such that it will be part of the limit decided by us and also keep the chunK-index to maintain the order

    Chunker_latest : 
        here we separatly create the chunks for question and answer and link them by question_id and keeps the question ID as the connector for question and answer
        we maintain the index to track the order of the chunks
        -ve index for questions (starting from -n depending on the chunks)
        +ve index for answers (starting from 0)
        by maintaing this when we retrieve based on index we will order it by index which gives Question followed by answer this helps us in maintaining the original context

Embeddings :

    embed.py :
        this file has nothing to do with this project but i am just cheking out the embeddings using google gemma embeddings

    embed_full.py :
        in this file we created embeddings & create vectors and also load them into pinecone DB
        the creation of embedding is as per it's chunk structure combining question and answer 
    
    embed_full_latest.py :
        in this file we created embeddings & create vectors and also load them into pinecone DB
        the creation of embedding is ap per the latest chunk structure just taking the text irrespective whether it's an answer or question

    check.ipynb :
        this file has nothing to do this porject it's just to check the pinecone connectivity and embeddings

    check_pinecone.py :
        this file has nothing to do this porject it's just to check the pinecone connectivity and embeddings


Processor.py :
    this file brings everything into one place and starts calling the functions in the following order and completes the ingestion
        pdf_read/pdf.py
        chunking/chunking.py
        embed/embed.py
        load_embeddings/embed.py

processor_latest.py :
    this file brings everything into one place and starts calling the functions in the following 
    order and completes the ingestion
        pdf_read/pdf.py
        chunking/Chunker_latest.py
        embed/embed_full_latest.py
        load_embeddings/embed_full_latest.py
        

Reranker :

    Reranking.py :
        this file takes the chunks as input and applies reranking on it and gives back the top K elements more relavent to the input
        this uses local model which is downloaded as you see in the folder "jina-reranker-v3.5"
    
    Reranking_api.py :
        this file also does the same thing as above but the difference is that this gives output using an api unlike above which makes this type of usage to make the code independent of any local dependancy

    Reranking_check.py :
        this file has nothing to do with the project it is for testing the jina reranker 

    Reranking_check2.py :
        this file has nothing to do with the project it is for testing the jina reranker 
    

Retriever :

    Fetcher.py :
        this file creates a connection with pinecone and generats embedding of the user query and fetches results from the Vector DB
    
    Fetcher_reranker.py : (works on the old chunk structure)
        this file creates a connection with pinecone and generats embedding of the user query and fetches results from the Vector DB and also performs reranker on top of it and gives the final output


    Fetcher_reranker_latest : (works on the new chunk structure)(check the embedding files PINECONE NAMES)

        with the old chunk structure we are not able to get the entire question and answer. this is how the new chunk structure solves it

        creates embedding of the user query
        create a connection with the PINECONEDB
        does a similarity search 
        fetches the top 20/50 as mentiones
        applies reranker and fetches the top 1/2 chunks
        identifies the question id from chunks metadata
        (for now we are just fetching the top relavent chunk's question id)
        (generally we can fetch the top 2 or 3 chunk's question id) 
        (check whether those all have same question id or not)
        does a metadata filtering retrieval from DB using Question ID
        sorts the fetch results using the index
        combines the text from all the chunks and sends it back

llm.ipynb:

    contains the graph using langchain and langgraph but for only the old chunk strategy

llm2.ipynb:

    contains the graph using lagchain and langgraph for the latest chunking strategy


Guardrails & stream lit frontend is not done yett (develop it in the future)

OLD CHUNKING STRATEGY : 
    chunking used in chunking.py file
    normal files uses this

NEW CHUNKING STRATEGY :
    chunking used in chunking_latest.py files
    all the "_latest" uses this
