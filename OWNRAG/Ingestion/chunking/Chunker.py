from Ingestion.Reader.pdf import pdf_read
from datetime import datetime
import math
from typing import Any
#values=pdf_read('data/Guide_LATEST07.pdf')


#maximum token that can go through the embedding is at max 2048 tokens
# structure woulf be 
# {
#     "id": int,
#     "document_id": int,
#     "question": str,
#     "text": str,
#     "chunk_index": int,
#     "total_chunks": int,
#     "continuation": bool,
#     "episode": int
# }

def chunking(values:list)->list[dict[str, Any]]:
    vector=[]
    total=len(values)
    ind=0
    limit=500
    rand_ind=1
    while(ind<total):
        question=values[ind]
        answer=values[ind+1]
        question=question.strip()
        answer=answer.strip()
        q_len=len(question)
        a_len=len(answer)
        current_time = datetime.now()
        if(q_len+a_len<limit):
            vector.append(
                {
                    "id": rand_ind,
                    "question": question,
                    "text": answer,
                    "chunk_index": 0,
                    "total_chunks": 0,
                    "continuation": False,
                    "episode": current_time
                }
            )
            rand_ind=rand_ind+1
        else:
            stride=limit-q_len
            count=math.ceil((a_len)/stride)
            
            for i in range(count):
                start = i * stride
                end = min((i + 1) * stride, a_len)
                answer_bit=answer[start:end]
                vector.append(
                    {
                        "id": rand_ind,
                        "question": question,
                        "text": answer_bit,
                        "chunk_index": i+1,
                        "total_chunks": count,
                        "continuation": i < count - 1,
                        "episode": current_time
                    }
                )
                rand_ind=rand_ind+1
        ind=ind+2
    return vector

