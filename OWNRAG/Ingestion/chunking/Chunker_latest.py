from Ingestion.Reader.pdf import pdf_read
from datetime import datetime
import math
from typing import Any
import uuid


#values=pdf_read('data/Guide_LATEST07.pdf')


#maximum token that can go through the embedding is at max 2048 tokens
# structure woulf be 
# {
#     "id": str,
#     "document_id": int,
#     "question": str,
#     "text": str,
#     "chunk_index": int,
#     "question_id": int
#     "total_chunks": int,
#     "continuation": bool,
#     "episode": int
# }
class Chunker:
    def __init__(self):
        pass

    def chunking(self,values:list)->list[dict[str, Any]]:
        vector=[]
        total=len(values)
        ind=0
        limit=500
        question_id=1
        while(ind<total):
            question=values[ind]
            answer=values[ind+1]
            question=question.strip()
            answer=answer.strip()
            q_len=len(question)
            a_len=len(answer)
            current_time = datetime.now()

            # question chunk creation
            if(q_len>limit):
                stride=limit
                count=math.ceil((q_len)/stride)
                
                for i in range(count):
                    start = i * stride
                    end = min((i + 1) * stride, q_len)
                    question_bit=question[start:end]
                    index_question=(count*-1)+i
                    vector.append(
                        {
                            "id":str(uuid.uuid4()),
                            "text": question_bit,
                            "index":index_question,
                            "question_id":question_id
                        }
                    )
            else:
                vector.append(
                    {
                        "id":str(uuid.uuid4()),
                        "text": question,
                        "index":-1,
                        "question_id":question_id
                    }
                )

            # here we need to take up and chunk the answer for a fixed size and keep the order same as
            
            if(a_len>limit):
                stride=limit
                count=math.ceil((a_len)/stride)
                
                for i in range(count):
                    start = i * stride
                    end = min((i + 1) * stride, a_len)
                    answer_bit=answer[start:end]
                    vector.append(
                        {
                            "id":str(uuid.uuid4()),
                            "text": answer_bit,
                            "index":i,
                            "question_id":question_id
                        }
                    )
            else:
                vector.append(
                    {
                        "id":str(uuid.uuid4()),
                        "text": answer,
                        "index":1,
                        "question_id":question_id
                    }
                )

            ind=ind+2
            question_id=question_id+1
        return vector

