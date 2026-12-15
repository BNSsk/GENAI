# from pypdf import PdfReader

# def parse_pdf(file_path:str):
#     reader=PdfReader(file_path)
#     total_pages=len(reader.pages)
#     print("total pages ",total_pages)
#     text_part=[]
#     balnk_pages=[]

#     for i,page in enumerate(reader.pages):
#         text=page.extract_text()
#         #print(text)
#         if not text.strip():
#             print(i)

# path:str="C:\Users\sabolis\Desktop\code\GenAI\RAG\DATA\noisy_data\5-Level Paging and 5-Level EPT - Intel - Revision 1.0 (December, 2016).pdf"

# parse_pdf(path)



from typing import List
import logfire

def chunk_text(text: str, chunk_size: int = 10) -> List[str]:
    """
    Simple semantic-ish chunker that splits by paragraphs.
    Ensures chunks do not exceed the specified size.
    """
    if not text.strip(): 
        return []
        
    paragraphs = text.split("\n\n")
    chunks = []
    current_chunk = ""
    # for p in paragraphs:
    #     print(p)
    #     print(len(p))
    for p in paragraphs:
        if len(current_chunk) + len(p) < chunk_size:
            current_chunk += p + "\n\n"
        else:
            if current_chunk.strip():
                chunks.append(current_chunk.strip())
            current_chunk = p + "\n\n"
    
    if current_chunk.strip():
        chunks.append(current_chunk.strip())
        
    valid_chunks = [c for c in chunks if c.strip()]
    return valid_chunks

listy=chunk_text("""This extracts embedded pictures and preserves basic shape positions.

However, flow diagrams are more complicated. In PowerPoint, they may be made from:

text boxes,
rectangles,
arrows,
connectors,
grouped shapes,
SmartArt.

python-pptx can inspect ordinary shapes and positions, but it does not fully understand SmartArt relationships. For accurate diagram understanding, a practical approach is:

Extract text and shape metadata.
Render each slide as an image.
Send the rendered slide to a vision model for description.

Your current parser is therefore working correctly for text extraction; it is just not designed to interpret visual content.")""")
print(len(listy))