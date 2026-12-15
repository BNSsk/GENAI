# from pypdf import PdfReader
# reader=PdfReader('data/memory_engineering_devweek_sf_2026.pdf')
# total_pages=len(reader.pages)
# page=reader.pages[0]

# print("total pages", total_pages)

# for i in range(0,total_pages-20):
#     print("page number ",i)
#     print(reader.pages[i].extract_text())
#     print("----------------------------------")
# #print(page.extract_text())
# def pdf_read(path)->list[dict]:
#     reader=PdfReader(path)
#     total_pages=len(reader.pages)
#     data=[]
#     for i in range(total_pages):
#         temp={"page_number":i,
#               "text":reader.pages[i].extract_text()}
#         data.append(temp)



from pathlib import Path
from typing import Any
from pypdf import PdfReader
import re

def pdf_read(path: str | Path)->str: #-> list[dict[str, Any]]:
    reader = PdfReader(str(path))
    data: list[dict[str, Any]] = []

    for page_index, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()

        try:
            images = list(page.images)
        except Exception:
            images = []

        has_text = bool(text)
        has_images = bool(images)

        if not has_text:
            processing_type = "vision_required"
        elif has_images:
            processing_type = "multimodal"
        else:
            processing_type = "text_only"

        data.append(
            {
                "page_number": page_index + 1,
                "text": text,
                "has_text": has_text,
                "image_count": len(images),
                "has_images": has_images,
                "processing_type": processing_type,
            }
        )

    #return data

    total_str=""
    for val in data:
        total_str=total_str+val['text']
    li=re.split("__________________________________________________",total_str)
    return li
    



# values=pdf_read('data/Guide00009.pdf')
# print(len(values))
# for val in values:
#     print(len(val))
#     print(len(val.strip()))
#     print("-------------")


# for val in values:
#     if(val['has_images']==True):
#         print(val['page_number'],"image_count",val['image_count'])
#     print(val['text'])
#     print("--------------------------")








# from unstructured.partition.pdf import partition_pdf

# elements=partition_pdf(filename='data/memory_engineering_devweek_sf_2026.pdf',languages=["eng"],strategy="hi_res")
# i=0
# for ele in elements:
#     print(ele.category)
#     print(ele.text)
#     print(ele.metadata)
#     i=i+1
#     if i==50:
#         break
#     print("------------")
