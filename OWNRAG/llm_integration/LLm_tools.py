from langchain.tools import tool
from Retriever.fetcher_reranker import fetcher


@tool
def get_context(input:str)->list[str]:
    "get the solution for error messages"
    return 