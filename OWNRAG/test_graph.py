from langchain.chat_models import init_chat_model
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph,START,END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt import tools_condition
from Retriever.fetcher_reranker_latest import fetcher
from langchain.messages import SystemMessage,HumanMessage,AIMessage
import os
from langchain.chat_models import init_chat_model

os.environ["GROQ_API_KEY"]=os.getenv("GROQ_API_KEY")

fetchy=fetcher(256,Index_name="rag03",namespace="bns")
def fetch_fromDB(query:str)->str:
    return fetchy.latest_retrieve(query)


llm=init_chat_model("groq:openai/gpt-oss-20b")
class State(TypedDict):
    messages:Annotated[list,add_messages]

def retrieve_fromDB(query:str)->str:
    """by taking Error message as input it gives resolution on how to solve an error"""
    print("tool called")
    return fetch_fromDB(query)

tools=[retrieve_fromDB]
llm_with_tools=llm.bind_tools(tools)

response = llm_with_tools.invoke(
    "ERROR: The incoming inventory transaction could not be costed because an existing"
)


SYSTEM_PROMPT = """
You are an Oracle Inventory error resolution assistant.

Your job is to help users resolve Oracle Inventory and Costing errors.

Rules:
1. When the user provides an error message, use the retrieve_fromDB tool
   to search the internal resolution database.
2. Do not guess the solution before checking the database.
3. Base your final answer primarily on the retrieved information.
4. If the retrieved information does not contain a resolution,
   clearly say that no matching resolution was found.
5. Explain the solution clearly and provide actionable steps.
"""

## Node Definition
def tool_calling_llm(state:State):
    messages=[
        SystemMessage(content=SYSTEM_PROMPT)
    ] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages":[response]}

## Graph
builder=StateGraph(State)
## builder.add_node(node name,funtion name)
builder.add_node("tool_calling_llm",tool_calling_llm)
builder.add_node("tools",ToolNode(tools))

builder.add_edge(START,"tool_calling_llm")
builder.add_conditional_edges("tool_calling_llm",tools_condition)
builder.add_edge("tools","tool_calling_llm")
graph=builder.compile()
