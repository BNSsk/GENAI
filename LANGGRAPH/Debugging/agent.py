from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import END, START
from langgraph.graph.state import StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_core.tools import tool
from langchain_core.messages import BaseMessage
import os
from dotenv import load_dotenv
from langgraph.graph import StateGraph,START,END
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt import tools_condition


# this file helps you to run the same agent you have run in the debugging file in the langchain Deployment cloud
# to run this we need "langgraph-cli[inmem]" library
# and an json file
# steps to run the agent.py file
# 1) configure the json file
#       it contains 
#           tool_agent: as it's parameter which should be the relative path from the cmd directory where we are running
#           we are runing from debugging folder so just for this part all the path will be relative to it
#           
#           "./agent.py:tool_agent"   this means from the current directory which is Debugging it is inside agent.py file and tool_agent is the name we used in this file to store the value for make_tool_graph

#           env : it should be the venv path from the place where you are running the CMD from
#
# 2) once configuring the file install the library using below command
# pip install langgraph-cli[inmem]
# 
# 3) navigate to the directory of Debugging (can do without navigating but then we should change the json file also accordingly)
#   cd LANGGRAPH/Debugging
# 4) use bwlow command to run it 
#   langgraph dev     

# running above command will take you to langgraph webiste with our agent image visible where we can run the same 
# but in the CMD we can see the DOCS to same way we find for FastAPI use it to get to know what all services are provided by the langsmith deployment
# there are many services like assistant,Threads,statelessRuns,MCP,Crons etc..,



# with the help of langgraph-cli[inmem] we can run any locally created agent in the langgraph studio

load_dotenv()

os.environ["GROQ_API_KEY"]=os.getenv("GROQ_API_KEY")
os.environ["LANGSMITH_API_KEY"]=os.getenv("LANGSMITH_API_KEY")
os.environ["LANGSMITH_TRACING"]="true"
os.environ["LANGSMITH_PROJECT"]="TestProject"

from langchain.chat_models import init_chat_model
llm=init_chat_model("groq:openai/gpt-oss-120b")

class State(TypedDict):
    messages:Annotated[list[BaseMessage],add_messages]


def make_tool_graph():
    ## Graph With tool Call
    from langchain_core.tools import tool

    @tool
    def add(a:float,b:float):
        """Add two number"""
        return a+b
    @tool
    def get_weather(a:str):
        """get the details of the weather"""
        return f"the weather in {a} is beautiful"

    tools=[add,get_weather]

    llm_with_tool=llm.bind_tools([add,get_weather])

    def call_llm_model(state:State):
        return {"messages":[llm_with_tool.invoke(state['messages'])]}
    

        ## Grpah
    builder=StateGraph(State)
    builder.add_node("tool_calling_llm",call_llm_model)
    builder.add_node("tools",ToolNode(tools))

    ## Add Edges
    builder.add_edge(START, "tool_calling_llm")
    builder.add_conditional_edges(
        "tool_calling_llm",
        # If the latest message (result) from assistant is a tool call -> tools_condition routes to tools
        # If the latest message (result) from assistant is a not a tool call -> tools_condition routes to END
        tools_condition
    )
    builder.add_edge("tools","tool_calling_llm")

    ## compile the graph
    graph=builder.compile()
    return graph

tool_agent=make_tool_graph()