from typing import TypedDict, Annotated, Sequence, Literal
#Annotated - provides additional context (metadata) without affecting the type itself
#Sequence - To automatically handle the state updates for sequences such as by adding new messages to a chat history
from IPython.display import display, Image
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import BaseMessage # the foundational class for all message types in LangGraph
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph.message import add_messages 
from langchain_anthropic import ChatAnthropic
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores.utils import filter_complex_metadata
from langchain_firecrawl.document_loaders import FireCrawlLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
#import voyageai
from langchain_voyageai import VoyageAIEmbeddings
import os
from langchain_chroma import Chroma
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode

# reducer function
# Rule that controls how updates from nodes are combined with the existing state. 
# Tells us how to merge new data into the current state
# Without a reducer, updates would have replaced the existting value entirely!

from pathlib import Path
from urllib.parse import urlparse
from dotenv import load_dotenv # used to save API keys
load_dotenv()

# llm - model

model = ChatAnthropic(
        model_name="claude-sonnet-5-5",
)

#
embeddings = VoyageAIEmbeddings(
    model="voyage-4-large"
)


# Chunking Process
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=0
)

persist_directory = r"C:\\Users\\sanke\\Documents\\Python\\LangGraph_tut-001\\RAG_out"
# If our collection does not exist in the directory, we create using the os command

if not os.path.exists(persist_directory):
    os.makedirs(persist_directory)

# load webpage
webpage_urls = [
    "https://www.linkedin.com/profile1/",
    "https://www.linkedin.com/profile2/",
]

# Validate and load webpages as indexed documents

retriever = {}

for i, webpage_url in enumerate(webpage_urls, start=1):
    parsed_url = urlparse(webpage_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise ValueError(f"Invalid webpage URL: {webpage_url}")

    web_loader = FireCrawlLoader(
        url=webpage_url, 
        mode="scrape"
        )

    try:
        webpage_documents = web_loader.load()
        for document in webpage_documents:
            document.metadata.update({"source_url": webpage_url, "webpage_id": i})
        pages_split = text_splitter.split_documents(webpage_documents) # we now apply to our pages where we have loaded the pdf
        pages_split = filter_complex_metadata(pages_split)
    except Exception as e:
        print(f"Error loading webpage {webpage_url}: {str(e)}")
        raise

    vectorstore = Chroma.from_documents(
        documents=pages_split,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_name=f"candidate_{i}"
    )

# creating retriever to return the chunks from the DB with indexed documents

    retriever[i] = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k":5}, # k is the amount of chunks to be returned
    )

# now we have every functions, definitions defined, lets build tools

@tool
def retriever_tool(query: str) -> str:
    """ This tool searches and returns the documents from the requested pdf document"""

    #docs=retriever.invoke(query)

    #if not docs:
    #    return "I found no relevant information in the uploaded document"

    results = []
    for webpage_id, webpage_retriever in retriever.items():
        docs=webpage_retriever.invoke(query)
        for doc in docs:
            source = doc.metadata.get('source_url', 'Unknown')
            results.append(f"Document {webpage_id}:\n {doc.page_content} | {source}")

    return "\n\n".join(results)

tools = [retriever_tool]

model=model.bind_tools(tools)

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

def should_continue(state: AgentState) -> str:
    """Check whether the last message contains tool calls."""

    result = state["messages"][-1]
    return hasattr(result,'tool_calls') and len(result.tool_calls) > 0

system_prompt = """
You are an intelligent AI Assistant who answers questions about the candidate or candidates based on the documents attached into your knowledge base.
Use the retriever tool available to answer questions about the candidate's performance data. You can make multiple calls if needed. 
If you need to look up some information before asking an follow up question, you are allowed to do that!
Please always cite the specific parts of the documents you use in your answers.
"""
tools_dict = {our_tool.name: our_tool for our_tool in tools} # creating a dictionary of our tools

# LLM Agent
def call_llm(state:AgentState):
    """Function to call the LLM with the current state."""
    messages = list(state["messages"])
    messages = [SystemMessage(content=system_prompt)] + messages
    message = model.invoke(messages)
    return {'messages' : [message]}

# Retriever agent
def take_action(state:AgentState) -> AgentState:
    """Execute tool calls from the LLM's response"""

    tool_calls = state["messages"][-1].tool_calls
    results = []

    for t in tool_calls:
        print(f"Calling Tool: {t['name']} with query: {t['args'].get('query','No query provied')}")

        if not t['name'] in tools_dict: # Checks if a valid tool is present
            print(f"\nTool: {t['name']} does not exist.")
            result = "Incorrect Tool Name, Please retry and select tool from the list of Available tools"

        else:
            result = tools_dict[t['name']].invoke(t['args'].get('query', ''))
            print(f"Result length: {len(str(result))}")

        # Appends the Tool Message
            results.append(ToolMessage(tool_call_id=t['id'], name=t['name'], content=str(result)))

    print("Tools Execution Complete. Back to the model!")
    return {'messages': results}

graph = StateGraph(AgentState)
graph.add_node("llm", call_llm)
graph.add_node("retriever_agent", take_action)

graph.add_edge(START,"llm")
graph.add_conditional_edges(
    "llm",
    should_continue,
    {
        True: "retriever_agent",
        False: END
    }
)

graph.add_edge("retriever_agent","llm")

rag_agent = graph.compile()   # Compiling the graph

def running_agent():
    print("\n===RAG Agent===")

    while True:
        user_input = input("what is your question: ")
        if user_input.lower() in ["exit","bye","quit"]:
            break

        messages = [HumanMessage(content=user_input)] # converts back into HumanMessage type

        result = rag_agent.invoke({"messages": messages})

        print("\n===Answer===")
        #print(result['messages'][-1].content)
        print(result['messages'][-1].text)

if __name__ == "__main__":
    running_agent()
