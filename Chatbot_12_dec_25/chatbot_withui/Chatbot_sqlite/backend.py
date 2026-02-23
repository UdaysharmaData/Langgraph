from langgraph.graph import StateGraph,START,END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai.chat_models import ChatOpenAI 
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from typing import TypedDict,Annotated
from langchain_core.messages import BaseMessage,HumanMessage
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3

load_dotenv()

# llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")
# llm = ChatOpenAI(model="gpt-3.5-turbo")
llm = ChatGroq(model = "openai/gpt-oss-20b")

class chatstate(TypedDict):
    messages : Annotated[list[BaseMessage],add_messages]


def chat_node(state:chatstate):
    message = state['messages']
    response = llm.invoke(message)
    return {'messages':[response]}


#***************Sqlite connection ******************
conn = sqlite3.connect(database="chatbot.db",check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)


# ************ langraph code ********************

graph = StateGraph(chatstate)

graph.add_node('chat_node',chat_node)

graph.add_edge(START,'chat_node')
graph.add_edge('chat_node',END)

chatbot = graph.compile(checkpointer=checkpointer)


def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config['configurable']['thread_id'])
    
    return list(all_threads)




# config = {"configurable":{"thread_id":"1"}}

# initial_state = {'messages':'Who are you'}
# # print(chatbot.invoke(initial_state,config=config)['messages'][-1].content)


# *** for streaming output

# for message_chunk,metadata in chatbot.stream(
#     {'messages':[HumanMessage(content="who is virat kohli")]},config=config,
#     stream_mode="messages"
#     ):
#     if message_chunk.content:
#         print(message_chunk.content,end="|",flush=True)


# print(type)