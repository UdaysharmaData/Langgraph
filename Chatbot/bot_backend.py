from langgraph.graph import StateGraph,START,END
from typing import TypedDict,Annotated,Literal
from langchain_core.messages import BaseMessage , HumanMessage
from langchain_google_genai.chat_models import ChatGoogleGenerativeAI
from langgraph.graph import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3

model = ChatGoogleGenerativeAI(model = 'gemini-2.5-flash',api_key='AIzaSyDmFLI5dN-GSwcKtC_Qvh2jcaMoLF_BwU8')

class ChatState(TypedDict):

    messages : Annotated[list[BaseMessage],add_messages]



def chat_node(state: ChatState):

    # take user query
    messages = state['messages']
    # send to llm 
    response = model.invoke(messages)
    # response store state
    return {'messages' : [response]}

connect = sqlite3.connect(database='chatbot.db',check_same_thread=False)

checkpointer = SqliteSaver(conn=connect)
graph = StateGraph(ChatState)

graph.add_node('chat_node',chat_node)

graph.add_edge(START,'chat_node')
graph.add_edge('chat_node',END)

chatbot = graph.compile(checkpointer=checkpointer)

CONFIG = {'configurable': {'thread_id': 'thread-2'}}

# chatbot.invoke(
#     {'messages':[HumanMessage(content='what was my name')]},
#          config= CONFIG,)



def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):

        all_threads.add(checkpoint.config['configurable']['thread_id'])
    
    return (list(all_threads))