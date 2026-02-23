from langgraph.graph import StateGraph,START,END
from typing import TypedDict,Annotated,Literal
from langchain_core.messages import BaseMessage , HumanMessage
from langchain_google_genai.chat_models import ChatGoogleGenerativeAI
from langgraph.graph import add_messages
from langgraph.checkpoint.memory import MemorySaver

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


checkpointer = MemorySaver()
graph = StateGraph(ChatState)

graph.add_node('chat_node',chat_node)

graph.add_edge(START,'chat_node')
graph.add_edge('chat_node',END)

chatbot = graph.compile(checkpointer=checkpointer)

CONFIG = {'configurable': {'thread_id': 'thread-1'}}

response = chatbot.invoke(
    {'messages':[HumanMessage(content='Hi I am Uday')]},
         config= CONFIG,)



print(chatbot.get_state(config=CONFIG).values['messages'])