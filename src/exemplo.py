from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph
from dotenv import load_dotenv
from pydantic import BaseModel
import os

# Setup
load_dotenv()
API_KEY = os.getenv("API_KEY")
llm_model = ChatOpenAI(model_name="gpt-3.5-turbo", api_key=API_KEY, temperature=0)


# Grafo
class GrapthState(BaseModel):
    input: str
    output: str


# Função de resposta
def responder(state):
    input_message = state.input
    response = llm_model.invoke([HumanMessage(content=input_message)])
    return GrapthState(input=input_message, output=response.content)


# Inicializa Grafo
graph = StateGraph(GrapthState)
graph.add_node("responder", responder)
graph.set_entry_point("responder")
graph.set_finish_point("responder")

export_graph = graph.compile()


# RUN
if __name__ == "__main__":
    result = export_graph.invoke(
        GrapthState(input="Olá, quem descobriu o Brasil?", output="")
    )
    print("Resposta:", result.get("output"))
    print("Estado Completo:", result)
    print("Fim")
