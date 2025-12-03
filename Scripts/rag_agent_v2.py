import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GPT2Tokenizer, GPT2LMHeadModel
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import requests
from langchain_community.tools.tavily_search import TavilySearchResults
from typing import List, TypedDict, Optional
from langgraph.graph import StateGraph, END
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
import requests
from bs4 import BeautifulSoup
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForCausalLM,
)
from difflib import get_close_matches
import json
import wikipedia, pandas as pd
import re

# Embeddings
embeddings = HuggingFaceEmbeddings(model='multi-qa-mpnet-base-dot-v1',model_kwargs={"device": "cuda"})
# try this for wikipedia FAISS BAAI/bge-large-en-v1.5
# 2. Vector store
vector_store  = FAISS.load_local("./Scripts/vector_store_agent", embeddings, allow_dangerous_deserialization=True)


# Agent definition and variables that will change during the graph
class AgentState(TypedDict):
    question: str       # F1 question
    docs: Optional[List[Document]]  # result of vectorstore search
    web_results: Optional[List[str]] # result of web search
    decision: Optional[str]             # decision [yes/no]
    final_answer: Optional[str]         # answer to the question
    reformulated_question: Optional[str]    #reformulated question
    
    
# Models-----------
# Decision 
decision_model_name = "Qwen/Qwen2.5-14B-Instruct"

decision_tokenizer = AutoTokenizer.from_pretrained(decision_model_name)
decision_llm = AutoModelForCausalLM.from_pretrained(
    decision_model_name,
    dtype="float16",
    device_map="auto")



def expand_query_node(state: AgentState):
    prompt = f"""Transform the following question into a concise list of FIA-style technical keywords
    suitable for similarity search in the Formula 1 Technical Regulations vectorstore.
    - Only extract keywords directly from the question.
    - Do NOT add article numbers, explanations, notes, or any other text.
    - Separate keywords with commas, nothing else.

    Question: {state['question']}

    FIA Search Keywords (output ONLY the keywords, nothing else):"""


    inputs = decision_tokenizer(prompt, return_tensors="pt").to(decision_llm.device)
    with torch.inference_mode():
        output = decision_llm.generate(**inputs, max_new_tokens=20, do_sample=False)
    text = decision_tokenizer.decode(output[0], skip_special_tokens=True)
    reformulated = text.split("nothing else):")[-1].strip()
    reformulated = reformulated.strip().split("\n")[0].strip()  # only taking words not what comes after
    print(f"reformulated \n {reformulated} \n end reformulation")
    return {"reformulated_question": reformulated}





def retrieve_node(state: AgentState): #extract data from vectorstore for the f1question using cosine similarity
    docs = vector_store.similarity_search(state["reformulated_question"], k=3)
    return {"docs": docs}


def decision_node(state: AgentState):
    question = state["question"]
    docs = state["docs"]
    cleaned_chunks = []
    for d in docs:
        text = d.page_content.replace("-\n", "-").replace("\n", " ")
        cleaned_chunks.append(text)
    docs_text = "\n\n".join(cleaned_chunks)

    prompt = f"""You are a binary classifier.

    Question:
    {question}

    Provided documents:
    {docs_text}


    Instructions:
    - Answer "yes" if the provided documents contain enough information to answer the question, even if the information is phrased differently.       - Answer "no" if the documents do not contain sufficient information to answer the question.
    - Answer "no" if there is no information.
    - Do not provide explanations, justifications, or extra text.
    - Only output "yes" or "no".

    Decision:
    """

    inputs = decision_tokenizer(prompt, return_tensors="pt").to(decision_llm.device)
    with torch.inference_mode():
        output = decision_llm.generate(
            **inputs,
            max_new_tokens=5, 
            do_sample=False
        )
    
    text = decision_tokenizer.decode(output[0], skip_special_tokens=True) 
    print(f'decision {text} end decision\n\n')
   
    answer = text.split("Decision:")[-1].strip().lower()  
    # print(f'decision {answer} end decision\n\n')

    decision = "vectorstore" if "yes" in answer else "web"
    print(f"decision done {decision}")
    return {"decision": decision}


def websearch_node(state: AgentState):
    keywords = state['reformulated_question']

    try:
        keywords_clean = re.sub(r",", " ", keywords).strip()

        # Recherche
        search_results = wikipedia.search(keywords_clean, results=5)
        if not search_results:
            search_results = ""

        page_title = search_results[0]

        url = f"https://en.wikipedia.org/wiki/{page_title.replace(' ', '_')}"
        headers = {"User-Agent": "Mozilla/5.0"}
        response = requests.get(url, headers=headers)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")
        paragraphs = soup.find_all("p")
        text = "\n".join(p.get_text() for p in paragraphs)

        # Extraction des tables avec gestion d’erreurs locale
        try:
            tables = pd.read_html(response.text)
            tables_text = "\n\n".join(df.to_csv(index=False, sep="|") for df in tables)
        except Exception:
            tables_text = ""   # On continue même si les tables échouent

        # Fusion
        full_text = text + "\n\n" + tables_text

        # Vectorisation
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
        docs = splitter.split_text(full_text)
        documents = [Document(page_content=c) for c in docs]
        store_local = FAISS.from_documents(documents, embeddings)

        results = store_local.similarity_search(keywords_clean, k=3)

        return {"web_results": [r.page_content for r in results]}

    except Exception as e:
        # Seulement si une erreur globale imprévue survient
        return {
            "web_results": [],
            "error": f"Erreur générale : {str(e)}"
        }
  


def answer_node(state: AgentState):  # generate an answer from data
    print("generating answer")
    if state["decision"] == "vectorstore":
        cleaned_chunks = []
        for d in state["docs"]:
            text = d.page_content.replace("-\n", "-").replace("\n", " ")
            cleaned_chunks.append(text)
        context = "\n\n".join(cleaned_chunks)
    else:
        print('else in answer')
        context = "\n".join(state["web_results"])

        
    prompt =f""" Question: {state['question']}
    Contexte: {context}

    Analyse les informations du contexte.
    Même si la réponse n'est pas donnée textuellement, déduis-la à partir des informations données.
    Réponds de manière précise, factuelle et concise.
    S'il est totalement impossible de déduire une réponse, dis "je ne sais pas".
    """    
    print(f"prompt: \ {prompt} \ end prompt")

    inputs = decision_tokenizer(prompt, return_tensors="pt").to(decision_llm.device)

    # Génération
    with torch.inference_mode():
        outputs = decision_llm.generate(
            **inputs,
            max_new_tokens=80,
            do_sample=False)
    answer = decision_tokenizer.decode(outputs[0], skip_special_tokens=True)
    # answer = answer[len(prompt):].strip()
    answer = answer.split("je ne sais pas.")[-1].strip().lower()
    return {"final_answer": answer}


# Graph Construction and Structure

graph = StateGraph(AgentState)
graph.add_node("expand_query", expand_query_node) 
graph.add_node("retrieve", retrieve_node)
graph.add_node("decide", decision_node)
graph.add_node("websearch", websearch_node)
graph.add_node("answer", answer_node)

# Graph Configuration
graph.set_entry_point("expand_query")
graph.add_edge("expand_query", "retrieve")
graph.add_edge("retrieve", "decide")
graph.add_conditional_edges(
    "decide",
    lambda state: state["decision"].strip().lower(),
    {
        "vectorstore": "answer",
        "web": "websearch",
    }
)
graph.add_edge("websearch", "answer")
graph.set_finish_point("answer")

agent = graph.compile()



# use of agent
def ask(question: str) -> str:
    state = agent.invoke({
        "question": question,
        "docs": None,
        "web_results": None,
        "decision": None,
        "final_answer": None
    })
    return  state["final_answer"]
