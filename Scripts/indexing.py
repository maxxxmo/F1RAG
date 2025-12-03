import getpass
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from typing import List
from langchain_core.documents import Document
from langchain_core.runnables import chain
from langchain_huggingface import HuggingFacePipeline
from accelerate.utils import is_mlu_available
from langchain_community.vectorstores import FAISS
import torch

# creating RAG using the langchain tutorial
# https://docs.langchain.com/oss/python/langchain/knowledge-base#1-documents-and-document-loaders

"""
First try of RAG, the commented part is about creating chunks without utils from PDFs splitting by article names.
The we create a Vector Store containing all data with the same Embedding. Finnaly we use similiraty Search to retrieve data from the 
vector store and it's injected in the prompt

"""


question = "what is bodywork in technical regulation?"
preprompt = """You are an expert assistant in FIA regulations.Use only the information provided below to answer the question.
If the documents do not provide an answer, indicate “No information available.”"""


# Extract data from documents


file_paths = [
    "./data/technical/fia_2025_regulations.pdf",
    "./data/technical/fia_2026_regulations.pdf",
    "./data/sporting/FIA 2025 Formula 1 Sporting Regulations - Issue 5 - 2025-04-30.pdf",
    "./data/sporting/fia_2026_f1_regulations_-_section_b_sporting_-_iss03_-_2025-07-31.pdf",
    "./data/sporting/fia_2026_formula_1_sporting_regulations_pu_-_issue_7_-_2024-10-17.pdf",
    "./data/financial/2025_fia_formula_1_financial_regulations_-_issue_25_-_2025-07-31.pdf",
    "./data/financial/2025_fia_formula_1_pu_financial_regulations_-_issue_8_-_2025-07-31.pdf",
    "./data/financial/FIA 2026 F1 Regulations - Section D [Financial Regulations - F1 Teams] - Iss 03- 2025-06-10.pdf",
    "./data/financial/FIA 2026 F1 Regulations - Section E [Financial Regulations - Power Unit Manufacturers] - Iss 2 - 2025-10-16.pdf",

]
all_docs = []
for file_path in file_paths:
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    all_docs.extend(docs)
print("pdf loadeds")



# # Splitting the document

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100, add_start_index=True)
all_splits = text_splitter.split_documents(all_docs)
print("pdf splitted")


# # Loading
embeddings = HuggingFaceEmbeddings(model='sentence-transformers/all-MiniLM-L6-v2', model_kwargs={"device": "cuda"})
print('embeddings loaded')

# # Local VectorStore
vector_store = FAISS.from_documents(all_splits, embeddings)


# Retriever
# It's a runnable interfaced and standardized object that interacts with VectorStores

@chain
def retriever(query: str) -> List[Document]:
    return vector_store.similarity_search(query, k=3)  # we select best  document


# Augmented Generation

def create_prompt(question: str, docs: List[Document]) -> str:
    # On concatène les contenus pertinents
    context = "\n\n".join([doc.page_content for doc in docs])
    return f"{preprompt}\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"


# full pipeline

retrieved = retriever.batch(question)
print('retrieved', retrieved)
prompt = create_prompt(question, retrieved[0])
print("prompt",prompt)
llm = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen2.5-1.5B",
    task="text-generation",
    model_kwargs={"device_map": "auto","dtype": "auto"  },
    pipeline_kwargs={"max_new_tokens": 256}
)

response = llm.invoke(prompt)

print(f"Answer: \n {response} \n")