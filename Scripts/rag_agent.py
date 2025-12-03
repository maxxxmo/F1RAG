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
import numpy as np
from langchain.tools import tool
from langchain.agents import create_agent
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import AutoTokenizer

# # Embedding
embeddings = HuggingFaceEmbeddings(model='multi-qa-mpnet-base-dot-v1', model_kwargs={"device": "cuda"})
print('embeddings loaded')

# Docs
file_paths = [
    "./data/technical/fia_2025_regulations_technical.pdf",
    "./data/technical/fia_2026_regulations_technical.pdf",
    "./data/sporting/FIA 2025 Formula 1 Sporting Regulations - Issue 5 - 2025-04-30.pdf",
    "./data/sporting/fia_2026_f1_regulations_-_section_b_sporting_-_iss03_-_2025-07-31.pdf",
    "./data/sporting/fia_2026_formula_1_sporting_regulations_pu_-_issue_7_-_2024-10-17.pdf",
    "./data/financial/2025_fia_formula_1_financial_25.pdf",
    "./data/financial/2025_fia_formula_1_pu_financial.pdf",
    "./data/financial/FIA 2026 Section D [Financial Regulations - F1 Teams].pdf",
    "./data/financial/FIA 2026 Section E [Financial Regulations - Power Unit Manufacturers].pdf",

]
all_docs = []
for file_path in file_paths:
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    all_docs.extend(docs)
print("pdf loadeds")

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=70, add_start_index=True)
all_splits = splitter.split_documents(all_docs)


# Creating a single Vector Store from documents
vector_store = FAISS.from_documents(all_splits, embeddings)
vector_store.save_local("./Scripts/vector_store_agent")




