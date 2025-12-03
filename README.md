# F1 RAG 🏎️
---

## Table of Contents
- [Installation](#installation)
- [Data Sources](#data-sources)
- [Project Overview](#project-overview)
- [1- RAG with Qwen](#1--rag-with-qwen)
- [2- RAG Agent Qwen + WEB](#2--rag-agent-qwen--web)
- [Sources](#sources)
- [Potential upgrades](#Potential-upgrades)


---

## Files

- data --> all official PDFs of fia 2025/2026 Regulation divided in 3 folders : Regulation, Sporting and Financial

- requirements.txt  --> not sure they are up to date
- Readme.md
- indexing.py --> simple RAG with just the use of a simple vectorstore using langchain.
- rag_agent.py --> Transforming and saving data to a FAISS vector_store
- RAG_agent_v2.py --> Definition of the agent and functions to use it
- use_agent.py --> Is the main file. To try the agent with a question

## Installation
Use the requirements.txt but it may be not up to date 


## Data Sources

- [formula 1 regulations on official website](https://www.fia.com/regulation/category/110)

## Project Overview

The goal is to create a RAG for F1 questions

## 1- RAG with Qwen
First no agent just with Langchain and Qwen-2.5 5b
![alt text](RAG.drawio.png)
## 2- RAG Agent Qwen + WEB
Creation of an agent using a LLM to decide either it use the vectorstore data or do a websearch Using ***Qwen Instruct-2.5-7b*** so its a bit slow on my computer to answer a question. And using ***multi-qa-mpnet-base-dot-v1*** Embeddings as the rag is for answering questions

![alt text](RAGagent.drawio.png)
and then
![alt text](<Diagramme sans nom.drawio.png>)

## Results

### data in the vector store

For question :
***"Are animals forbidden on track? "***

the answer was in :
![alt text](image.png)

Keywords were : 

***animals, track, forbidden***

Decision Generated Prompt was after cropping : 

"yes"

and the Answer by Qwen2.5Instruct7b was : 

    assistant:
     selon le contexte fourni, les animaux sont interdits sur la piste, dans la voie des stands,
     dans le paddock ou dans toute zone destinée au public, 
     sauf ceux qui ont été expressément autorisés par la fia pour les services de sécurité.
     donc, en général, les animaux sont interdits sur la piste.

    réponse: oui, les animaux sont interdits sur la p

We get the good answer but size of new token is not adapted.

### data NOT in the vector store

we try with the question :

***"Monaco Grand Prix driver first in 2022?"***

    ***Decision:***     no

    Extracted from wikipedia -->   
            """2024 Monaco Grand Prix|2024 Monaco Grand Prix.1|2024 Monaco Grand Prix.2|2024 Monaco Grand Prix.3
        Race 8 of 24 in the 2024 Formula One World Championship← Previous raceNext race →|Race 8 of 24 in the 2024 Formula One World Championship← Previous raceNext race →|Race 8 of 24 in the 2024 Formula One World Championship← Previous raceNext race →|Race 8 of 24 in the 2024 Formula One World Championship← Previous raceNext race →
        ← Previous race|Next race →||
        Pos.|No.|Driver|Constructor|Qualifying times|Qualifying times|Qualifying times|Final grid
        Pos.|No.|Driver|Constructor|Q1|Q2|Q3|Final grid
        1|16|Charles Leclerc|Ferrari|1:11.584|1:10.825|1:10.270|1
        2|81|Oscar Piastri|McLaren-Mercedes|1:11.500|1:10.756|1:10.424|2
        3|55|Carlos Sainz Jr.|Ferrari|1:11.543|1:11.075|1:10.518|3
        4|4|Lando Norris|McLaren-Mercedes|1:11.760|1:10.732|1:10.542|4
        5|63|George Russell|Mercedes|1:11.492|1:10.929|1:10.543|5
        ← Previous race|Next race →||
        Layout of the Circuit de Monte Carlo, Monaco|Layout of the Circuit de Monte Carlo, Monaco|Layout of the Circuit de Monte Carlo, Monaco|Layout of the Circuit de Monte Carlo, Monaco
        Race details[1]|Race details[1]|Race details[1]|Race details[1]
        Date|26 May 2024|26 May 2024|26 May 2024
        Official name|Formula 1 Grand Prix de Monaco 2024|Formula 1 Grand Prix de Monaco 2024|Formula 1 Grand Prix de Monaco 2024
        """

Answer --> la question porte sur le classement final, mais le tableau fourni donne le classement qualificatif. le premier pilote au départ de la course en 2022 n'est pas mentionné dans ce contexte qui parle de l'édition 2024. par conséquent, je ne peux pas répondre avec certitude à la question concernant l'


--> good wikipedia page (2022 Monaco Grand Prix) but the retrieved information don't fit exactly the question it gives qualifying results and not race results



## Sources

- [RAG with langchain](https://docs.langchain.com/oss/python/langchain/rag)
- [RAG from scratch](https://www.youtube.com/watch?v=sVcwVQRHIc8&t=59s)
- [langsmith](https://eu.smith.langchain.com/)
- [Free LLMs with langchain](https://medium.com/@akshat.g_77864/free-and-paid-large-language-models-with-langchain-5950033b8c7d)
- [adaptative RAG agent project for travel](https://github.com/enesbesinci/travel-guide-adaptive-rag?tab=readme-ov-file)
- [Langgraph cheatsheet](https://sumanmichael.github.io/langgraph-cheatsheet/)
- [Lil'log](https://lilianweng.github.io/)

## Potential upgrades / Limits

1. Question splitting by LLM ?
2. Question reformulating by LLM --> done
3. Answer evalutation ?
4. Web filtering for bad data sources ?
5. summary of collected data before answering --> done
6. Adapt size of the answer ?


About the limits of this system