from fastapi.concurrency import asynccontextmanager
from langchain_community.document_loaders import PyPDFLoader
import requests
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from fastapi import FastAPI
from pydantic import BaseModel
import logging
from dotenv import load_dotenv
from groq import Groq
import json
import os
from huggingface_hub import InferenceClient

load_dotenv()
logging.basicConfig(format='%(asctime)s - %(levelname)s - %(message)s', level=logging.INFO)
logger = logging.getLogger(__name__)



class RequestModel(BaseModel):
    documents: str
    questions: list[str]



def download_pdf(url, save_path):
    response = requests.get(url)
    with open(save_path, 'wb') as f:
        f.write(response.content)

def load_and_clean(pdf_path):
    reader = PyPDFLoader(pdf_path)
    docs = reader.load()
    
    header_check = docs[0].page_content[:100]
    footer_check = docs[0].page_content[-100:]

    for doc in docs:
        page_content = doc.page_content
        
        doc.page_content = f"Passage: {page_content}"
    
    return docs


def split_documents(docs, chunk_size=500, chunk_overlap=200):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return text_splitter.split_documents(docs)


def embed_and_store_docs(docs,embed_model):
    vector_store = Chroma.from_documents(
        documents=docs,
        embedding=embed_model,
    )
    return vector_store


def modify_query(query):
    query = f"Query : {query}"
    return query

def get_relevant_docs(vector_store, query, k=2):
    retriever = vector_store.as_retriever(search_type="mmr", search_kwargs={"k": k})
    query = modify_query(query)
    relevant_docs = retriever.get_relevant_documents(query)
    return relevant_docs





def embed(embed_model, text):
    return embed_model.embed_query(text)



def send_to_llm(final_dict):
    prompt = f"""
You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. Answer in a single sentence and keep the answer moderately concise.
The input format is question:context pairs in a dictionary format.
Answer_schema: a list containing the answers -> [answers] 
Answer:
"""
    messages = [{
    "role": "system",
    "content" : prompt
    },
    {
    "role": "user",
    "content" : f"question : context dictionary {final_dict} answer_schema: a list containing the answers -> [answers]. give json output with the key 'answers' and the value as a list of answers."
    }

]
    response = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=messages,
    )
    response = response.choices[0].message.content
    return json.loads(response)


app = FastAPI()
embed_model = HuggingFaceEmbeddings(model_name="intfloat/e5-large-v2")
logger.info("Embedding model loaded successfully")
client = InferenceClient(provider="groq",)
logger.info("Groq client initialized successfully")


@app.post("/hackrx/run")
async def run(request: RequestModel):
    document_url = request.documents
    questions = request.questions

    download_pdf(document_url, "temp.pdf")
    logger.info("PDF downloaded successfully")

    docs = load_and_clean("temp.pdf")
    logger.info("PDF loaded and cleaned successfully")
    docs = split_documents(docs)
    logger.info("Documents split into chunks successfully")
    vector_store = embed_and_store_docs(docs, embed_model)
    logger.info("Documents embedded and stored successfully")

    final_dict = {}
    for question in questions:
        relevant_docs = get_relevant_docs(vector_store, question)
        context = [doc.page_content for doc in relevant_docs]
        context = f"""Context: {context}"""

        final_dict[question] = context
    try:
        tries = 0
        max_retries = 3
        while tries < max_retries:
            result = send_to_llm(final_dict)
            if len(result["answers"]) != len(questions):
                tries += 1
                logger.warning(f"LLM response incomplete, retrying {tries}/{max_retries}")
            else:
                logger.info("LLM response complete")
                break
        logger.info("LLM response received successfully")
        del vector_store
        logger.info("Vector store deleted to free up memory")
        return {"answers": result['answers']}
    except Exception as e:
        logger.error(f"Error in LLM response: {e}")
        return {"status": "error", "message": str(e)}

    

    




