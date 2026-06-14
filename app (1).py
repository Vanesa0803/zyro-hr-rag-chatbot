

from kaggle_secrets import UserSecretsClient
import os

user_secrets = UserSecretsClient()

os.environ["GROQ_API_KEY"] = user_secrets.get_secret("GROQ_API_KEY")
os.environ["LANGCHAIN_API_KEY"] = user_secrets.get_secret("LANGCHAIN_API_KEY")


import streamlit as st
import os

from langchain_groq import ChatGroq

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Put your Groq key here temporarily for testing

os.environ["GROQ_API_KEY"] = "GROQ_API_KEY"

from kaggle_secrets import UserSecretsClient

user_secrets = UserSecretsClient()

groq_api_key = user_secrets.get_secret("GROQ_API_KEY")

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)
st.set_page_config(
page_title="Zyro HR Assistant",
page_icon="🤖"
)

st.title("🤖 Zyro Dynamics HR Assistant")

DATA_PATH = "/kaggle/input/datasets/vanshikaasehgal/niat-masterclass-rag-challenge/zyro-dynamics-hr-corpus"

loader = PyPDFDirectoryLoader(DATA_PATH)
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(
chunk_size=1000,
chunk_overlap=200
)

chunks = splitter.split_documents(documents)

embeddings = HuggingFaceEmbeddings(
model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Documents loaded:", len(documents))
print("Chunks created:", len(chunks))

vectorstore = FAISS.from_documents(
chunks,
embeddings
)

retriever = vectorstore.as_retriever(
search_type="mmr",
search_kwargs={"k":4}
)

prompt = ChatPromptTemplate.from_template(
"""
Answer using only the context.

Context:
{context}

Question:
{question}

If answer not found:
I can only answer HR-related questions from Zyro Dynamics policy documents.
"""
)

def format_docs(docs):
    return "\n\n".join(
        d.page_content for d in docs
    )

llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.3-70b-versatile"
)

rag_chain = (
{
"context": retriever | format_docs,
"question": RunnablePassthrough()
}
| prompt
| llm
| StrOutputParser()
)

question = st.text_input(
"Ask an HR question:"
)

if question:
    answer = rag_chain.invoke(question)
    st.write("### Answer")
    st.write(answer)

print("APP COMPLETED SUCCESSFULLY")

