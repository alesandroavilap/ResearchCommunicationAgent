import os
import streamlit as st

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS


# Load the OpenAI API key
os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]


# Load the RAG documents
documents = []

for filename in os.listdir("rag_documents"):

    if filename.endswith(".txt"):

        file_path = os.path.join("rag_documents", filename)

        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read()

        document = Document(
            page_content=text,
            metadata={"source": filename}
        )

        documents.append(document)

        print("Loaded:", filename)


# Create the embeddings
embeddings = OpenAIEmbeddings()


# Create the FAISS vector database
vectorstore = FAISS.from_documents(documents, embeddings)


# Save the vector database
vectorstore.save_local("faiss_index")

print("RAG knowledge base created successfully.")
print("Total documents:", len(documents))


# Test the RAG knowledge base
results = vectorstore.similarity_search(
    "How should a company recognize advance customer payments?",
    k=2
)

print("\nRAG TEST RESULTS:")

for doc in results:
    print("\nSource:", doc.metadata["source"])
    print(doc.page_content[:300])
