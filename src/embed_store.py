from sentence_transformers import SentenceTransformer
import chromadb
import streamlit as st

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def build_vector_store(documents, metadatas):
    model = load_embedding_model()
    client = chromadb.Client()

    collection = client.get_or_create_collection(
        name="assessment_catalog"
    )

    # Only add if collection is empty
    if collection.count() == 0:
        embeddings = model.encode(documents).tolist()
        collection.add(
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=[str(i) for i in range(len(documents))]
        )

    return collection, model
