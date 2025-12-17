# src/pipeline.py
from src.hyde import generate_hypothetical_doc
from src.semantic_search import semantic_search
from src.reranker import rerank

def advanced_retrieval(query, collection, model):
    
    hypothetical_doc = generate_hypothetical_doc(query)

  
    candidate_docs = semantic_search(
        hypothetical_doc, collection, model, top_k=10
    )

    
    final_docs = rerank(query, candidate_docs, top_n=5)

    return final_docs
