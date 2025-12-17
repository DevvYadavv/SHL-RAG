
import streamlit as st
from src.groq_client import client

@st.cache_data
def generate_hypothetical_doc(query: str) -> str:
    prompt = f"""
You are an expert HR assessment designer.

Write a detailed ideal assessment description
for the following hiring requirement:

{query}
"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3
    )

    return response.choices[0].message.content
