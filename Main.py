import streamlit as st
from Rag_data import get_rag_chain_with_sources, create_vector_db

st.title("Lab")
btn = st.button("Create Knowledgebase")
if btn:
    create_vector_db()

question = st.text_input("Question: ")

if question:
    chain = get_rag_chain_with_sources()
    response = chain.invoke(question)

    st.header("Answer")
    st.write(response['result'])