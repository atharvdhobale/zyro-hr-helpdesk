from langsmith import traceable
import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
from dotenv import load_dotenv

load_dotenv()  # reads .env locally

def get_groq_key():
    key = os.getenv("GROQ_API_KEY")      # local .env
    if key:
        return key
    try:
        return st.secrets["GROQ_API_KEY"]  # Streamlit Cloud secrets
    except Exception:
        return None

st.set_page_config(page_title="Zyro HR Help Desk", page_icon="💼")
st.title("💼 Zyro Dynamics HR Help Desk")
st.caption("Ask questions about HR policies. Answers come with sources.")

@st.cache_resource
def load_components():
    emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vs = FAISS.load_local("faiss_index", emb, allow_dangerous_deserialization=True)
    retriever = vs.as_retriever(search_type="mmr", search_kwargs={"k": 5, "fetch_k": 15})
    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0,
        api_key=get_groq_key(),

    )
    return retriever, llm

retriever, llm = load_components()

prompt = ChatPromptTemplate.from_template("""
You are an HR assistant for Zyro Dynamics Pvt. Ltd.

Answer using only the given context.

Rules:
1. Do not invent information.
2. If information is missing, say it is not available.
3. Politely refuse unrelated questions.
4. Give short and clear answers.

Context:
{context}

Question:
{question}

Answer:
""")

def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

question = st.chat_input("Ask an HR policy question...")

@traceable(name="hr_helpdesk_query")
def answer_question(question):
    docs = retriever.invoke(question)
    answer = (prompt | llm | StrOutputParser()).invoke(
        {"context": format_docs(docs), "question": question}
    )
    return answer, docs

if question:
    st.chat_message("user").write(question)
    answer, docs = answer_question(question)
    with st.chat_message("assistant"):
        st.write(answer)
        with st.expander("Sources"):
            seen = set()
            for d in docs:
                name = d.metadata["source"].split("/")[-1]
                page = d.metadata.get("page", 0) + 1
                if (name, page) not in seen:
                    seen.add((name, page))
                    st.write(f"📄 {name}, page {page}")