
import os
import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import groq
from langsmith import traceable

st.set_page_config(page_title="Chat with PDF", page_icon="📄")
st.title("📄 Chat with your PDF")
st.write("Upload a PDF and ask questions about it!")

os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "pdf-rag-monitor"
os.environ["LANGCHAIN_API_KEY"] = st.secrets["LANGCHAIN_API_KEY"]
os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "messages" not in st.session_state:
    st.session_state.messages = []

@traceable(name="pdf-rag-query")
def ask_question(question):
    client_groq = groq.Groq(api_key=os.getenv("GROQ_API_KEY"))
    results = st.session_state.vector_store.similarity_search(question, k=3)
    context = "\n\n".join([r.page_content for r in results])
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant. Answer only using the PDF context provided."
        }
    ]
    for old_q, old_a in st.session_state.chat_history:
        messages.append({"role": "user", "content": old_q})
        messages.append({"role": "assistant", "content": old_a})
    messages.append({
        "role": "user",
        "content": f"Context from PDF:\n{context}\n\nQuestion: {question}"
    })
    response = client_groq.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=messages
    )
    answer = response.choices[0].message.content
    st.session_state.chat_history.append((question, answer))
    return answer

uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file is not None:
    if st.session_state.vector_store is None:
        with st.spinner("Processing your PDF..."):
            reader = PdfReader(uploaded_file)
            full_text = ""
            for page in reader.pages:
                full_text += page.extract_text()
            splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
            chunks = splitter.split_text(full_text)
            embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            st.session_state.vector_store = FAISS.from_texts(chunks, embeddings)
        st.success(f"✅ PDF processed! {len(chunks)} chunks created.")

    st.subheader("💬 Ask questions about your PDF")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    question = st.chat_input("Ask a question about your PDF...")

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = ask_question(question)
            st.write(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})
