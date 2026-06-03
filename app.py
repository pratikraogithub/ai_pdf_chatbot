import warnings
warnings.filterwarnings("ignore")

from transformers.utils import logging
logging.set_verbosity_error()

import os
import streamlit as st
from rag import PDFChatbot

from database import (
    create_chat_session,
    save_message,
    get_messages
)

from langchain_core.messages import (
    HumanMessage,
    AIMessage
)

st.set_page_config(page_title="AI PDF Chatbot", page_icon="📄")

os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.makedirs("uploads", exist_ok=True)

# ---------------- SESSION STATE INIT ----------------
st.session_state.setdefault("messages", [])
st.session_state.setdefault("chatbot", PDFChatbot())
st.session_state.setdefault("current_pdf", None)
st.session_state.setdefault("pdf_processed", False)

if "chat_session_id" not in st.session_state:
    st.session_state.chat_session_id = create_chat_session()
# ----------------------------------------------------

# Load chat history from database once
if st.session_state.messages == []:

    db_messages = get_messages(
        st.session_state.chat_session_id
    )

    for msg in db_messages:
        st.session_state.messages.append({
            "role": msg.role,
            "content": msg.content
        })


st.title("📄 AI PDF Chatbot")
st.write("Upload a PDF and ask questions.")

# Sidebar (NOW SAFE)
with st.sidebar:
    st.header("Questions Asked")

    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.write(f"• {msg['content']}")

# PDF uploader
uploaded_file = st.file_uploader("Upload PDF", type="pdf")

# Process PDF
if uploaded_file:

    if uploaded_file.name != st.session_state.current_pdf:
        st.session_state.current_pdf = uploaded_file.name
        st.session_state.pdf_processed = False
        st.session_state.messages = []

    if not st.session_state.pdf_processed:

        file_path = os.path.join("uploads", uploaded_file.name)

        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        with st.spinner("Processing PDF..."):
            st.session_state.chatbot.process_pdf(file_path)

        st.session_state.pdf_processed = True
        st.success("PDF processed successfully!")

# Chat history display
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# Chat input
question = st.chat_input(
    "Ask a question about the PDF",
    disabled=not st.session_state.pdf_processed
)

if question:

    if not uploaded_file:
        st.warning("Please upload a PDF first.")
        st.stop()

    st.session_state.messages.append({
    "role": "user",
    "content": question
})

    save_message(
        st.session_state.chat_session_id,
        "user",
        question
    )

    with st.chat_message("user"):
        st.write(question)

    with st.spinner("Thinking..."):

        history = []

        for msg in st.session_state.messages:

            if msg["role"] == "user":
                history.append(
                    HumanMessage(
                        content=msg["content"]
                    )
                )

            elif msg["role"] == "assistant":
                history.append(
                    AIMessage(
                        content=msg["content"]
                    )
                )

        try:
            answer = st.session_state.chatbot.ask_question(
                question,
                history
            )

        except Exception as e:
            answer = f"Error: {str(e)}"

    st.session_state.messages.append({
    "role": "assistant",
    "content": answer
})

    save_message(
        st.session_state.chat_session_id,
        "assistant",
        answer
    )

    with st.chat_message("assistant"):
        st.write(answer)