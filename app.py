import warnings
warnings.filterwarnings("ignore")

from transformers.utils import logging
logging.set_verbosity_error()

import os
import streamlit as st

from rag import PDFChatbot
from database import create_chat_session, save_message, get_messages

from langchain_core.messages import HumanMessage, AIMessage

st.set_page_config(page_title="AI PDF Chatbot", page_icon="📄")

os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.makedirs("uploads", exist_ok=True)

# ---------------- INIT ----------------
st.title("📄 AI PDF Chatbot")
st.write("Upload a PDF and ask questions.")

st.session_state.setdefault("chatbot", PDFChatbot())
st.session_state.setdefault("current_pdf", None)
st.session_state.setdefault("pdf_processed", False)

if "chat_session_id" not in st.session_state:
    st.session_state.chat_session_id = create_chat_session()
# --------------------------------------


# ---------------- PDF UPLOAD ----------------
uploaded_file = st.file_uploader("Upload PDF", type="pdf")

if uploaded_file:

    # new PDF → new session
    if uploaded_file.name != st.session_state.current_pdf:
        st.session_state.current_pdf = uploaded_file.name
        st.session_state.pdf_processed = False

        # new DB session per PDF
        st.session_state.chat_session_id = create_chat_session()

    if not st.session_state.pdf_processed:

        file_path = os.path.join("uploads", uploaded_file.name)

        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        with st.spinner("Processing PDF..."):
            st.session_state.chatbot.process_pdf(file_path)

        st.session_state.pdf_processed = True
        st.success("PDF processed successfully!")
# --------------------------------------


# ---------------- LOAD CHAT HISTORY FROM DB ----------------
db_messages = get_messages(st.session_state.chat_session_id)

for msg in db_messages:
    with st.chat_message(msg.role):
        st.write(msg.content)
# ----------------------------------------------------------


# ---------------- CHAT INPUT ----------------
question = st.chat_input(
    "Ask a question about the PDF",
    disabled=not st.session_state.pdf_processed
)

if question:

    if not uploaded_file:
        st.warning("Please upload a PDF first.")
        st.stop()

    # show + save user message
    with st.chat_message("user"):
        st.write(question)

    save_message(
        st.session_state.chat_session_id,
        "user",
        question
    )

    # build chat history from DB (IMPORTANT)
    db_messages = get_messages(st.session_state.chat_session_id)

    chat_history = []

    for msg in db_messages:
        if msg.role == "user":
            chat_history.append(HumanMessage(content=msg.content))
        else:
            chat_history.append(AIMessage(content=msg.content))

    # get answer
    with st.spinner("Thinking..."):
        try:
            answer = st.session_state.chatbot.ask_question(
                question,
                str(st.session_state.chat_session_id)
            )
        except Exception as e:
            answer = f"Error: {str(e)}"

    # show + save assistant message
    with st.chat_message("assistant"):
        st.write(answer)

    save_message(
        st.session_state.chat_session_id,
        "assistant",
        answer
    )
# --------------------------------------