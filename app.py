import warnings

warnings.filterwarnings("ignore")

from transformers.utils import logging

logging.set_verbosity_error()

import os
import streamlit as st

from rag import PDFChatbot
from database import (
    create_chat_session,
    get_messages,
    get_all_sessions,
    update_chat_title,
)
from langchain_core.messages import HumanMessage, AIMessage

# from database import delete_empty_sessions # created temporary
# delete_empty_sessions()

st.set_page_config(page_title="AI PDF Chatbot", page_icon="📄")

os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.makedirs("uploads", exist_ok=True)

# ---------------- INIT ----------------
st.title("📄 AI PDF Chatbot")
st.write("Upload a PDF and ask questions.")

if "chatbot" not in st.session_state:
    st.session_state.chatbot = PDFChatbot()

chatbot = st.session_state.chatbot

if st.session_state.get("selected_pdf_hash"):
    chatbot.load_vectorstore(st.session_state.selected_pdf_hash)


# minimal state (ONLY what is unavoidable in Streamlit)
# if "chat_session_id" not in st.session_state:
#     st.session_state.chat_session_id = create_chat_session()


if "chat_session_id" not in st.session_state:
    st.session_state.chat_session_id = None

if "current_pdf" not in st.session_state:
    st.session_state.current_pdf = None

if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False
# --------------------------------------


# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.header("Previous Chats")

    sessions = get_all_sessions()

    for session in sessions:
        label = session.title

        if st.button(label, key=f"chat_{session.id}"):
            st.session_state.selected_pdf_hash = session.pdf_hash
            st.session_state.chat_session_id = session.id
            st.session_state.pdf_processed = True
            st.rerun()
# -----------------------------------------


# ---------------- PDF UPLOAD ----------------
uploaded_file = st.file_uploader("Upload PDF", type="pdf")

if uploaded_file:
    if uploaded_file.name != st.session_state.current_pdf:
        st.session_state.current_pdf = uploaded_file.name
        st.session_state.pdf_processed = False

        # NEW PDF → NEW CHAT
        st.session_state.chat_session_id = None

        # st.session_state.chat_session_id = create_chat_session()

    if not st.session_state.pdf_processed:
        file_path = os.path.join("uploads", uploaded_file.name)

        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        with st.spinner("Processing PDF..."):
            pdf_hash = chatbot.process_pdf(file_path)

        st.session_state.pdf_hash = pdf_hash
        st.session_state.selected_pdf_hash = pdf_hash

        if st.session_state.chat_session_id is None:
            st.session_state.chat_session_id = create_chat_session(
                uploaded_file.name,
                pdf_hash,
            )

        st.session_state.pdf_processed = True
        st.success("PDF processed successfully!")
# --------------------------------------


# ---------------- CHAT HISTORY (DB ONLY) ----------------
db_messages = []

if st.session_state.chat_session_id:
    db_messages = get_messages(st.session_state.chat_session_id)

for msg in db_messages:
    with st.chat_message(msg.role):
        st.write(msg.content)

for msg in db_messages:
    with st.chat_message(msg.role):
        st.write(msg.content)
# ---------------------------------------------------------


# ---------------- CHAT INPUT ----------------
question = st.chat_input(
    "Ask a question about the PDF", disabled=not st.session_state.pdf_processed
)

if question:
    # ✅ Ensure session exists
    if st.session_state.chat_session_id is None:
        st.warning("Please select or upload a PDF first.")
        st.stop()

    # show user message
    with st.chat_message("user"):
        st.write(question)

    # get chat history from DB
    # db_messages = get_messages(st.session_state.chat_session_id)

    # # convert DB → messages (IMPORTANT for context)
    # chat_history = []
    # for msg in db_messages:
    #     if msg.role == "user":
    #         chat_history.append(HumanMessage(content=msg.content))
    #     else:
    #         chat_history.append(AIMessage(content=msg.content))

    # generate answer
    with st.spinner("Thinking..."):
        try:
            response_stream = chatbot.stream_answer(
                question, str(st.session_state.chat_session_id)
            )

            with st.chat_message("assistant"):
                answer = st.write_stream(response_stream)

            if len(get_messages(st.session_state.chat_session_id)) <= 2:
                title = chatbot.generate_title(question)

                update_chat_title(
                    st.session_state.chat_session_id,
                    title,
                )

                st.rerun()

        except Exception as e:
            answer = f"Error: {str(e)}"
            with st.chat_message("assistant"):
                st.error(answer)

    # save_message(st.session_state.chat_session_id, "assistant", answer)


st.sidebar.write("Current session:", st.session_state.chat_session_id)
st.sidebar.write("Messages count:", len(get_messages(st.session_state.chat_session_id)))
