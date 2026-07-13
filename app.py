import warnings

warnings.filterwarnings("ignore")

# from transformers.utils import logging

# logging.set_verbosity_error()

import os
import time
import streamlit as st

from rag import PDFChatbot, delete_vectorstore
from database import (
    create_chat_session,
    get_messages,
    get_all_sessions,
    update_chat_title,
    delete_chat,
    is_pdf_hash_used,
)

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


# ---------------- Session State ----------------

if "chat_session_id" not in st.session_state:
    st.session_state.chat_session_id = None

if "delete_confirm" not in st.session_state:
    st.session_state.delete_confirm = None

if "current_pdf" not in st.session_state:
    st.session_state.current_pdf = None

if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False

if "selected_pdf_hashes" not in st.session_state:
    st.session_state.selected_pdf_hashes = None

# Load vectorstore for previously selected chat
if st.session_state.selected_pdf_hashes and chatbot.retrieval_chain is None:
    try:
        chatbot.load_vectorstores(st.session_state.selected_pdf_hashes)
        st.session_state.pdf_processed = True
    except Exception as e:
        st.error(str(e))

# --------------------------------------


# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.header("Previous Chats")

    try:
        sessions = get_all_sessions()
    except Exception as e:
        st.error(str(e))
        sessions = []

    for session in sessions:
        col1, col2 = st.columns([5, 1])

        with col1:
            if st.button(session.title, key=f"chat_{session.id}"):
                st.session_state.chat_session_id = session.id
                st.session_state.selected_pdf_hashes = [
                    pdf.pdf_hash for pdf in session.pdfs
                ]
                st.session_state.current_pdf = [pdf.pdf_name for pdf in session.pdfs]
                st.session_state.pdf_processed = True

                st.rerun()

        with col2:
            if st.button("🗑️", key=f"delete_{session.id}"):
                st.session_state.delete_confirm = session.id

        # Confirmation outside columns
        if st.session_state.get("delete_confirm") == session.id:
            st.warning(f"Delete '{session.title}'?")

            confirm_col1, confirm_col2 = st.columns(2)

            with confirm_col1:
                if st.button("Delete", key=f"confirm_{session.id}"):
                    pdf_hashes = [pdf.pdf_hash for pdf in session.pdfs]
                    session_id = session.id

                    try:
                        delete_chat(session_id)

                        for pdf_hash in pdf_hashes:
                            if not is_pdf_hash_used(pdf_hash):
                                chatbot.clear_vectorstores()
                                delete_vectorstore(pdf_hash)

                    except Exception as e:
                        st.error(str(e))

                    for pdf_hash in pdf_hashes:
                        if not is_pdf_hash_used(pdf_hash):
                            chatbot.clear_vectorstores()
                            time.sleep(1)
                            delete_vectorstore(pdf_hash)

                    if st.session_state.get("chat_session_id") == session_id:
                        st.session_state.chat_session_id = None
                        st.session_state.selected_pdf_hashes = None
                        st.session_state.current_pdf = None
                        st.session_state.pdf_processed = False

                    st.session_state.delete_confirm = None

                    st.rerun()

            with confirm_col2:
                if st.button("Cancel", key=f"cancel_{session.id}"):
                    st.session_state.delete_confirm = None
                    st.rerun()

# -----------------------------------------


# ---------------- PDF UPLOAD ----------------
uploaded_files = st.file_uploader(
    "Upload PDFs",
    type="pdf",
    accept_multiple_files=True,
)


if uploaded_files:
    uploaded_pdf_names = [file.name for file in uploaded_files]
    # New upload = new chat
    if uploaded_pdf_names != st.session_state.current_pdf:
        st.session_state.current_pdf = uploaded_pdf_names
        st.session_state.pdf_processed = False
        st.session_state.chat_session_id = None
        st.session_state.selected_pdf_hashes = None

    if not st.session_state.pdf_processed:
        file_paths = []

        for uploaded_file in uploaded_files:
            file_path = os.path.join("uploads", uploaded_file.name)

            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            file_paths.append(file_path)

        try:

            result = chatbot.process_pdfs(file_paths)

            # st.session_state.selected_pdf_hash = pdf_hash

            st.session_state.pdf_hashes = result["pdf_hashes"]
            st.session_state.pdf_names = result["pdf_names"]

            st.session_state.chat_session_id = create_chat_session(
                result["pdf_names"],
                result["pdf_hashes"],
            )

            st.session_state.selected_pdf_hashes = result["pdf_hashes"]

            st.session_state.pdf_processed = True
            # st.success(f"{len(uploaded_files)} PDFs processed successfully!")
            st.rerun()

        except Exception as e:
            st.error(str(e))
# --------------------------------------


# ---------------- CHAT HISTORY (DB ONLY) ----------------
db_messages = []

if st.session_state.chat_session_id is not None:
    db_messages = get_messages(st.session_state.chat_session_id)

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

    # generate answer
    with st.spinner("Thinking..."):
        try:
            response_stream = chatbot.stream_answer(
                question, str(st.session_state.chat_session_id)
            )

            with st.chat_message("assistant"):
                answer = st.write_stream(response_stream)

                if chatbot.last_pages:
                    pages = ", ".join(f"Page {p}" for p in chatbot.last_pages)
                    st.caption(f"📄 Sources: {pages}")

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
                st.error("Unable to generate a response. Please try again.")

    # save_message(st.session_state.chat_session_id, "assistant", answer)


st.sidebar.write("Current session:", st.session_state.chat_session_id)
if st.session_state.chat_session_id:
    st.sidebar.write(
        "Messages:",
        len(get_messages(st.session_state.chat_session_id)),
    )
