import warnings
warnings.filterwarnings("ignore")

import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"  # Only show errors, not warnings

import streamlit as st

from rag import PDFChatbot


st.set_page_config(
    page_title= "AI PDF Chatbot",
    page_icon= "📄"
)

st.title("📄 AI PDF Chatbot") 
st.write("Upload a PDF and ask questions.")


# session state
# What is Streamlit Session State?
# Streamlit re-runs your script from top to bottom every time the user interacts with the app (clicks a button, types input, etc.). Without session state, all variables would reset each time.
# Session state is like a persistent memory that survives between reruns.
if "chatbot" not in st.session_state:
    st.session_state.chatbot = PDFChatbot()
    # What it does:
    # Checks if there's already a chatbot object stored in the session

    # If NOT, creates a new PDFChatbot() instance and stores it

    # If YES, does nothing (keeps the existing chatbot)



if "messages" not in st.session_state:
    st.session_state.messages = []


# PDF uploader
uploaded_file = st.file_uploader(
    "Upload PDF",
    type="pdf"
)

# Process PDF
if uploaded_file:

    file_path = os.path.join("uploads", uploaded_file.name)

    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    with st.spinner("Processing PDF..."):
        st.session_state.chatbot.process_pdf(file_path)

    st.success("PDF processed successfully!")

# Display chat messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.write(message["content"])


# Chat input
question = st.chat_input("Ask a question about the PDF")

if question:

    # Show user message
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.write(question)

    # Generate answer
    with st.spinner("Thinking..."):

        answer = st.session_state.chatbot.ask_question(question)

    # Show assistant message
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })

    with st.chat_message("assistant"):
        st.write(answer)