import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader

# from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma

from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from langchain_classic.chains.history_aware_retriever import (
    create_history_aware_retriever,
)

# from langchain.memory import ConversationBufferMemory

from langchain_core.runnables.history import RunnableWithMessageHistory

# from huggingface_hub import login

from database import get_session_history

import hashlib

import shutil

import gc

import time


import pickle

from langchain_community.retrievers import BM25Retriever

from langchain_classic.retrievers import EnsembleRetriever

from langchain_classic.retrievers import MergerRetriever

load_dotenv()

# hf_token = os.getenv("HF_TOKEN")

# if hf_token:
#     login(hf_token)


class PDFChatbot:
    def _get_llm(self, streaming=False):
        return ChatOpenAI(
            model="gpt-4.1-mini",
            temperature=0,
            streaming=streaming,
        )

    def _build_chain(self, retriever):
        """Create the complete history-aware RAG chain."""

        self.retriever = retriever  # <-- Add this line

        # print("Retriever used:", type(self.retriever))

        llm = self._get_llm(streaming=True)

        contextualize_q_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Given chat history and latest question, rewrite it as a standalone question.",
                ),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )

        history_aware_retriever = create_history_aware_retriever(
            llm, retriever, contextualize_q_prompt
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """
                        You are a PDF assistant.

                        Rules:
                        - Use only PDF context.
                        - Use chat history only for resolving references
                        such as he/she/it/that.
                        - Never invent information.
                        - If not found, respond:
                        'Not found in the PDF.'

                        Context:
                        {context}
                        """,
                ),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )

        document_chain = create_stuff_documents_chain(llm, prompt)

        base_chain = create_retrieval_chain(history_aware_retriever, document_chain)

        self.retrieval_chain = RunnableWithMessageHistory(
            base_chain,
            get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer",
        )
        # print(type(retriever))

    def __init__(self):
        self.retrieval_chain = None

        self.pdf_hash = None

        self.last_pages = []

        self.vectorstores = []

        self.retriever = None

        # self.embeddings = HuggingFaceEmbeddings(
        #     model_name="sentence-transformers/all-mpnet-base-v2"
        # )
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    def clear_vectorstores(self):
        self.vectorstores.clear()
        self.retriever = None
        self.retrieval_chain = None
        gc.collect()

    def _process_single_pdf(self, pdf_path):
        """
        Process a single PDF:
        - Generate hash
        - Load existing Chroma OR create new one
        - Load chunks for BM25
        - Return vectorstore and chunks
        """

        # Generate PDF hash
        with open(pdf_path, "rb") as f:
            pdf_hash = hashlib.md5(f.read()).hexdigest()

        persist_dir = f"./chroma_db/{pdf_hash}"
        chunks_file = os.path.join(persist_dir, "chunks.pkl")

        # Existing PDF
        if os.path.exists(persist_dir) and os.path.exists(chunks_file):

            vectorstore = Chroma(
                persist_directory=persist_dir,
                embedding_function=self.embeddings,
            )

            self.vectorstores.append(vectorstore)

            with open(chunks_file, "rb") as f:
                chunks = pickle.load(f)

            # print(f"Loaded existing vector DB: {pdf_hash}")

            return {
                "pdf_hash": pdf_hash,
                "pdf_name": os.path.basename(pdf_path),
                "vectorstore": vectorstore,
                "chunks": chunks,
            }

        # New PDF
        loader = PyPDFLoader(pdf_path)

        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150,
        )

        chunks = splitter.split_documents(documents)

        vectorstore = Chroma.from_documents(
            chunks,
            self.embeddings,
            persist_directory=persist_dir,
        )

        self.vectorstores.append(vectorstore)

        os.makedirs(persist_dir, exist_ok=True)

        # Save chunks for BM25
        with open(os.path.join(persist_dir, "chunks.pkl"), "wb") as f:
            pickle.dump(chunks, f)

        # print(f"Created vector DB: {pdf_hash}")

        return {
            "pdf_hash": pdf_hash,
            "pdf_name": os.path.basename(pdf_path),
            "vectorstore": vectorstore,
            "chunks": chunks,
        }

    def process_pdf(self, pdf_path):
        # load pdf
        with open(pdf_path, "rb") as f:
            pdf_hash = hashlib.md5(f.read()).hexdigest()
        # loader = PyPDFLoader(pdf_path)

        self.pdf_hash = pdf_hash

        persist_dir = f"./chroma_db/{pdf_hash}"

        if os.path.exists(persist_dir):
            vectorstore = Chroma(
                persist_directory=persist_dir,
                embedding_function=self.embeddings,
            )

            # Load chunks for BM25
            with open(os.path.join(persist_dir, "chunks.pkl"), "rb") as f:
                chunks = pickle.load(f)

            retriever = self._create_hybrid_retriever(vectorstore, chunks)

            self._build_chain(retriever)

            return pdf_hash

        # First time seeing this PDF → process it
        loader = PyPDFLoader(pdf_path)

        documents = loader.load()

        #  Split into Chunks
        splitter = RecursiveCharacterTextSplitter(
            # Breaks the PDF into 800-character chunks
            chunk_size=800,
            # 50 character overlap between chunks to maintain context at boundaries
            chunk_overlap=150,
        )

        # This executes the actual splitting process.
        chunks = splitter.split_documents(documents)

        vectorstore = Chroma.from_documents(
            chunks,
            self.embeddings,
            persist_directory=persist_dir,
        )

        os.makedirs(persist_dir, exist_ok=True)

        # Save chunks for BM25
        with open(os.path.join(persist_dir, "chunks.pkl"), "wb") as f:
            pickle.dump(chunks, f)

        retriever = self._create_hybrid_retriever(vectorstore, chunks)

        self._build_chain(retriever)

        return self.pdf_hash

    def process_pdfs(self, pdf_paths):
        """
        Process multiple PDFs and build one hybrid retriever.
        """

        try:

            self.pdf_hashes = []
            self.pdf_names = []

            vectorstores = []
            all_chunks = []

            for pdf_path in pdf_paths:

                pdf_data = self._process_single_pdf(pdf_path)

                self.pdf_hashes.append(pdf_data["pdf_hash"])
                self.pdf_names.append(pdf_data["pdf_name"])

                vectorstores.append(pdf_data["vectorstore"])
                all_chunks.extend(pdf_data["chunks"])

            # Save references for cleanup
            self.vectorstores = vectorstores

            retriever = self._create_hybrid_retriever(
                vectorstores,
                all_chunks,
            )

            self._build_chain(retriever)

            # print(f"Loaded {len(self.pdf_names)} PDFs")

            return {
                "pdf_hashes": self.pdf_hashes,
                "pdf_names": self.pdf_names,
            }

        except FileNotFoundError:
            raise Exception("One or more uploaded PDF files could not be found.")

        except Exception as e:
            raise Exception(f"Failed to process PDF(s): {e}")

    def load_vectorstores(self, pdf_hashes):

        vectorstores = []
        all_chunks = []

        self.pdf_hashes = pdf_hashes

        for pdf_hash in pdf_hashes:

            persist_dir = f"./chroma_db/{pdf_hash}"

            if not os.path.exists(persist_dir):
                continue

            vectorstore = Chroma(
                persist_directory=persist_dir,
                embedding_function=self.embeddings,
            )

            vectorstores.append(vectorstore)

            with open(os.path.join(persist_dir, "chunks.pkl"), "rb") as f:
                chunks = pickle.load(f)

            all_chunks.extend(chunks)

        if not vectorstores:
            raise ValueError("No vectorstores found.")

        retriever = self._create_hybrid_retriever(
            vectorstores,
            all_chunks,
        )

        self._build_chain(retriever)

    def stream_answer(self, question, session_id):

        try:
            if not self.retrieval_chain:
                yield "Please upload and process PDF first."
                return

                # ---------- DEBUG ----------
            # print("Retriever type:", type(self.retriever))

            # docs = self.retriever.invoke(question)

            # print(f"Retrieved {len(docs)} documents")

            # for i, doc in enumerate(docs):
            #     print(f"\nDocument {i + 1}")
            #     print("Page:", doc.metadata.get("page", 0) + 1)
            #     print(doc.page_content[:200])

            retrieved_docs = []

            for chunk in self.retrieval_chain.stream(
                {"input": question},
                config={"configurable": {"session_id": session_id}},
            ):
                if "context" in chunk:
                    retrieved_docs = chunk["context"]
                # print(chunk)  # <-- add this
                if "answer" in chunk:
                    yield chunk["answer"]

            # 👇 PLACE IT HERE
            self.last_pages = sorted(
                {doc.metadata.get("page", 0) + 1 for doc in retrieved_docs}
            )

            # print("Retrieved pages:", self.last_pages)

        except Exception as e:
            raise Exception(f"Failed to generate answer: {e}")

    def generate_title(self, question):

        llm = self._get_llm(streaming=True)

        prompt = f"""
Generate a concise title for this conversation.

Requirements:
- Maximum 5 words
- No quotation marks
- No punctuation
- Use title case

First user question:

{question}

Return only the title.
"""

        return llm.invoke(prompt).content.strip()

    def _create_hybrid_retriever(self, vectorstores, chunks):
        """
        Create one hybrid retriever across all PDFs.
        """

        vector_retrievers = []

        for vectorstore in vectorstores:
            vector_retrievers.append(
                vectorstore.as_retriever(
                    search_type="mmr",
                    search_kwargs={
                        "k": 3,
                        "fetch_k": 15,
                    },
                )
            )

        bm25_retriever = BM25Retriever.from_documents(chunks)
        bm25_retriever.k = 3

        weights = [0.7 / len(vector_retrievers)] * len(vector_retrievers) + [0.3]

        hybrid_retriever = EnsembleRetriever(
            retrievers=vector_retrievers + [bm25_retriever],
            weights=weights,
        )

        # print("✅ Hybrid Retriever Created")

        return hybrid_retriever


def delete_vectorstore(pdf_hash):

    path = f"./chroma_db/{pdf_hash}"

    if os.path.exists(path):
        import gc
        import time

        gc.collect()
        time.sleep(2)

        try:
            shutil.rmtree(path)
            print(f"Deleted vectorstore: {pdf_hash}")

        except PermissionError:
            print(f"Could not delete {pdf_hash}. " "Vectorstore is still in use.")


# What happens when you ask a question:
#
# 1. Verify that a PDF has already been processed.
#
# 2. The retriever searches ChromaDB and finds the
#    3 most relevant chunks for the question.
#
# 3. The retrieved chunks are inserted into the
#    prompt as the {context}.
#
# 4. The question is inserted into the prompt as
#    the {input}.
#
# 5. GPT receives:
#       - Retrieved context
#       - User question
#
# 6. GPT generates an answer based on the PDF content.
#
# 7. The answer is returned through:
#
#       response["answer"]
#
# This process is called Retrieval-Augmented Generation (RAG).


# documents = loader.load()
# converts each page into a document object
# Each Document contains:
# Document(
# page_content="The actual text content of the page...",
# metadata={
#     "source": "manual.pdf",
#     "page": 1,
#     "page_number": 1
# }
# )

# Why is this necessary?
# Raw PDF files are complex (contain fonts, images, layouts, etc.). loader.load() simplifies this by:

# Extracting just the text you care about

# Organizing it by page for easier processing

# Creating a standard format that LangChain tools understand

# Without this step, you'd have to manually:

# Open the PDF file

# Parse the complex PDF structure

# Extract text page by page

# Track which text came from which page
