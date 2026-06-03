import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma

from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from langchain_classic.chains.history_aware_retriever import ( create_history_aware_retriever)

# from langchain.memory import ConversationBufferMemory

from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory, InMemoryChatMessageHistory
from langchain_core.messages import BaseMessage






load_dotenv()

store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

class PDFChatbot:
    def __init__(self):
        self.retrieval_chain = None

    


        
    
    def process_pdf(self, pdf_path):
        # load pdf
        loader = PyPDFLoader(pdf_path)

        documents = loader.load()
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


        #  Split into Chunks
        splitter = RecursiveCharacterTextSplitter(
            # Breaks the PDF into 800-character chunks
            chunk_size = 800,
            # 50 character overlap between chunks to maintain context at boundaries
            chunk_overlap = 150
        )

        # This executes the actual splitting process.
        chunks = splitter.split_documents(documents)

        # Create embeddings
        # embeddings = OpenAIEmbeddings(
        #     model = "text-embedding-3-small"
        # )
        embeddings = HuggingFaceEmbeddings(
            # model_name="sentence-transformers/all-MiniLM-L6-v2"
            model_name="sentence-transformers/all-mpnet-base-v2"
        )


        # Store embeddings in ChromaDB
        # Creates a searchable database of all chunks and their embeddings
        # Saves to ./chroma_db folder so you don't have to reprocess next time
        vectorstore = Chroma.from_documents(
            documents = chunks,
            embedding = embeddings,
            persist_directory = "./chroma_db"
        )

        # Create retriever
        # Creates a search tool that finds the top 3 most relevant chunks for any question.
        retriever = vectorstore.as_retriever(
            search_kwargs = {"k" : 3})
        
        # OpenAI LLM
        # Initialize GPT
        llm = ChatOpenAI(
            model = "gpt-4.1-mini",
            temperature = 0
        )

        contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Given chat history and latest question, rewrite it as a standalone question."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])


        history_aware_retriever = create_history_aware_retriever(
            llm,
            retriever,
            contextualize_q_prompt
        )

        # Custom Prompt
        # Defines how the LLM should answer questions using the retrieved PDF content.
        prompt = ChatPromptTemplate.from_messages([
    ("system",
     """You are a strict PDF assistant.

Rules:
- Only use context from PDF
- If not found say: "Not found in PDF"
- Do NOT guess or assume

Context:
{context}"""),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])
        # Document Chain
        # create_stuff_documents_chain() takes the retrieved document chunks,
        # combines ("stuffs") them into the {context} placeholder,
        # applies the prompt template,
        # and sends everything to the LLM.
        document_chain = create_stuff_documents_chain(
            llm = llm,
            prompt =prompt
        )

        # Retrieval Chain
        # create_retrieval_chain() combines:
        # 1. Retriever → finds relevant chunks from ChromaDB
        # 2. Document Chain → sends chunks + question to the LLM
        #
        # This creates the complete RAG pipeline.
        base_chain = create_retrieval_chain(
    history_aware_retriever,
    document_chain
)
        
        self.retrieval_chain = RunnableWithMessageHistory(
    base_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer",
)
        
       
    # Question Method - ask_question()
    # Handles user questions about the uploaded PDF.
    def ask_question(self, question, session_id):
        if not self.retrieval_chain: # Check if PDF was processed
            return "Please upload and process pdf first."
        
        # Run the complete RAG pipeline:
        # 1. Retrieve the most relevant chunks from ChromaDB.
        # 2. Insert those chunks into the prompt as context.
        # 3. Send the prompt to GPT.
        # 4. Return the generated answer.
        response = self.retrieval_chain.invoke(
    {"input": question},
    config={"configurable": {"session_id": session_id}}
)

        #  # store memory
        # self.memory.chat_memory.add_user_message(question)
        # self.memory.chat_memory.add_ai_message(response["answer"])

        return response["answer"]
    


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






