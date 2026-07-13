from sqlalchemy import (
    create_engine,
    Column,
    Integer,
    String,
    Text,
    ForeignKey,
    DateTime,
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker, Session

from datetime import datetime

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import AIMessage, HumanMessage

from sqlalchemy.orm import joinedload

DATABASE_URL = "sqlite:///chat_history.db"

engine = create_engine(DATABASE_URL)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


class ChatSession(Base):
    __tablename__ = "chat_sessions"

    id = Column(Integer, primary_key=True, index=True)

    title = Column(String, default="New Chat")

    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    messages = relationship(
        "ChatMessage", back_populates="session", cascade="all, delete-orphan"
    )

    pdfs = relationship(
        "SessionPDF",
        back_populates="session",
        cascade="all, delete-orphan",
    )


class SessionPDF(Base):
    __tablename__ = "session_pdfs"

    id = Column(Integer, primary_key=True)

    session_id = Column(
        Integer,
        ForeignKey("chat_sessions.id"),
        nullable=False,
    )

    pdf_name = Column(String, nullable=False)

    pdf_hash = Column(String, nullable=False)

    session = relationship("ChatSession", back_populates="pdfs")


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True)

    pdf_name = Column(String)

    session_id = Column(Integer, ForeignKey("chat_sessions.id"))

    role = Column(String)

    content = Column(Text)

    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    session = relationship("ChatSession", back_populates="messages")


# ----------------------------
# Helper Functions
# ----------------------------


def create_chat_session(pdf_names, pdf_hashes):
    db = SessionLocal()

    # Create the chat session
    chat = ChatSession(title="New Chat")

    db.add(chat)
    db.commit()
    db.refresh(chat)

    # Add all PDFs linked to this session
    for pdf_name, pdf_hash in zip(pdf_names, pdf_hashes):
        session_pdf = SessionPDF(
            session_id=chat.id,
            pdf_name=pdf_name,
            pdf_hash=pdf_hash,
        )

        db.add(session_pdf)

    db.commit()

    chat_id = chat.id  # Save before closing

    db.close()

    return chat_id


def save_message(session_id, role, content):
    print(f"Saving to session {session_id}: {role}")

    db = SessionLocal()

    message = ChatMessage(session_id=session_id, role=role, content=content)

    db.add(message)

    db.commit()

    db.close()


def get_messages(session_id):
    print(f"Loading messages for session {session_id}")

    db = SessionLocal()

    messages = db.query(ChatMessage).filter(ChatMessage.session_id == session_id).all()

    db.close()

    return messages


def get_all_sessions():

    db = SessionLocal()

    sessions = (
        db.query(ChatSession)
        .options(joinedload(ChatSession.pdfs))
        .order_by(ChatSession.created_at.desc())
        .all()
    )

    db.close()

    return sessions


Base.metadata.create_all(bind=engine)


def update_chat_title(session_id, title):
    db = SessionLocal()

    session = db.query(ChatSession).filter(ChatSession.id == session_id).first()

    if session:
        session.title = title
        db.commit()

    db.close()


def delete_chat(session_id):
    db = SessionLocal()

    try:
        chat = (
            db.query(ChatSession)
            .options(joinedload(ChatSession.pdfs))
            .filter(ChatSession.id == session_id)
            .first()
        )

        if not chat:
            return []

        pdf_hashes = [pdf.pdf_hash for pdf in chat.pdfs]

        db.delete(chat)
        db.commit()

        return pdf_hashes

    finally:
        db.close()


def is_pdf_hash_used(pdf_hash):

    db = SessionLocal()

    try:
        count = db.query(ChatSession).filter(SessionPDF.pdf_hash == pdf_hash).count()

        return count > 0

    finally:
        db.close()


class SQLChatHistory(BaseChatMessageHistory):
    def __init__(self, session_id):
        self.session_id = session_id

    @property
    def messages(self):
        db_messages = get_messages(self.session_id)

        history = []
        for msg in db_messages:
            if msg.role == "user":
                history.append(HumanMessage(content=msg.content))
            else:
                history.append(AIMessage(content=msg.content))

        return history

    def add_message(self, message):
        print("DEBUG saving message:", message)  # 👈 IMPORTANT

        if isinstance(message, HumanMessage):
            save_message(self.session_id, "user", message.content)
        else:
            save_message(self.session_id, "assistant", message.content)

    def clear(self):
        pass


def get_session_history(session_id: str):
    return SQLChatHistory(session_id)


# def delete_empty_sessions(): #creted temporary
#     db = SessionLocal()

#     sessions = db.query(ChatSession).all()

#     for session in sessions:
#         if len(session.messages) == 0:
#             db.delete(session)

#     db.commit()
#     db.close()
