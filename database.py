from sqlalchemy import (create_engine, Column, Integer, String, Text, ForeignKey, DateTime)
from sqlalchemy.orm import (declarative_base, relationship, sessionmaker)

from datetime import datetime

DATABASE_URL = "sqlite:///chat_history.db"

engine = create_engine(DATABASE_URL)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

class ChatSession(Base):
    __tablename__ = "chat_sessions"

    id = Column(Integer, primary_key=True, index=True)

    title = Column(String, default="New Chat")

    created_at = Column(
    DateTime,
    default=datetime.utcnow,
    nullable=False
)

    messages = relationship("ChatMessage", back_populates="session",  cascade="all, delete-orphan")


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True)

    session_id = Column(
        Integer,
        ForeignKey("chat_sessions.id")
    )

    role = Column(String)

    content = Column(Text)

    created_at = Column(
    DateTime,
    default=datetime.utcnow,
    nullable=False
)

    session = relationship("ChatSession", back_populates="messages")


# ----------------------------
# Helper Functions
# ----------------------------

def create_chat_session():
    db = SessionLocal()

    chat = ChatSession()

    db.add(chat)

    db.commit()

    db.refresh(chat)

    db.close()

    return chat.id

def save_message(
session_id,
role,
content
):
    db = SessionLocal()

    message = ChatMessage(
        session_id=session_id,
        role=role,
        content=content
    )

    db.add(message)

    db.commit()

    db.close()
    

def get_messages(session_id):

    db = SessionLocal()

    messages = db.query(ChatMessage).filter(
        ChatMessage.session_id == session_id
    ).all()

    db.close()

    return messages


Base.metadata.create_all(bind=engine)