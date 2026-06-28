# SQLAlchemy models (single file)

from sqlalchemy import (
    create_engine,
    Column,
    Integer,
    String,
    Float,
    Text
)
from sqlalchemy.orm import declarative_base, sessionmaker

# ==========================================================
# Database Configuration
# ==========================================================
DATABASE_URL = "sqlite:///./saas_platform.db"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False}
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

Base = declarative_base()


# ==========================================================
# User Model
# ==========================================================
class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100))
    email = Column(String(100), unique=True)


# ==========================================================
# Memory Model
# ==========================================================
class Memory(Base):
    __tablename__ = "memory"

    id = Column(Integer, primary_key=True, index=True)
    data = Column(Text)


# ==========================================================
# Product Model
# ==========================================================
class Product(Base):
    __tablename__ = "products"

    id = Column(Integer, primary_key=True, index=True)
    product_name = Column(String(200))
    demand_score = Column(Integer)
    competition = Column(String(50))
    margin = Column(String(50))


# ==========================================================
# Review Model
# ==========================================================
class Review(Base):
    __tablename__ = "reviews"

    id = Column(Integer, primary_key=True, index=True)
    review_text = Column(Text)
    sentiment = Column(String(50))
    issue = Column(String(100))


# ==========================================================
# Pricing Model
# ==========================================================
class Pricing(Base):
    __tablename__ = "pricing"

    id = Column(Integer, primary_key=True, index=True)
    current_price = Column(Float)
    competitor_price = Column(Float)
    recommended_price = Column(Float)


# ==========================================================
# Analytics Model
# ==========================================================
class Analytics(Base):
    __tablename__ = "analytics"

    id = Column(Integer, primary_key=True, index=True)
    revenue = Column(Float)
    orders = Column(Integer)


# ==========================================================
# Create Tables
# ==========================================================
Base.metadata.create_all(bind=engine)


# ==========================================================
# Test
# ==========================================================
if __name__ == "__main__":

    db = SessionLocal()

    user = User(
        name="Nandini",
        email="nandini@gmail.com"
    )

    db.add(user)
    db.commit()

    users = db.query(User).all()

    print("\nUsers Table")
    for u in users:
        print(u.id, u.name, u.email)

    db.close()

    print("\nDatabase and tables created successfully.")