import os

class RAGConfig:
    COLLECTION_NAME = "smart_gate_kb"

    EMBEDDING_API_URL = os.getenv("EMBEDDING_API_URL", "http://127.0.0.1:8080/embed")
    QDRANT_HOST = os.getenv("QDRANT_HOST", "http://127.0.0.1:6333")
    
    EMBEDDING_MODEL_ID = "BAAI/bge-m3"
    VECTOR_NAME = "bge_vector"
    VECTOR_SIZE = 1024
    DB_PATH = "local_qdrant_db"
    MAX_ChUNK_TOKEN = 1024