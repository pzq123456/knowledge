# config.py
class RAGConfig:
    COLLECTION_NAME = "smart_gate_kb"
    EMBEDDING_MODEL_ID = "BAAI/bge-m3"
    VECTOR_NAME = "bge_vector"
    VECTOR_SIZE = 1024
    DB_PATH = "local_qdrant_db"
    MAX_ChUNK_TOKEN = 1024