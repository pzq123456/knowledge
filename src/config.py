# config.py
class RAGConfig:
    COLLECTION_NAME = "smart_gate_kb"
    EMBEDDING_MODEL_ID = "BAAI/bge-small-zh-v1.5"
    VECTOR_NAME = "bge_vector"
    VECTOR_SIZE = 512
    DB_PATH = "local_qdrant_db"