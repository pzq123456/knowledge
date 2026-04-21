import hashlib
import uuid

def generate_stable_id(content: str, file_name: str) -> str:
    """生成基于内容的稳定 UUID"""
    seed = f"{file_name}_{content}"
    hash_hex = hashlib.md5(seed.encode("utf-8")).hexdigest()
    return str(uuid.UUID(hash_hex))