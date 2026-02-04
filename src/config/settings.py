import os

# ========= PROJECT ROOT =========
PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../")
)

# ========= DATA =========
RAW_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "rag_source")

# ========= ARTIFACTS =========
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts", "vector_store")

FAISS_INDEX_PATH = os.path.join(ARTIFACTS_DIR, "faiss_index.idx")
TEXT_CHUNKS_PATH = os.path.join(ARTIFACTS_DIR, "chunks.pkl")

# ========= EMBEDDINGS =========
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBED_BATCH_SIZE = 64

# ========= CHUNKING =========
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# ========= LLM =========
USE_SMALL_MODEL = True
FORCE_CPU = False   #  for testing 7B on CPU only

SMALL_MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0" #dev only
#LLM_MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
#LLM_MODEL_PATH = "Sumanth4/Llama-2-7b-Medical-QA-LoRA"
# ========= LLM =========
FINE_TUNED_MODEL_DIR = os.path.join(
    PROJECT_ROOT,
    "artifacts",
    "fine_tuned_model"
)

# ensure directories exist
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
