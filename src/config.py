from pathlib import Path

# Project directory structure
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
HF_CACHE_DIR = PROJECT_ROOT / ".hf_cache"
REPORTS_DIR = PROJECT_ROOT / "outputs"
PLOTS_DIR = REPORTS_DIR / "plots"
DOCS_DIR = PROJECT_ROOT / "docs"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Dataset & model identifiers
DATASET_NAME = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

# Reproducibility & splitting (80% Train / 10% Validation / 10% Test)
SEED = 42
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10

# System prompt used for formatting customer support conversations
SYSTEM_PROMPT = (
    "You are a helpful, polite, and accurate e-commerce customer support assistant. "
    "Help customers with their inquiries regarding orders, payments, refunds, "
    "shipping, deliveries, invoices, and account management clearly and concisely."
)

