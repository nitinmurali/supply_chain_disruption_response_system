import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / os.getenv("DATA_DIR", "datasets")
CHROMA_PERSIST_DIR = PROJECT_ROOT / os.getenv("CHROMA_PERSIST_DIR", "chroma_db")

# LLM provider settings (supports OpenAI-compatible APIs like Groq)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "")  # e.g. https://api.groq.com/openai/v1
LLM_API_KEY = os.getenv("LLM_API_KEY", "") or os.getenv("OPENAI_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "") or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_VERIFY_SSL = os.getenv("OPENAI_VERIFY_SSL", "true").lower() not in ("false", "0", "no")

# Backward-compat aliases
OPENAI_API_KEY = LLM_API_KEY
OPENAI_MODEL = LLM_MODEL

# Data
MAX_ORDERS = int(os.getenv("MAX_ORDERS", "10000"))

# Embedding model (runs locally via sentence-transformers)
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

# Dataset file names (Olist)
DATASET_FILES = {
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "product_category_name_translation": "product_category_name_translation.csv",
}

# Product categories considered heavy/bulky
HEAVY_BULKY_CATEGORIES = [
    "furniture", "garden_tools", "home_appliances", "home_appliances_2",
    "office_furniture", "kitchen_dining_laundry_garden_furniture",
    "bed_bath_table", "housewares", "large_appliances",
    "air_conditioning", "construction_tools_construction",
    "furniture_decor", "furniture_living_room", "furniture_bedroom",
    "furniture_mattress_and_upholstery",
]
