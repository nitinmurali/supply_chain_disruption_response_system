"""Load and preprocess the Olist dataset into a unified orders DataFrame."""

from __future__ import annotations

import pandas as pd

from src.config import DATA_DIR, DATASET_FILES, MAX_ORDERS, HEAVY_BULKY_CATEGORIES


def _read(name: str) -> pd.DataFrame:
    path = DATA_DIR / DATASET_FILES[name]
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run `python -m src.download_dataset` first."
        )
    return pd.read_csv(path)


def load_and_merge() -> pd.DataFrame:
    """Load orders, items, products, sellers, and customers; merge into one DataFrame.

    Returns a DataFrame with one row per order-item, capped at MAX_ORDERS unique orders.
    """
    orders = _read("orders")
    items = _read("order_items")
    products = _read("products")
    sellers = _read("sellers")
    customers = _read("customers")
    cat_translation = _read("product_category_name_translation")

    # Filter to recent / active orders (shipped, delivered, or processing)
    active_statuses = ["delivered", "shipped", "processing", "invoiced", "created", "approved"]
    orders = orders[orders["order_status"].isin(active_statuses)].copy()

    # Sort by purchase date descending and take the most recent MAX_ORDERS orders
    orders["order_purchase_timestamp"] = pd.to_datetime(
        orders["order_purchase_timestamp"], errors="coerce"
    )
    orders = orders.sort_values("order_purchase_timestamp", ascending=False)
    recent_order_ids = orders["order_id"].unique()[:MAX_ORDERS]
    orders = orders[orders["order_id"].isin(recent_order_ids)]

    # Merge order items
    df = orders.merge(items, on="order_id", how="inner")

    # Merge products
    df = df.merge(products, on="product_id", how="left")

    # Translate category names to English
    cat_map = dict(
        zip(cat_translation["product_category_name"],
            cat_translation["product_category_name_english"])
    )
    df["product_category_english"] = df["product_category_name"].map(cat_map).fillna(
        df["product_category_name"]
    )

    # Merge sellers
    df = df.merge(sellers, on="seller_id", how="left", suffixes=("", "_seller"))

    # Merge customers
    df = df.merge(customers, on="customer_id", how="left", suffixes=("", "_customer"))

    # Compute SLA days
    df["order_estimated_delivery_date"] = pd.to_datetime(
        df["order_estimated_delivery_date"], errors="coerce"
    )
    df["original_sla_days"] = (
        df["order_estimated_delivery_date"] - df["order_purchase_timestamp"]
    ).dt.days

    # Flag heavy/bulky
    df["is_heavy_bulky"] = df["product_category_english"].isin(HEAVY_BULKY_CATEGORIES)

    # Rename seller geo columns for clarity
    df = df.rename(columns={
        "seller_city": "seller_city",
        "seller_state": "seller_state",
        "customer_city": "customer_city",
        "customer_state": "customer_state",
    })

    print(f"Loaded {df['order_id'].nunique()} unique orders, {len(df)} order-item rows.")
    return df


def build_order_documents(df: pd.DataFrame) -> list[dict]:
    """Convert each order-item row into a text document + metadata for the vector store.

    Returns list of dicts with keys: id, text, metadata.
    """
    docs: list[dict] = []
    for _, row in df.iterrows():
        text_parts = [
            f"Order {row['order_id']}",
            f"Status: {row.get('order_status', 'unknown')}",
            f"Seller in {row.get('seller_city', '?')}, {row.get('seller_state', '?')}",
            f"Customer in {row.get('customer_city', '?')}, {row.get('customer_state', '?')}",
            f"Product category: {row.get('product_category_english', 'unknown')}",
            f"Product weight: {row.get('product_weight_g', 0):.0f}g",
            f"Price: R${row.get('price', 0):.2f}",
            f"Freight: R${row.get('freight_value', 0):.2f}",
            f"SLA days: {row.get('original_sla_days', '?')}",
            f"Heavy/Bulky: {'Yes' if row.get('is_heavy_bulky') else 'No'}",
            f"Purchased: {row.get('order_purchase_timestamp', '?')}",
            f"Estimated delivery: {row.get('order_estimated_delivery_date', '?')}",
        ]
        text = " | ".join(text_parts)

        metadata = {
            "order_id": str(row.get("order_id", "")),
            "customer_id": str(row.get("customer_id", "")),
            "seller_id": str(row.get("seller_id", "")),
            "product_id": str(row.get("product_id", "")),
            "seller_city": str(row.get("seller_city", "")).lower(),
            "seller_state": str(row.get("seller_state", "")).lower(),
            "customer_city": str(row.get("customer_city", "")).lower(),
            "customer_state": str(row.get("customer_state", "")).lower(),
            "product_category": str(row.get("product_category_english", "")),
            "product_weight_g": float(row.get("product_weight_g", 0) or 0),
            "price": float(row.get("price", 0) or 0),
            "freight_value": float(row.get("freight_value", 0) or 0),
            "order_status": str(row.get("order_status", "")),
            "is_heavy_bulky": bool(row.get("is_heavy_bulky", False)),
            "original_sla_days": int(row.get("original_sla_days", 0) or 0),
        }

        doc_id = f"{row['order_id']}_{row.get('order_item_id', 0)}"
        docs.append({"id": doc_id, "text": text, "metadata": metadata})

    return docs
