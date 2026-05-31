"""Streamlit web application — Supply Chain Disruption Response System."""

from __future__ import annotations

import faulthandler
import os
import sys
from pathlib import Path

# Enable faulthandler for crash diagnostics
faulthandler.enable()

# Ensure the project root is on the Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Use cached HuggingFace models offline to avoid SSL issues on corporate networks
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import streamlit as st

from src.config import OPENAI_API_KEY
from src.data_loader import load_and_merge, build_order_documents
from src.rag.vector_store import VectorStore
from src.agents.orchestrator import run as run_pipeline
from src.models.schemas import DisruptionReport, SeverityLevel


# ── Page config ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Supply Chain Disruption Response",
    page_icon="🚚",
    layout="wide",
)

st.title("🚚 Supply Chain Disruption Response System")
st.markdown(
    "Enter a hypothetical logistics disruption and the system will autonomously "
    "identify affected orders, recommend mitigations, and draft customer emails."
)


# ── Sidebar — system status ────────────────────────────────────────────
with st.sidebar:
    st.header("System Status")

    if not OPENAI_API_KEY or OPENAI_API_KEY.startswith("sk-your"):
        st.error("⚠️ Set a valid `OPENAI_API_KEY` in your `.env` file.")

    # Initialise / cache the vector store
    @st.cache_resource(show_spinner="Loading vector store …")
    def get_vector_store() -> VectorStore:
        vs = VectorStore()
        if vs.count == 0:
            with st.spinner("Ingesting dataset into vector store (first run) …"):
                df = load_and_merge()
                docs = build_order_documents(df)
                vs.ingest(docs, force=True)
        return vs

    try:
        vs = get_vector_store()
        st.success(f"✅ Vector store ready — **{vs.count:,}** documents")
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    st.divider()
    st.markdown("**Sample disruptions:**")
    samples = [
        "Heavy rains are delaying all freight leaving Sao Paulo for the next 5 days",
        "A truckers' strike has blocked all shipments from the state of Minas Gerais for 3 days",
        "Port of Santos is closed due to a storm, affecting all exports from SP for 7 days",
    ]
    for s in samples:
        if st.button(s, key=s, use_container_width=True):
            st.session_state["disruption_input"] = s


# ── Main input ──────────────────────────────────────────────────────────
tab_search, tab_pipeline = st.tabs(["🔎 Vector Store Search", "🤖 Full AI Pipeline"])

with tab_search:
    st.markdown("Query the vector store directly to find affected orders.")
    search_query = st.text_input(
        "Search query:",
        value=st.session_state.get("disruption_input", ""),
        placeholder="e.g., orders from Sao Paulo sellers",
    )

    scol1, scol2, scol3 = st.columns(3)
    with scol1:
        n_results = st.slider("Max results", 5, 200, 50, key="n_results")
    with scol2:
        filter_state = st.text_input("Filter by seller state (e.g., sp)", key="fstate")
    with scol3:
        filter_city = st.text_input("Filter by seller city (e.g., sao paulo)", key="fcity")

    search_btn = st.button("🔍 Search", type="primary", use_container_width=True)

    if search_btn and search_query.strip():
        where_filter = None
        if filter_state.strip():
            where_filter = {"seller_state": filter_state.strip().lower()}

        with st.spinner("Searching vector store …"):
            hits = vs.hybrid_search(
                query=search_query.strip(),
                metadata_filters=where_filter,
                n_results=n_results,
            )

        # Optionally filter by city in-memory
        if filter_city.strip():
            city = filter_city.strip().lower()
            hits = [h for h in hits if h["metadata"].get("seller_city", "") == city]

        st.success(f"Found **{len(hits)}** matching orders")

        if hits:
            import pandas as pd
            rows = []
            for h in hits:
                m = h["metadata"]
                rows.append({
                    "Order ID": m.get("order_id", ""),
                    "Status": m.get("order_status", ""),
                    "Seller City": m.get("seller_city", ""),
                    "Seller State": m.get("seller_state", ""),
                    "Customer City": m.get("customer_city", ""),
                    "Customer State": m.get("customer_state", ""),
                    "Category": m.get("product_category", ""),
                    "Weight (g)": m.get("product_weight_g", 0),
                    "Price (R$)": m.get("price", 0),
                    "Freight (R$)": m.get("freight_value", 0),
                    "Heavy/Bulky": m.get("is_heavy_bulky", False),
                    "SLA Days": m.get("original_sla_days", 0),
                    "Distance": round(h.get("distance", 0), 4),
                })
            results_df = pd.DataFrame(rows)
            st.dataframe(results_df, use_container_width=True)

            # Summary metrics
            st.subheader("Summary")
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Total Orders", len(results_df))
            mc2.metric("Heavy/Bulky", results_df["Heavy/Bulky"].sum())
            mc3.metric("Avg Weight (kg)", f"{results_df['Weight (g)'].mean() / 1000:.1f}")
            mc4.metric("Avg Freight", f"R${results_df['Freight (R$)'].mean():.2f}")
    elif search_btn:
        st.warning("Please enter a search query.")

with tab_pipeline:
    st.markdown(
        "Run the full AI pipeline (requires a working OpenAI API key) to get "
        "severity analysis, mitigation plans, and customer email drafts."
    )
    disruption_text = st.text_area(
        "Describe the logistics disruption:",
        value=st.session_state.get("disruption_input", ""),
        height=100,
        placeholder="e.g., Heavy rains are delaying all freight leaving Sao Paulo for the next 5 days",
    )

    col1, col2 = st.columns([1, 4])
    with col1:
        run_btn = st.button("🔍 Analyse Disruption", type="primary", use_container_width=True)
    with col2:
        max_emails = st.slider("Sample emails to generate", 1, 10, 3)

    if run_btn and disruption_text.strip():
        progress_bar = st.progress(0, text="Starting pipeline …")
        _steps = {"done": 0}

        def _on_step(msg: str) -> None:
            _steps["done"] += 1
            progress_bar.progress(min(_steps["done"] / 7, 1.0), text=msg)

        with st.spinner("Running disruption analysis pipeline …"):
            try:
                report: DisruptionReport = run_pipeline(
                    disruption=disruption_text.strip(),
                    vector_store=vs,
                    max_sample_emails=max_emails,
                    on_step=_on_step,
                )
            except Exception as exc:
                progress_bar.empty()
                st.error(f"Pipeline failed: **{type(exc).__name__}** — {exc}")
                st.stop()

        progress_bar.progress(1.0, text="Done!")

        # ── Results ─────────────────────────────────────────────────────
        st.divider()

        # ── Impact Summary ──────────────────────────────────────────────
        st.header("📊 Impact Summary")

        la = report.logistics_analysis
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Affected Orders", la.total_affected_orders)
        c2.metric("Estimated Delay", f"{la.estimated_delay_days} days")
        c3.metric("Heavy/Bulky Items", la.heavy_bulky_order_count)
        c4.metric("Avg Weight", f"{la.avg_freight_weight_kg:.1f} kg")

        st.subheader("Severity Breakdown")
        sev_cols = st.columns(4)
        for i, level in enumerate(["critical", "high", "medium", "low"]):
            sev_cols[i].metric(level.upper(), la.severity_breakdown.get(level, 0))

        st.info(la.analysis_notes)

        # ── Mitigation Plan ─────────────────────────────────────────────
        st.header("🛠️ Mitigation Plan")
        mp = report.mitigation_plan

        action_cols = st.columns(4)
        for i, (action, count) in enumerate(mp.action_summary.items()):
            if i < 4:
                action_cols[i].metric(action.replace("_", " ").title(), count)

        st.info(mp.plan_notes)

        with st.expander(f"View all {mp.total_orders_processed} mitigation decisions"):
            for d in mp.decisions:
                sev_color = {
                    "critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🟢"
                }.get(d.severity.value, "⚪")
                st.markdown(
                    f"{sev_color} **{d.order_id}** — {d.recommended_action.value.upper()} "
                    f"| {d.product_category or 'N/A'} | New ETA: {d.new_estimated_delivery or '—'}"
                )
                st.caption(d.reasoning)

        # ── Customer Emails ─────────────────────────────────────────────
        st.header("📧 Sample Customer Emails")
        cc = report.customer_communications
        st.info(cc.communication_notes)

        for email in cc.sample_emails:
            with st.expander(f"📨 {email.subject}"):
                st.markdown(f"**To:** Customer `{email.customer_id}`  ")
                st.markdown(f"**Subject:** {email.subject}")
                st.divider()
                st.markdown(email.body)

        # ── Execution Log ───────────────────────────────────────────────
        with st.expander("🔧 Execution Log"):
            for entry in report.execution_log:
                st.text(entry)

    elif run_btn:
        st.warning("Please enter a disruption description.")
