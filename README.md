# 🚚 Supply Chain Disruption Response System

An AI-assisted decision system that takes a natural-language logistics disruption (e.g., *"Heavy rains are delaying all freight leaving Sao Paulo for the next 5 days"*) and autonomously coordinates three specialised agents to identify affected orders, determine mitigations, and draft customer communications.

Built on the [Olist Brazilian E-Commerce Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Agent Design](#agent-design)
3. [RAG / Retrieval Strategy](#rag--retrieval-strategy)
4. [Reasoning & Planning Approach](#reasoning--planning-approach)
5. [Key Design Decisions & Tradeoffs](#key-design-decisions--tradeoffs)
6. [Assumptions](#assumptions)
7. [Quick Start](#quick-start)
8. [Running with Docker](#running-with-docker)
9. [Project Structure](#project-structure)
10. [Sample Outputs](#sample-outputs)

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        User Interface                               │
│               (Streamlit Web App  /  CLI Tool)                      │
└──────────────────────────┬──────────────────────────────────────────┘
                           │  disruption description
                           ▼
┌─────────────────────────────────────────────────────────────────────┐
│                       ORCHESTRATOR                                  │
│  Coordinates the 3 agents in sequence, passes outputs downstream    │
└──┬────────────────────┬────────────────────┬────────────────────────┘
   │                    │                    │
   ▼                    ▼                    ▼
┌──────────────┐ ┌───────────────┐ ┌─────────────────────┐
│  LOGISTICS   │ │  MITIGATION   │ │  CUSTOMER SUCCESS   │
│  ANALYST     │ │  AGENT        │ │  AGENT              │
│  AGENT       │ │               │ │                     │
│              │ │ Deterministic │ │ LLM-generated       │
│ LLM: parse   │ │ rules for     │ │ personalised emails │
│ disruption   │ │ LOW/MED/HIGH  │ │ for highest-        │
│              │ │               │ │ severity orders     │
│ RAG: hybrid  │ │ LLM reasoning │ │                     │
│ search for   │ │ for CRITICAL  │ │                     │
│ affected     │ │ orders        │ │                     │
│ orders       │ │               │ │                     │
│              │ │ Deterministic │ │                     │
│ Deterministic│ │ SLA + weight  │ │                     │
│ severity     │ │ based logic   │ │                     │
│ classification│ │               │ │                     │
└──────┬───────┘ └───────┬───────┘ └──────────┬──────────┘
       │                 │                     │
       ▼                 ▼                     ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    ChromaDB Vector Store                             │
│         10,000 orders embedded with all-MiniLM-L6-v2                │
│         Hybrid search: semantic query + metadata filters             │
└─────────────────────────────────────────────────────────────────────┘
```

The system follows a **sequential pipeline** design: each agent's output feeds into the next. This is deliberate — the Mitigation Agent *needs* the Logistics Analyst's output, and the Customer Success Agent *needs* mitigation decisions.

---

## Agent Design

### 1. Logistics Analyst Agent (`src/agents/logistics_analyst.py`)

**Purpose:** Parse the disruption, retrieve affected orders from the vector store, and classify severity.

| Step | Method | Why |
|------|--------|-----|
| Parse disruption into structured params (cities, states, delay) | **LLM** (JSON mode) | Natural-language understanding is required — regex would be brittle |
| Retrieve affected orders | **RAG** (hybrid search) | Combines semantic similarity with metadata filters on seller location |
| Classify severity per order | **Deterministic rules** | Severity is a function of quantifiable inputs (SLA, weight, freight) — no ambiguity |

**Severity Rules:**
- **CRITICAL:** SLA remaining ≤ 3 days after delay AND heavy/bulky item
- **HIGH:** Delay > 50% of original SLA, OR weight > 10 kg
- **MEDIUM:** Delay > 30% of SLA, OR freight value > R$50
- **LOW:** Everything else

### 2. Mitigation Agent (`src/agents/mitigation_agent.py`)

**Purpose:** Decide per-order mitigation action — delay, reroute, cancel, or expedite-post-disruption.

| Severity | Method | Rationale |
|----------|--------|-----------|
| LOW / MEDIUM / HIGH | **Deterministic rules** | Clear, auditable, fast — no LLM needed for straightforward cases |
| CRITICAL | **LLM reasoning** | Edge cases benefit from nuanced judgment (e.g., balancing customer retention vs. cost) |

**Deterministic Rules:**
1. If delay pushes delivery >15 days past SLA AND price < R$100 → **Cancel** (refund is cheaper)
2. If heavy/bulky → **Delay** (rerouting large freight is impractical)
3. If delay > 50% of SLA → **Reroute** through alternate hub
4. Otherwise → **Delay** with updated ETA

### 3. Customer Success Agent (`src/agents/customer_success.py`)

**Purpose:** Draft personalised, empathetic customer emails.

| Step | Method | Why |
|------|--------|-----|
| Generate email body | **LLM** | Requires natural language generation, empathy, personalisation |
| Subject line | **Template** | Standardised for consistency |
| Prioritisation | **Deterministic** | Most severe orders get emails first |

Emails are generated only for a configurable sample (default: 3–5) of the highest-severity orders to conserve API calls. In production, all affected customers would be notified.

---

## RAG / Retrieval Strategy

### Data Pipeline
1. **Load** 4 core tables (Orders, Order Items, Products, Sellers) + Customers and category translations
2. **Merge** into a denormalised order-item DataFrame
3. **Cap** at 10,000 most recent active orders
4. **Embed** each order-item as a text document with structured metadata

### Vector Store
- **Engine:** ChromaDB (persistent, local)
- **Embedding model:** `all-MiniLM-L6-v2` (384-dim, runs locally — no API cost)
- **Search strategy:** **Hybrid search** — semantic query combined with ChromaDB metadata filters

### Why Hybrid Search?
- **Semantic component** catches conceptual matches (e.g., "freight delays from São Paulo" matches orders with sellers in São Paulo even if the exact city name isn't in the query)
- **Metadata filters** (on `seller_state`, `seller_city`) ensure precision — we don't want orders from unaffected regions
- Post-retrieval in-memory filtering further refines by city when state-level recall is too broad

---

## Reasoning & Planning Approach

The system uses **multi-step reasoning** to connect a geographic disruption to actionable customer output:

```
Disruption (geographic/weather) 
  → LLM parses affected region + delay estimate
    → RAG retrieves orders from affected sellers
      → Deterministic rules classify severity (SLA, weight, freight)
        → Mitigation rules decide action per order
          → LLM generates personalised customer emails
```

**LLM vs. Deterministic split is intentional:**
- LLMs excel at **parsing unstructured input** and **generating natural language**
- Deterministic rules excel at **auditable, reproducible decisions** on structured data
- The system uses each where they have a comparative advantage

---

## Key Design Decisions & Tradeoffs

| Decision | Rationale | Tradeoff |
|----------|-----------|----------|
| Sequential pipeline (not parallel agents) | Each agent depends on the prior's output | Adds latency but ensures correctness |
| Deterministic severity + mitigation rules | Auditable, fast, no API cost | Less flexible for novel edge cases (mitigated by LLM for CRITICAL) |
| LLM only for parsing, critical decisions, and emails | Minimises API cost + latency | Non-critical orders get templated responses |
| Local embedding model (sentence-transformers) | No API cost for embeddings, works offline | Slightly less powerful than OpenAI embeddings |
| ChromaDB (local, persistent) | Zero infrastructure, simple to Dockerise | Not suitable for massive scale (fine for 10K orders) |
| Sample emails (not all customers) | Conserves LLM API calls | In production, you'd use a template engine for non-critical orders |
| 10K order cap | Keeps vector store fast, representative | Doesn't cover the full ~100K order dataset |

---

## Assumptions

The Olist dataset lacks full logistics/operational details. The following assumptions were made:

| Assumption | Justification |
|------------|---------------|
| **Seller location = shipment origin** | The dataset provides seller city/state but not warehouse/hub locations. We assume items ship from the seller's registered city. |
| **Disruptions are geographic** | We scope disruptions by seller location (city/state). Real-world systems would also consider logistics hubs and carrier routes. |
| **Heavy/bulky items can't be rerouted** | Large-freight rerouting requires specialised carriers, which we assume aren't readily available during disruptions. |
| **SLA = order date to estimated delivery** | We compute SLA from `order_purchase_timestamp` to `order_estimated_delivery_date` as a proxy for the contractual delivery window. |
| **All non-delivered orders are impactable** | We treat `shipped`, `processing`, `invoiced`, `created`, and `approved` orders as potentially affected. Already-delivered orders are excluded. |
| **Rerouting saves ~2 days vs. waiting** | When an order is rerouted through an alternate hub, we assume it reduces the delay by 2 days compared to waiting for the disruption to clear. |
| **Cancellation threshold: >15 days past SLA + price < R$100** | Low-value orders with extreme delays are assumed more cost-effective to cancel and refund than to hold and reroute. |
| **Customer prefers transparency** | We assume customers would rather receive a proactive delay notification with compensation than no communication. |

---

## Quick Start

### Prerequisites
- Python 3.11+
- An OpenAI API key
- Kaggle credentials (for automatic dataset download)

### 1. Clone & install

```bash
cd Supply_chain_agentic_framework
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/Mac
# source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 3. Download the dataset

```bash
python -m src.download_dataset
```

This downloads the Olist dataset from Kaggle into `data/`. Requires either:
- `KAGGLE_USERNAME` + `KAGGLE_KEY` environment variables, or
- A `~/.kaggle/kaggle.json` file

Alternatively, [download manually from Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) and place the CSV files in `data/`.

### 4. Run the web app

```bash
streamlit run src/app.py
```

Open http://localhost:8501 in your browser.

### 5. Or run the CLI

```bash
# Direct input
python -m src.cli "Heavy rains are delaying all freight leaving Sao Paulo for the next 5 days"

# Interactive mode
python -m src.cli --interactive

# Save JSON report
python -m src.cli "Truckers strike in Minas Gerais for 3 days" -o report.json
```

---

## Running with Docker

```bash
# Copy and configure environment
cp .env.example .env
# Edit .env with your OPENAI_API_KEY

# Place dataset CSVs in data/ (or they'll be downloaded on first run)

# Build and run
docker compose up --build

# Access at http://localhost:8501
```

---

## Project Structure

```
Supply_chain_agentic_framework/
├── src/
│   ├── __init__.py
│   ├── config.py                  # Configuration & constants
│   ├── data_loader.py             # Load, merge, preprocess Olist data
│   ├── download_dataset.py        # Download dataset from Kaggle
│   ├── app.py                     # Streamlit web application
│   ├── cli.py                     # Command-line interface
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py             # Pydantic data models
│   ├── rag/
│   │   ├── __init__.py
│   │   └── vector_store.py        # ChromaDB vector store wrapper
│   └── agents/
│       ├── __init__.py
│       ├── llm_helper.py          # Shared OpenAI API helper
│       ├── logistics_analyst.py   # Agent 1: impact analysis
│       ├── mitigation_agent.py    # Agent 2: mitigation decisions
│       ├── customer_success.py    # Agent 3: email drafting
│       └── orchestrator.py        # Pipeline coordinator
├── sample_outputs/
│   ├── scenario_1_sao_paulo_rains.md
│   └── scenario_2_minas_gerais_strike.md
├── data/                          # Dataset CSVs (gitignored)
├── chroma_db/                     # Vector store (gitignored)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Sample Outputs

See the `sample_outputs/` directory for pre-generated examples:

- **[Scenario 1: São Paulo Heavy Rains](sample_outputs/scenario_1_sao_paulo_rains.md)** — 5-day delay affecting ~320 orders
- **[Scenario 2: Minas Gerais Truckers' Strike](sample_outputs/scenario_2_minas_gerais_strike.md)** — 3-day delay affecting ~180 orders

Run the system yourself to see live results with actual order data from the vector store.

---

## License

This project is for educational/assessment purposes. The Olist dataset is publicly available under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
