# energy-anomaly-analyst

`energy-anomaly-analyst` is an end-to-end agentic AI system for battery health monitoring. It combines NASA battery cycle data, time-series feature engineering, anomaly detection, hybrid RAG, LangChain tools, specialist agents, and a Streamlit interface.

## Architecture

```mermaid
flowchart TD
    A[NASA Battery Dataset] --> B[Ingestion and Cleaning]
    B --> C[Feature Engineering]
    C --> D[Anomaly Models]
    C --> E[Agent Tools]
    F[Battery Domain Docs] --> G[Document Loader]
    G --> H[Chroma Vectorstore]
    G --> I[BM25 Index]
    H --> J[Hybrid Retriever]
    I --> J
    J --> K[RAG Chain with Ollama]
    E --> L[Specialist Agents]
    K --> L
    L --> M[Planner Agent]
    D --> E
    M --> N[Streamlit App]
```

## Dataset Stats

| Asset | Details |
|---|---|
| Raw source | NASA ARC battery aging dataset |
| Clean cycles | 1,795 discharge cycles |
| Batteries retained | 23 batteries |
| Feature matrix | 31 columns |
| Engineered features | 16 added features |
| RAG corpus | 5 domain documents, 77 chunks |

## Model Results

| Model | Role | Precision | Recall | F1 | Accuracy |
|---|---|---:|---:|---:|---:|
| Isolation Forest | Unsupervised sensor-space novelty | 0.36 | 0.37 | 0.37 | 0.61 |
| LSTM Autoencoder | Unsupervised sequence reconstruction | 0.62 | 0.05 | 0.09 | 0.70 |
| Random Forest | Supervised known failure labels | 1.00 | 1.00 | 1.00 | 1.00 |
| Domain Rules | Interpretable baseline | 0.89 | 1.00 | 0.94 | 0.96 |

The supervised and rule-based models perform strongly because `is_anomaly` is derived from capacity-health thresholds. The unsupervised models are retained for detecting novel sensor-space behavior beyond known capacity-fade labels.

## Tech Stack

| Layer | Tools |
|---|---|
| Data | pandas, numpy, pyarrow |
| ML | scikit-learn, PyTorch |
| RAG | LangChain, ChromaDB, MiniLM embeddings, BM25, cross-encoder reranking |
| LLM | Ollama `llama3.2`, optional Anthropic/OpenAI fallback |
| Agents | LangChain tools, ReAct specialists, planner orchestrator |
| UI | Streamlit, Plotly |
| Evaluation | Curated golden QA set, hallucination checks |

## Setup

```powershell
cd "C:\Users\vaish\Documents\python projects\energy-anomaly-analyst"
.\venv\Scripts\activate
pip install -r requirements.txt
ollama pull llama3.2
ollama serve
```

Keep `ollama serve` running in a separate terminal.

Optional `.env` keys:

```text
ANTHROPIC_API_KEY=
OPENAI_API_KEY=
```

If no valid API key is present, the app uses local Ollama.

## Usage

Run the data and ML pipeline:

```powershell
python src/ingest.py
python src/features.py
python src/anomaly.py
```

Run RAG tests:

```powershell
python src/rag/loader.py
python src/rag/vectorstore.py
python src/rag/retriever.py
python src/rag/chain.py
```

Run agent tools:

```powershell
python src/agents/tools.py
```

Run evaluation:

```powershell
python src/eval/evaluate_rag.py
```

Launch the app:

```powershell
streamlit run app.py
```

## Project Structure

```text
src/
  ingest.py              # Clean NASA battery cycle data
  features.py            # Build ML feature matrix
  anomaly.py             # Train/evaluate anomaly detectors
  agents/
    tools.py             # LangChain tools for battery analysis
    specialists.py       # ReAct specialist agents
    orchestrator.py      # Planner agent and CLI loop
  rag/
    loader.py            # Load and chunk domain docs
    vectorstore.py       # ChromaDB vector store
    retriever.py         # Hybrid BM25 + dense + reranking
    chain.py             # Source-cited RAG QA chain
  eval/
    evaluate_rag.py      # Golden QA evaluation
data/
  docs/                  # Battery domain documents
  processed/             # Clean parquet datasets
  eval/                  # Golden QA and evaluation output
configs/                 # Local model artifacts, ignored by Git
docs/figures/            # Generated plots
app.py                   # Streamlit app
```

## Evaluation Results

The RAG system uses a 30-question golden QA set with factual, reasoning, and out-of-scope categories. The chain is configured to abstain when documentation does not contain enough information.
