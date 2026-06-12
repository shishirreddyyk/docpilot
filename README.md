# DocPilot - RAG Copilot over Your Documents

A small but real Retrieval-Augmented Generation (RAG) service. Point it at a folder
of PDFs / text / markdown, ask questions in natural language, and get answers
grounded in your documents with source citations. Runs on OpenAI or Azure OpenAI
with a one-line config switch.

Built with **Python, LangChain, ChromaDB, OpenAI / Azure OpenAI, and FastAPI.**

---

## What it does

```mermaid
flowchart TB
  subgraph CLIENTS [" "]
    UI["Web chat UI"]
    CLI["CLI"]
  end

  UI --> API["FastAPI service"]
  API --> RAG["rag.answer()"]
  CLI --> RAG

  subgraph INGEST ["Ingestion · run once per corpus"]
    DOCS[("data/ — pdf · txt · md")] --> LOAD["Loaders"]
    LOAD --> SPLIT["Chunk + overlap<br/>1000 / 200"]
    SPLIT --> E1["Embeddings"]
    E1 --> CH[("Chroma<br/>vector store")]
  end

  subgraph QUERY ["Query · per question"]
    RAG --> E2["Embed question"]
    E2 --> RET["Top-k search<br/>k = 4"]
    CH --> RET
    RET --> CTX["Grounded prompt<br/>+ retrieved context"]
    CTX --> LLM["LLM · temperature 0"]
    LLM --> ANS["Answer + source citations"]
  end

  subgraph PROV ["models.py — provider switch"]
    OAI["OpenAI"]
    AZ["Azure OpenAI"]
  end
  PROV -.-> E1
  PROV -.-> E2
  PROV -.-> LLM

  classDef store fill:#2F5D62,stroke:#1A1A2E,color:#fff;
  classDef accent fill:#EAE8E1,stroke:#2F5D62,color:#1A1A2E;
  class CH,DOCS store;
  class ANS accent;
```

1. **Ingest** - loads every `.pdf` / `.txt` / `.md` under `data/`, splits into
   overlapping chunks, embeds them, and persists vectors to a local Chroma store.
2. **Ask** - embeds your question, retrieves the top-k most similar chunks, stuffs
   them into a grounded prompt, and asks the LLM to answer using only that context.
3. **Serve** - the same pipeline is exposed as a FastAPI service and a CLI.

---

## Run it free (no billing)

You don't need a paid OpenAI account. Pick one of these and set `PROVIDER` in `.env`.

### Option A - Ollama (fully local, $0, no key)

1. Install Ollama from https://ollama.com (Mac/Windows/Linux app).
2. Pull a chat model and an embedding model:
   ```bash
   ollama pull llama3.2
   ollama pull nomic-embed-text
   ```
3. In `.env` set `PROVIDER=ollama`. No API key needed.
4. Also install the integration: `pip install langchain-ollama`

Everything runs on your machine - nothing leaves the device. Slower than the cloud,
but free and private.

### Option B - Google Gemini (free tier, free key)

1. Get a free API key at https://aistudio.google.com/apikey (no card required).
2. In `.env` set `PROVIDER=gemini` and paste the key into `GOOGLE_API_KEY`.
3. Also install the integration: `pip install langchain-google-genai`

Then follow the same steps below - ingest, ask, serve - they're identical regardless
of provider.

---

## Setup (about 10 minutes)

You need Python 3.10+ and an OpenAI API key (or an Azure OpenAI resource).

```bash
# 1. create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. install dependencies
pip install -r requirements.txt

# 3. configure your keys
cp .env.example .env
#   then open .env and paste your OPENAI_API_KEY

# 4. index the sample document (or drop your own files into data/ first)
python cli.py ingest

# 5. ask a question
python cli.py ask "What is the remote work policy?"
```

Expected output:

```
Acme Corp supports a hybrid remote work policy. Employees may work remotely up to
three days per week ... (based on handbook.md)

Sources: ./data/sample/handbook.md
```

### Use the web chat UI

```bash
uvicorn app.api:app --reload
```

Then open **http://localhost:8000** in your browser. Type a question and you get an
answer in a readable serif with the source files it used shown as chips underneath.
The page is a single static file (`web/index.html`) served by the same API, so there
is no separate frontend to run.

### Or call the API directly

```bash
curl -X POST localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How many vacation days do employees get?"}'
```

### Measure answer quality

```bash
python -m evals.eval_rag
```

Prints a pass rate over a small set of question / expected-answer pairs. Edit
`evals/eval_rag.py` to add cases for your own documents, then use the pass rate to
compare chunk sizes, `top_k`, prompts, or models.

---

## Use Azure OpenAI instead (gets you the Azure keyword - honestly)

Azure gives free/low-cost credits to new accounts. To run on Azure OpenAI:

1. Create an Azure OpenAI resource and deploy two models: a chat model
   (e.g. `gpt-4o-mini`) and an embedding model (`text-embedding-3-small`).
2. In `.env` set `PROVIDER=azure` and fill in `AZURE_OPENAI_ENDPOINT`,
   `AZURE_OPENAI_API_KEY`, `AZURE_CHAT_DEPLOYMENT`, and `AZURE_EMBED_DEPLOYMENT`.
3. Run the same commands. No code changes - the model factory in `app/models.py`
   handles the switch.

Once you have actually run it on Azure, "Azure OpenAI" is a real, defensible line
on your resume.

---

## Design decisions (read these before an interview)

These are the choices an interviewer will probe. Know why you made each one.

- **Chunking with overlap (1000 / 200).** Splitting on a fixed size can cut a
  sentence in half and make it unsearchable. ~20% overlap keeps ideas that span a
  boundary retrievable. Tune per document type.
- **`temperature = 0` for generation.** RAG answers should be faithful to the
  retrieved context, not creative. Low temperature reduces hallucination.
- **Grounded prompt + "say I don't know."** The single biggest lever against
  hallucination is instructing the model to answer only from context and to admit
  when the answer is not there.
- **Source citations.** Returning which files were used makes answers auditable -
  important for any enterprise / business use case.
- **`top_k = 4`.** Enough context to answer, few enough to stay within the prompt
  budget and avoid drowning the model in irrelevant chunks.
- **Persistent Chroma store.** Chroma is in-memory unless you pass a
  `persist_directory`; without it the index disappears when the process exits.
- **Provider abstraction.** Chat + embeddings are built behind factory functions,
  so OpenAI vs Azure is a config flag, not a rewrite.

### Things you could add next (good "what would you improve" answers)
Reranking retrieved chunks, hybrid keyword + vector search, conversation memory for
follow-up questions, streaming responses, and swapping Chroma for a managed store
(Pinecone / Azure AI Search) in production.

---

## Resume bullets (fill the metric in after you run the eval)

Add under PROJECTS, linking the title to your GitHub repo. Keep your house style:
hyphens not em dashes, real numbers only.

- **DocPilot - RAG Document Assistant (LangChain, Azure OpenAI)**
  - Built a retrieval-augmented generation pipeline over a private document corpus
    (LangChain, ChromaDB, Azure OpenAI) - chunked and embedded sources, retrieved
    top-k context, and generated grounded answers with source citations
  - Exposed the pipeline as a FastAPI service with ingest and query endpoints, and
    added a prompt + retrieval layer that answers only from context to control
    hallucination
  - Built a lightweight eval harness measuring answer accuracy on a labeled question
    set - reached __% pass rate and used it to tune chunk size, top-k, and prompts

Once it runs, you can also legitimately add to your skills:
`Azure OpenAI, RAG, LangChain, Vector Databases (Chroma), Prompt Engineering`.

---

## Project layout

```
docpilot/
├── app/
│   ├── config.py     # settings from .env (provider, models, RAG params)
│   ├── models.py     # OpenAI / Azure OpenAI chat + embedding factory
│   ├── ingest.py     # load -> chunk -> embed -> persist to Chroma
│   ├── rag.py        # retrieve -> grounded prompt -> generate (with citations)
│   └── api.py        # FastAPI service: /health /ingest /ask + serves the UI
├── web/index.html    # minimal web chat UI (served at http://localhost:8000)
├── evals/eval_rag.py # tiny pass-rate eval harness
├── data/sample/      # sample handbook so it runs out of the box
├── cli.py            # python cli.py ingest | ask "..."
├── requirements.txt
└── .env.example
```

If a `langchain_*` import ever fails after an update, run
`pip install -U langchain langchain-openai langchain-chroma langchain-community` -
the provider packages are the stable part of the import path.
