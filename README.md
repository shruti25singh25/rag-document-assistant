# Evidence Desk · RAG Document Assistant

A small document Q&A portfolio project focused on inspectable retrieval, source citations, and honest evaluation. Uses original **synthetic store policies**, not confidential documents.

## What works

- Two word-based chunking strategies: fixed windows and paragraph-aware windows.
- Offline TF-IDF retrieval with cosine similarity and a configurable evidence threshold.
- Optional OpenAI embedding retrieval, separate from the answer generation mode.
- Offline evidence preview with source and chunk IDs.
- Optional LLM answers, constrained to retrieved evidence, with citation-ID validation.
- Streamlit interface with evidence inspection and downloadable JSON.
- Reproducible source-retrieval evaluation and unit tests.

**Important:** Offline mode is a retrieval baseline, not full generative RAG. Choose `openai` as the answer mode for the complete retrieval + generation path. TF-IDF is lexical retrieval; it is not a neural embedding model.

## Run locally (Python 3.12)

Open a terminal inside this repository:

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

Then:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local address printed by Streamlit. Default offline settings need no API key.

Example questions:

- What is the refund window?
- Are digital downloads refundable?
- How long does express shipping take?
- What does the warranty cover?
- Who discovered Neptune? (expected to retrieve no evidence)

## Optional LLM and embedding modes

Copy `.env.example` to `.env`, then set your own API key. Never put the key in GitHub, screenshots, or a README. ChatGPT subscriptions do not supply an API key for this app.

```text
OPENAI_API_KEY=your-own-key
OPENAI_MODEL=gpt-4.1-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

The app loads `.env` locally. API use can incur charges. Embedding mode sends the document chunks and question to OpenAI. Generation mode sends the question and retrieved evidence. Keep the provided synthetic documents for this demo.

Model names are configurable; your account must have access. Provider errors are surfaced rather than silently replaced with pretend model output. Live API calls were not run during preparation; citation validation was tested with mocked responses.

## How it works

`rag.py` loads UTF-8 `.md` and `.txt` files, creates chunks with stable source IDs, and builds the chosen retrieval index. The query retrieves the highest-scoring chunks above a threshold. Offline mode displays those excerpts. LLM mode receives only those chunks as evidence and is asked to cite them. A response without valid retrieved citation IDs is rejected.

Add only permitted files under `data/documents/`. The current implementation intentionally does not parse PDFs or crawl websites.

## Test and evaluate

```bash
python -m unittest discover -s tests -v
python evaluate.py
```

The evaluation writes `reports/retrieval-evaluation.json` and compares fixed versus paragraph chunking with the same word limit, overlap, top-k, and threshold.

Metrics:

- **Top-1 source accuracy:** the top chunk belongs to the expected document.
- **Source hit@3:** any of the top three chunks belongs to the expected document. This is not chunk-level recall.
- **Unanswerable rejection rate:** unrelated author-written questions retrieve no chunks.

The set has ten answerable and two unrelated questions. It is a smoke set, not an independent benchmark. A correct source does not prove the retrieved passage answers the question. Generated answer faithfulness, semantic coverage, adversarial robustness, and multilingual performance have not been benchmarked.

## Limitations and next experiments

- Lexical overlap can retrieve the wrong evidence or miss paraphrases.
- A similarity threshold is not a reliable guarantee of answerability. Embedding and TF-IDF thresholds need separate calibration.
- Citation validation checks IDs, not whether each claim is entailed by its citation.
- Prompt instructions reduce neither hallucination nor prompt injection to zero. No tools can be called from this RAG app.
- No persistent vector database, multi-user authentication, conversation memory, production observability, or deployment is included.
- Next: add a separate held-out evaluation set, compare lexical and embedding retrieval, and manually score claim-level support before selecting thresholds.

## Project files

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit interface |
| `rag.py` | Chunking, retrieval, generation, citation checks |
| `evaluate.py` | Reproducible retrieval experiment |
| `tests/` | Offline behavior and mocked API checks |
| `data/documents/` | Original synthetic policies |
| `reports/` | Measured offline evaluation output |

## Attribution and project status

Independent, AI-assisted portfolio demo prepared for Shruti Singh. This is not employer code or a customer deployment. Review, run, and extend it before presenting it as your own engineering experience. Keep this disclosure accurate as you develop the project.

References: [Scikit-learn TF-IDF](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html), [OpenAI API](https://developers.openai.com/api/reference/python/resources/chat), [Streamlit](https://docs.streamlit.io/).
