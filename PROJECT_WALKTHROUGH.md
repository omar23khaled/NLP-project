# AASTMT AI Academic Assistant: Full Project Walkthrough

This document explains the project as it exists in this folder. It covers the Streamlit app, NLP and retrieval code, Gemini integration, local answer storage, source files, evaluation notebook, and the path a question follows through the system.

## 1. What the project does

The application answers questions using a local collection of AASTMT and College of Artificial Intelligence (CAI) source documents. Its main technique is **Retrieval-Augmented Generation (RAG)**:

1. It finds relevant passages in the source collection.
2. It checks whether those passages are relevant enough and whether their citations match the actual source text.
3. In offline mode, it builds an answer from the evidence with local answer templates. In online mode, it sends the question and relevant local evidence to Gemini, with Google Search enabled.

The project does not train Gemini or a new neural network on the PDFs. The PDFs and Markdown files are ingested, divided into chunks, and indexed so relevant evidence can be retrieved later. “Learning” a repeat question means caching a previously supported answer in SQLite, not changing model weights.

## 2. Architecture: who calls whom

```mermaid
flowchart TD
    U[Student] --> UI[app.py: Streamlit page]
    UI -->|first load or reload| KB[KnowledgeBase]
    KB --> CORPUS[load_corpus]
    CORPUS --> MANIFEST[data/source_manifest.json]
    CORPUS --> FILES[PDF and Markdown sources in data/]
    KB --> BM25[BM25Okapi keyword index]
    KB --> EMB[Local MiniLM embeddings]
    EMB --> FAISS[FAISS vector index in storage/]
    UI -->|question| AGENT[run_agent]
    AGENT --> MEM[AnswerMemory: SQLite]
    AGENT --> PLAN[Local query planner]
    PLAN --> TOOLS[BM25 / dense / hybrid search tools]
    TOOLS --> KB
    AGENT --> CHECK[Evidence and citation checks]
    CHECK --> LOCAL[Retrieval-only answer]
    AGENT -->|AI toggle ON| ONLINE[Gemini generate_content + Google Search]
    ONLINE -->|local excerpts + grounded web results| UI
    LOCAL --> UI
    AGENT -->|validated answers| MEM
```

### Question flow in detail

1. **Streamlit starts `app.py`.** It loads `.env`, configures the page and sidebar, then calls `load_knowledge_base()`.
2. **The knowledge base is built or reused.** `KnowledgeBase` reads the source manifest and files, extracts text, creates chunks, makes a BM25 index, and attempts to open or build the FAISS index.
3. **The student submits a question.** The app validates its length, displays it, and calls `run_agent()`.
4. **Offline mode checks local answer memory first.** A saved answer is reused only if its question match is strong and its source citations still validate against the current corpus.
5. **The agent plans bounded local searches.** It corrects likely spelling mistakes, may expand common policy wording, then calls BM25, dense, and/or hybrid retrieval tools. The app sets a maximum of four search operations.
6. **The agent combines and inspects results.** It merges rankings, limits repeated chunks from one document, compares possible numeric/negation differences, checks source metadata, validates citations, and calculates an evidence signal.
7. **The AI toggle decides the answer path.** OFF uses only local retrieval and saved answers. ON attempts Gemini with Google Search for every question and supplies sufficiently relevant local excerpts as additional evidence.
8. **Answers may be saved.** Local evidence-backed answers are stored even when online mode is on. Gemini answers are saved only when they cite validated local evidence or an HTTPS official AASTMT page. The next online question still searches again; cached online answers are mainly for offline reuse.
9. **The app displays the answer and its evidence.** Source details, retrieval operations, online-search status, and possible discrepancies appear in expanders.

Streamlit reruns the Python file from top to bottom after a widget changes. `st.cache_resource` keeps the knowledge base object across reruns; `st.cache_data` caches the Gemini availability check for up to 60 seconds.

## 3. The Streamlit interface

`app.py` is the application entry point. It is a Streamlit script, so it does not need a conventional `main()` function. Streamlit executes the top-level statements to build the page.

The page has a dark theme, a sidebar with model name and AI toggle, a Gemini status indicator, source/index counts, suggested questions, and a chat input. Conversation messages live in `st.session_state`; this keeps the visible conversation during Streamlit reruns but is not the persistent answer database.

The AI toggle defaults to OFF. When ON, `cached_gemini_status()` calls `check_gemini_availability()`, which uses `client.models.get()` to check model access. A green indicator means the model endpoint was reachable at that check. It does **not** guarantee that generation or Google Search will succeed: quota, billing, connection, model permission, or grounding limits may still block a later request.

## 4. RAG and NLP implementation

### Source preparation

`data/source_manifest.json` describes 17 declared source records: four PDFs and thirteen Markdown snapshots/excerpts. Each record gives the document ID, title, file, source type, authority level, verification state, CAI/campus scope, and dates when known. The manifest is important because a passage from a 2016 university-wide rule should not automatically be presented as a current CAI El Alamein rule.

PyMuPDF (`fitz`) extracts each PDF page separately. Markdown and text sources are read as text. `preprocess_text()` normalizes Unicode and whitespace while preserving numbers, percentages, dates, punctuation, and negation. A long page is divided into chunks of about 900 characters with 140 characters of overlap. Each chunk retains its source ID, original file, PDF page if applicable, and source metadata.

New PDF and `.txt` files dropped under `data/` are discovered automatically but marked as unverified, authority level C. To ingest a new `.md` file, add it to `source_manifest.json`; auto-discovery currently scans only PDF and TXT files. New or automatically discovered files should have their scope, authority, and dates reviewed before their claims are treated as official.

### Search methods

| Search method | What it does | Why it is present |
| --- | --- | --- |
| BM25 | Keyword ranking over tokenized chunks with `rank-bm25`. | Strong for exact terms, article references, GPA values, dates, and percentages. |
| Dense search | Encodes chunks and the query with `sentence-transformers/all-MiniLM-L6-v2`, then searches normalized vectors with FAISS. | Finds semantic matches when the student uses different wording from the document. |
| Hybrid search | Combines BM25 and dense rankings with Reciprocal Rank Fusion (RRF). | Uses both exact term overlap and semantic similarity without comparing their incompatible raw scores. |

The embedding model produces 384-dimensional vectors. They are normalized, and FAISS uses an exact `IndexFlatIP` inner-product search; with normalized vectors, inner product is cosine similarity. The project requests the embedding model with `local_files_only=True`. If its weights are already cached locally, dense search works offline. If not, the dense index build fails gracefully and the knowledge base continues with BM25.

The query path also has conservative typo and vocabulary handling: a small list of known spelling fixes, fuzzy matching to the loaded corpus vocabulary for clear typos, token normalization, and explicit expansions for common policy topics such as attendance, smoking, fighting, GPA/load, tuition, scholarships, buses, and external courses. These steps reduce missed searches; they cannot eliminate every typo or guarantee an answer to every question.

### Evidence and answer generation

Retrieval scores are not treated as proof. `evidence_signal()` checks overlap against retrieved authoritative passages and applies extra checks for questions asking for specific values, dates, locations, or policy conditions. `validate_citations()` checks that each cited chunk still matches the current PDF page or text file. The app labels local evidence E1, E2, etc.; online grounding results are labeled W1, W2, etc.

When offline, `retrieval_only_answer()` has deterministic templates for frequent topics and can otherwise quote up to three validated excerpts. If relevant official evidence is missing, it abstains rather than making a policy up.

When online, `generate_online_search_answer()` calls the existing Google GenAI SDK, `client.models.generate_content()`, with Gemini model `gemini-3.5-flash-lite` and the Google Search tool. The prompt asks for a web search on the user's wording plus an AASTMT-focused search, includes local excerpts when available, and requires the model to distinguish official policy from general guidance. Returned grounding URLs are classified as official only when their host is `aast.edu` or a subdomain of it. Search links still need human review for current dates and applicability.

`generate_grounded_answer()` is also implemented. It asks Gemini to answer from validated local excerpts only. However, the current Streamlit toggle path uses `generate_online_search_answer()` whenever the toggle is ON, and retrieval-only templates when it is OFF. Thus `generate_grounded_answer()` is an available code path for other configurations, but it is not the path selected by the current UI.

## 5. Agent behavior

The agentic component is a **bounded tool-using orchestrator**, not an unrestricted autonomous agent or a team of agents. `run_agent()` chooses retrieval operations, calls real search tools, merges their results, inspects source metadata, checks evidence and citations, and returns an execution summary. It cannot write university records, enroll a student, or take actions outside the project.

The current app sets `use_gemini_planner=False`. A local policy phrase planner handles recurring topics; otherwise a deterministic planner chooses a lexical search for rule/number markers and adds hybrid plus an alternative search. The optional `_gemini_plan()` can ask Gemini to propose up to two JSON search operations, but it is not enabled by this Streamlit app. The agent caps its calls at four operations and only accepts BM25, dense, and hybrid tools.

`compare_evidence()` flags passages from different documents that look similar but differ in numbers or negation. These are investigation leads, not confirmed contradictions or legal conclusions. The UI displays the tool trace and evidence explanation, not private model chain-of-thought.

## 6. Local storage and databases

There are two different local storage systems:

| Path | Type | Contents |
| --- | --- | --- |
| `storage/faiss.index` | FAISS binary vector index | Dense vectors for the document chunks. |
| `storage/faiss_metadata.json` | JSON metadata | Embedding model, chunk count, dimensions, and corpus fingerprint used to decide whether the FAISS index can be reused. |
| `storage/answer_memory.sqlite3` | SQLite database | Previously validated local answers and eligible Gemini answers. |

SQLite creates two tables: `answers` and `online_answers`. Both store the corpus fingerprint, intent label, normalized and original question, answer, citations, optional question embedding (serialized JSON text), and timestamp. This is a project-local cache, not a vector database and not a trained model. For a paraphrase, the code compares stored and new question embeddings by dot product and applies topic, number, duration-unit, and similarity-threshold checks. If embeddings are unavailable, only normalized exact matches can be reused.

Saved local citations are revalidated against the current source files before an answer is reused. Saved online links are retained with their saved date and a warning that the page may have changed. A corpus fingerprint change prevents stale answers and FAISS vectors from silently being used against a different source corpus.

The `storage/` folder is in `.gitignore`; its index and answer history are local generated files. They can be rebuilt/repopulated and are not the source documents themselves.

## 7. Function-by-function guide

### `app.py`

| Function | Purpose and caller |
| --- | --- |
| `load_knowledge_base()` | Called by the page at startup and by the reload button. Creates `KnowledgeBase(data/, storage/, build_dense=True)` and is cached with `st.cache_resource`. |
| `cached_gemini_status(model_name, credential_fingerprint)` | Called when the online toggle is ON and a key exists. Caches the reachability check for 60 seconds. The SHA-256 fingerprint invalidates the cache if the configured key changes; the key itself is not used as the visible cache label. |
| `_render_sources(result)` | Called by `_render_message()` and after a new answer. Renders citations, source authority/status/scope, excerpts, and source links. |
| `_render_agent_summary(result)` | Renders the planner, number of tool operations, source IDs, citation/evidence checks, online-search status, and discrepancy flags. |
| `_render_message(message)` | Renders one saved chat message and, for assistant messages, its mode, evidence state, citations, agent summary, and error. |

The rest of `app.py` is the page body: environment loading, Streamlit setup/CSS, sidebar controls, data loading and error handling, status cards, examples, chat-input validation, `run_agent()` invocation, and app-level exception handling.

### `app_core/retrieval.py`

| Function or type | Purpose |
| --- | --- |
| `preprocess_text(text)` | Cleans PDF/text extraction artifacts without removing meaningful numeric or negation details. |
| `tokenize(text)` | Produces searchable English, number, percentage, and Arabic tokens; applies a small normalization map. |
| `correct_query_spelling(query, vocabulary)` | Applies explicit typo fixes and cautiously corrects clear near-matches to corpus vocabulary. |
| `expand_policy_query(query)` | Adds policy vocabulary to improve recall for common student phrasing. |
| `focused_policy_queries(query)` | Returns one or more short weighted searches for known recurring policy intents; used by the agent planner. |
| `Source` | Frozen data class for a source's title/path/URL, authority, scope, dates, verification state, hash, and page count. |
| `Chunk` | Frozen data class for one text passage plus its source and page metadata. |
| `SearchHit` | Data class for a chunk and its fused, BM25, dense, and rank values. |
| `_load_manifest(path)` | Reads and validates the manifest's `documents` list. |
| `_resolve_source_path(raw_path, data_dir)` | Resolves manifest paths relative to the project or data folder. |
| `_make_chunks(source, page_texts, chunk_size, overlap)` | Normalizes and chunks page text, retaining page/source fields and generating stable chunk IDs. |
| `load_corpus(data_dir, manifest_path)` | Reads manifest entries, auto-discovers unlisted PDFs/TXT as unverified, detects duplicate file hashes, extracts text, and returns chunks, document records, missing sources, load errors, and manifest. |
| `BM25Retriever.__init__(chunks)` | Tokenizes chunks and builds a BM25Okapi index. |
| `BM25Retriever.search(query, top_k)` | Ranks positive-score chunks lexically, limits each source to two results, and returns `SearchHit` objects. |
| `_corpus_fingerprint(chunks)` | Hashes chunk text/metadata and embedding-model identity so source changes invalidate cached artifacts. |
| `KnowledgeBase.__init__(...)` | Loads the corpus, vocabulary, BM25 index, and optionally the dense FAISS index; records BM25-only fallback state if dense setup fails. |
| `KnowledgeBase._model()` | Lazily loads the local MiniLM SentenceTransformer weights. |
| `KnowledgeBase._embed(texts)` | Creates finite, normalized float32 embedding vectors. |
| `KnowledgeBase._load_or_build_index()` | Reuses FAISS only when model, fingerprint, and chunk count match; otherwise builds and writes a fresh index and metadata. |
| `KnowledgeBase.bm25_search(query, top_k)` | Delegates to the BM25 retriever. |
| `KnowledgeBase.dense_search(query, top_k)` | Embeds a query and retrieves nearest FAISS vectors, with a two-results-per-document limit. |
| `KnowledgeBase.hybrid_search(query, top_k, rrf_k)` | Combines BM25 and dense rankings with RRF; falls back to BM25 when FAISS is unavailable. |
| `KnowledgeBase.search(query, tool, top_k)` | Dispatches to BM25, dense, or hybrid search and rejects unknown tool names. |
| `KnowledgeBase.status()` | Reports document/chunk/vector counts, embedding model, missing sources, load notes, and retrieval mode. |
| `KnowledgeBase.inspect_source_metadata(document_id)` | Returns the loaded source record for a document ID. |
| `KnowledgeBase.citation_for(chunk)` | Makes a citation dictionary from a chunk. |
| `KnowledgeBase.validate_citation(citation)` | Verifies citation metadata and checks the excerpt is really in its PDF page or text source. |
| `format_source_label(chunk)` | Makes a short document/page label for displays. |

`Source.to_dict()` and `Chunk.to_dict()` convert their dataclass fields to dictionaries for serialization. `correct_query_spelling()` has a small nested `replace()` function that handles each token match.

### `app_core/agent.py`

| Function | Purpose |
| --- | --- |
| `bm25_search`, `dense_search`, `hybrid_search` | Thin adapters exposing the knowledge-base methods as named agent tools. |
| `inspect_source_metadata(kb, document_id)` | Agent adapter for source metadata lookup. |
| `compare_evidence(hits)` | Looks for similar claims across different documents with different numbers or negation; returns possible discrepancy flags and source IDs. |
| `validate_citations_tool(kb, hits)` | Wraps citation validation and returns valid/invalid lists plus an `all_valid` flag. |
| `_deterministic_plan(question, dense_available)` | Builds a small local search plan; exact-rule/number terms favor BM25, broad wording favors dense search, and hybrid is included. |
| `_gemini_plan(question, client, model, dense_available)` | Optional Gemini planner. Requests JSON with at most two searches and validates tool names/query sizes. It is disabled in current Streamlit wiring. |
| `run_agent(...)` | Main orchestration function called by `app.py`. Validates the question, uses local answer memory when allowed, plans and runs up to four tools, fuses rankings, checks sources/citations/evidence, chooses local or online answer generation, stores eligible answers, and returns the answer plus an operational trace. |

Inside `compare_evidence()`, nested `assertions()` splits chunks into claim-like segments and extracts numbers, topic terms, and negation markers. Inside `run_agent()`, nested `add_results()` merges results from separate tools using reciprocal rank contributions. It avoids comparing BM25 and cosine scores directly.

### `app_core/rag.py`

| Function | Purpose |
| --- | --- |
| `get_gemini_client(api_key)` | Returns a `google.genai.Client` when a key is present; returns `None` when it is not. |
| `check_gemini_availability(api_key, model)` | Uses the SDK model lookup to check access and returns a safe status dictionary. It does not test a generation or search request. |
| `validate_citations(kb, hits)` | Converts hits to citations and separates citations that do/do not match the corpus. |
| `evidence_signal(question, hits)` | A conservative heuristic gate for obvious topic mismatch and questions requiring evidence for exact values; it is not a calibrated correctness score. |
| `_evidence_context(citations)` | Formats labeled local excerpts and their source scope for a Gemini prompt. |
| `retrieval_only_answer(question, citations, signal)` | Produces a source-based answer without Gemini. It has rule-based response templates for recurring topics and a cited-excerpt fallback; abstains if evidence is insufficient. |
| `is_aastmt_policy_question(question)` | Keyword classifier from an earlier design. It is currently unused: online mode now attempts Search for every question. |
| `generate_online_search_answer(question, client, model, local_citations)` | Calls Gemini with Google Search enabled, passes in the question plus local excerpts, parses Google grounding URLs, and returns answer/citations/status or a safe failure result. |
| `generate_grounded_answer(question, kb, hits, ...)` | Optional Gemini generation constrained to validated local evidence. It falls back to retrieval-only output on missing keys, weak evidence, empty output, or API error; current UI routing does not select it. |

`retrieval_only_answer()` has a nested `ref_for()` helper that maps a document ID to its displayed `[E#]` citation label.

### `app_core/answer_memory.py`

| Function or method | Purpose |
| --- | --- |
| `_query_intent(question)` | Assigns a coarse topic label such as attendance, grade, transport, tuition, or general. |
| `_normalize_question(question, kb)` | Corrects likely spelling and removes common stopwords for exact-match comparison. |
| `_numbers(question)` | Extracts numeric values and percentages so questions with different thresholds are not casually treated as the same. |
| `_duration_unit(question)` | Distinguishes semester/term duration from year duration. |
| `AnswerMemory.__init__(storage_dir)` | Sets the database path to `storage/answer_memory.sqlite3`. |
| `AnswerMemory._connect()` | Creates the two tables if needed, then returns a SQLite connection. |
| `AnswerMemory._connection()` | Context manager that commits on success, rolls back on failure, and closes handles. |
| `AnswerMemory._embedding(question, kb)` | Creates a local MiniLM question vector when the FAISS embedding model is available; returns `None` otherwise. |
| `AnswerMemory.count(corpus_fingerprint)` | Counts saved local and online answers, optionally for one corpus version. |
| `AnswerMemory.store(question, answer, citations, kb)` | Saves a local answer only when citations validate against the current knowledge base. |
| `AnswerMemory.store_online(question, answer, citations, kb)` | Saves online output only when it has a validated local citation or an HTTPS official AASTMT citation. |
| `AnswerMemory._lookup_online(question, kb)` | Finds an eligible saved Gemini answer for offline reuse; applies intent, semantic, number/unit, link, and citation checks. |
| `AnswerMemory.lookup(question, kb)` | Checks online-answer memory first, then validated local-answer memory; returns a cache-shaped result or `None`. |

### `app_core/__init__.py`

Re-exports `run_agent` and `KnowledgeBase` for convenient imports from the package. The current `app.py` imports from the more specific modules directly.

### Notebook-only helper functions

The notebook repeats much of the application core, then adds several helpers for its demonstrations and evaluation:

| Function | Purpose |
| --- | --- |
| `show_hits(method, hits)` | Converts search hits to small dictionaries so the notebook can compare BM25, dense, and hybrid results in a pandas table. |
| `units(item)` | Converts one evaluation item's labeled source/page records into a relevance-grade lookup map. |
| `metrics(hits, item, k=5)` | Computes Precision@5, Recall@5, MRR, HitRate@5, and nDCG@5 for one retrieval result. |
| `answer_widget(...)` | Provides a non-blocking notebook text box/button that runs the notebook's local assistant flow; it is not Streamlit and does not enable the live web path. |

The notebook's `generate_official_web_fallback()` is an older implementation. It only searches official AASTMT pages for questions passing a policy keyword check. The current app module has `generate_online_search_answer()`, which is wired to attempt online search for any question when the sidebar toggle is ON and distinguishes official AASTMT URLs from other grounding links. The notebook also has an older, local-only `AnswerMemory` with one table, while `app_core/answer_memory.py` currently has separate local and online-answer tables. For actual app behavior, follow the `.py` modules and `app.py`; do not assume a notebook cell has the latest implementation.

## 8. File-by-file map

### Application and project files

| File | Role |
| --- | --- |
| `app.py` | Streamlit entry point and user interface. |
| `app_core/retrieval.py` | Source loading, preprocessing, chunking, BM25, embeddings, FAISS, and citation checks. |
| `app_core/agent.py` | Search planning/tool orchestration, evidence comparison, citation validation, and answer memory coordination. |
| `app_core/rag.py` | Evidence checks, retrieval-only responses, Gemini client/status, Gemini generation, and Google Search grounding. |
| `app_core/answer_memory.py` | SQLite persistence and safe matching/reuse of prior answers. |
| `app_core/__init__.py` | Package exports. |
| `AASTMT_AI_Academic_Assistant.ipynb` | Coursework notebook with Markdown explanations, copied core implementations, local-only retrieval demonstrations, evaluation cells, and an optional widget. It is not run by `streamlit run app.py`. Some copied code is older than the `.py` modules; the notebook is not currently a line-for-line mirror. |
| `evaluation_dataset.json` | 25 labeled question/source cases used by notebook retrieval evaluation. The labels say human review is required. It is not used by the live Streamlit app. |
| `AASTMT_AI_Academic_Assistant_Project_Guide.pdf` | Human-facing project/setup/troubleshooting handover guide. It is at the project root, not in the RAG manifest, so the assistant does not retrieve it. |
| `project overview.mp4` | Demo/overview video, not required to run the application. |
| `.env` | Local secrets and settings such as `GEMINI_API_KEY` and `GEMINI_MODEL`. Keep private; it is ignored by Git. |
| `.env.example` | Safe settings template with a placeholder API key. Copy it to `.env` and supply a real key locally. |
| `.streamlit/config.toml` | Streamlit dark theme values and disables the optional file watcher that can trigger unrelated Windows imports. |
| `.gitignore` | Excludes `.env`, Python environments/cache files, Streamlit secrets, `storage/`, and the local overview video from Git. |

### Knowledge sources under `data/`

| File or group | What it contains / how it is treated |
| --- | --- |
| `data/source_manifest.json` | The 17-source ingestion registry and metadata for all declared sources. |
| `data/AASTMT_CAI_Regulations_and_Policies.pdf` | Secondary research summary; marked authority C, not itself an official regulation. |
| `data/AASTMT_General_Education_Regulations.pdf` | AASTMT-wide 2016 education/study regulation; current amendments and CAI cohort applicability are not confirmed by this file alone. |
| `data/Student_Affairs_Regulations.pdf` | AASTMT student-conduct regulation; the source file does not establish all current amendments/enforcement details. |
| `data/AASTMT_Student_Affairs_176969.pdf` | 2023–2024 smoke-free implementation report; current effective status is not established. |
| `data/official_sources/web_snapshots/cai_regulations.md` | CAI regulations webpage snapshot. |
| `data/official_sources/web_snapshots/cai_education_system.md` | CAI education-system webpage snapshot. |
| `data/official_sources/web_snapshots/cai_grading_system.md` | CAI grading-system webpage snapshot. |
| `data/official_sources/web_snapshots/cai_transfer.md` | CAI transfer webpage snapshot. |
| `data/official_sources/web_snapshots/cai_data_science_program.md` | CAI Data Science program webpage snapshot. |
| `data/official_sources/web_snapshots/cai_intelligent_systems_program.md` | CAI Intelligent Systems program webpage snapshot. |
| `data/official_sources/web_snapshots/student_affairs_behavioral_violations.md` | El Alamein Student Affairs behavioral-violations webpage snapshot. |
| `data/official_sources/cai_grading_snapshot_2026-12-17.md` | Captured CAI grading rules/cohort tables; effective date is not stated. |
| `data/official_sources/cai_scholarships_snapshot_2026-12-17.md` | Captured CAI continuing-student scholarship page; effective date is not stated. |
| `data/official_sources/cai_faculty_roster_snapshot_2026-12-17.md` | Captured faculty/administration roster; roles may change. |
| `data/official_sources/alamein_student_transport_snapshot_2026-12-17.md` | Captured El Alamein transport information; current routes/times are not published in the snapshot. |
| `data/official_sources/cai_tuition_bulletin_snapshot_2026-2027.md` | 2026–2027 tuition bulletin summary. Its source metadata says the extracted CAI amount row is not unambiguous. |
| `data/official_sources/aastmt_external_courses_and_appeals_2016.md` | Older AASTMT-wide external-course and appeal excerpts; current CAI applicability needs confirmation. |

### Generated local files

| File | Role |
| --- | --- |
| `storage/faiss.index` | Reusable dense vector index generated from current chunks. |
| `storage/faiss_metadata.json` | Fingerprint/model/count metadata used to determine whether the index is still current. |
| `storage/answer_memory.sqlite3` | SQLite answer memory; its two tables are created by `AnswerMemory._connect()`. |
| `.venv/` | Local Python virtual environment; ignored by Git and not portable as a project dependency declaration. |
| `__pycache__/`, `.ipynb_checkpoints/` | Python and Jupyter-generated temporary files, not application source. |

There is currently no `requirements.txt` or `pyproject.toml` in the folder. The notebook's installation cell tells the reader to use `README.md` and `requirements.txt`, but neither file is present in the inspected project. The notebook still contains the dependency check and implementation, but that setup instruction is stale.

## 9. Why RAG was chosen instead of the other approaches

University rules are long, can change, differ by college/campus/cohort, and need citations. RAG lets the assistant retrieve the relevant local wording at question time and show where the answer came from. It also gives the project an offline path when the API or network is unavailable.

| Alternative | Why it was not the main design |
| --- | --- |
| API-only chatbot | It could answer without the supplied policy corpus, may invent or misapply a rule, needs a live API, and does not demonstrate retrieval/preprocessing/evaluation work expected in an NLP project. |
| BM25 alone | Exact words and values work well, but student paraphrases and spelling variation can miss the document wording. |
| Embeddings alone | Paraphrases work better, but numeric thresholds, article numbers, dates, and exact terms can be ranked imprecisely. |
| CNN, RNN, or LSTM trained from scratch | These can model/classify text, but this project has a small labeled question dataset and needs passage lookup with source citations, not a new sequence classifier. Training them would not solve the changing-policy problem. |
| Fine-tuning an LLM | Requires a substantially larger, carefully labeled, current question/answer dataset and still does not automatically retrieve updated source passages or provide reliable citations. |
| Full multi-agent system | Adds complexity and harder-to-audit behavior. A small capped set of retrieval tools is enough to demonstrate purposeful agentic orchestration for this use case. |

The design therefore combines lexical BM25, transformer sentence embeddings, FAISS, and RRF. It **does use a transformer**: MiniLM is a pretrained transformer encoder for embeddings. The project does not fine-tune it. Gemini is an optional generator/search tool, not the model that contains all university facts.

The system cannot promise zero out-of-vocabulary (OOV) cases or 100% answer coverage. Subword-based embeddings, spelling correction, query expansion, and paraphrase memory help, while BM25 can still miss an unknown term and documents may omit the policy being asked about. RAG should abstain when it cannot find enough evidence rather than pretend the corpus contains everything.

## 10. Evaluation and current limitations

The notebook evaluates retrieval on the labeled question/source dataset using Precision@5, Recall@5, MRR, HitRate@5, and nDCG@5. Its saved output reports 19 answerable questions and 6 unsupported questions. In that saved run, Agentic hybrid has mean Recall@5 = 0.724, MRR = 0.860, HitRate@5 = 1.000, and nDCG@5 = 0.658. These are **saved notebook outputs, not a fresh evaluation performed while writing this guide**, and relevance annotations are marked for human review. The notebook's prose says “22-question dataset,” while the current JSON contains 25 items (19 + 6); this count should be reconciled before presenting final project results.

Retrieval metrics measure whether relevant source labels were retrieved; they do not prove the generated answer is correct. In the notebook's saved unsupported-question table, several cases labeled unsupported still received a “local RAG” answer. This shows that `evidence_signal()` is a heuristic and can produce false positives. The manual evidence rules and answer templates also cover selected common topics rather than every possible AASTMT question.

The corpus contains snapshots and older regulations, and some entries explicitly lack current effective dates or cohort confirmation. For current tuition, deadlines, enforcement, or cohort-specific rules, confirm the cited source and ask CAI/Student Affairs/Registration when the source itself is uncertain. Gemini access and Google Search grounding remain subject to the API project's model access, quota, internet connection, and Google service availability.

## 11. Short glossary

- **Chunk:** A manageable passage from a source, with the source ID and page retained.
- **Embedding:** A numeric vector representing text meaning; here, MiniLM produces 384 values per passage.
- **FAISS:** A library for searching stored vectors. It is not the answer database.
- **BM25:** A lexical ranking method that rewards relevant term matches while accounting for term frequency and passage/document frequency.
- **RRF:** Reciprocal Rank Fusion, a way to combine rankings without comparing their raw score scales.
- **Citation validation:** A check that the ID/page metadata matches and the cited excerpt really occurs in the source text.
- **Corpus fingerprint:** A hash of the source chunks/metadata plus model identity, used to invalidate stale indexes and cached answers.
- **Agent tool:** One of the bounded search or metadata/citation operations orchestrated by `run_agent()`.
- **Answer memory:** A SQLite cache of validated answers and citations. It stores prior results; it does not train the model.

## 12. Project decisions and answers to the setup questions

### Intended project requirements

The original NLP final-project brief calls for an advanced, documented NLP project, preprocessing/representation, evaluation, and a complete Jupyter notebook; Agentic AI is a bonus. This implementation demonstrates document preprocessing, chunking, BM25, transformer embeddings, FAISS, RAG, evidence/citation checks, retrieval metrics, and bounded search-tool orchestration. The main interactive demo is `app.py`; the main written/coursework artifact is the notebook. The team requirement is exactly three students, but this folder does not contain team-member details.

The project goal was narrowed toward CAI, especially CAI El Alamein, while keeping selected university-wide conduct, education, transport, fee, scholarship, faculty, appeal, and external-course sources. Most retrieval runs locally from `data/`, the local embedding model cache, and `storage/`. Online access is optional and is not needed for offline mode.

### Windows launch and Python environment

The intended entry point is `app.py`; launch it from the project root. The workspace inspected for this guide has a Python 3.11 `.venv` and the application packages installed.

```powershell
cd "D:\college\Term 7\NLP\NLP project"
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

If PowerShell blocks environment activation, run Streamlit using the virtual environment interpreter directly:

```powershell
cd "D:\college\Term 7\NLP\NLP project"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If the virtual environment has not been created yet, set it up with the same Python interpreter that will run the app. Install the current app dependencies with:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install streamlit python-dotenv google-genai PyMuPDF numpy rank-bm25 sentence-transformers faiss-cpu
```

If `.env` does not already exist, copy `.env.example` to `.env` and edit the key placeholder. Then activate the environment and run the command above. Keeping package installation and app launch on the same interpreter avoids the earlier `No module named streamlit` problem caused by using a Python interpreter without Streamlit installed. The notebook additionally uses pandas, matplotlib, and ipywidgets; install those if running the notebook. The project does not yet include a dependency lock or requirements file, and the notebook's existing instruction to run `pip install -r requirements.txt` cannot work until such a file is created.

### API key and online/offline behavior

The API key belongs in a private `.env` file in the project root. The safe template is `.env.example`; it must contain a placeholder, never the real key. A minimal example is:

```dotenv
GEMINI_API_KEY=YOUR_GEMINI_API_KEY
GEMINI_MODEL=gemini-3.5-flash-lite
```

With the sidebar toggle **OFF**, the app makes no Gemini request. It searches local sources and can reuse citation-checked answers from SQLite. With the toggle **ON**, it attempts Gemini and Google Search for each question while also passing validated local evidence when it is sufficiently relevant. Successful grounded answers may be saved for future offline reuse, but online mode does a fresh search on later questions.

An online fallback cannot guarantee an answer. A missing key, network issue, unavailable model, quota limit, failed Google Search grounding, or missing authoritative evidence can still prevent a reliable answer. The app should explain that failure or use supported local evidence; it should not invent a university policy. The status dot checks model endpoint reachability, not remaining generation/search quota.

The recent model check tried `gemini-2.5-flash-lite` and got HTTP 404 with the current API project. Google's [Gemini deprecations and access notes](https://ai.google.dev/gemini-api/docs/deprecations) state that access to 2.5 Flash-Lite requires prior Gemini 2.5 model usage. The project was returned to `gemini-3.5-flash-lite`; a small plain-text generation probe with that model succeeded and returned `READY`. That probe did not verify Google Search grounding or remaining quota. This is why the 3.5 model ID is kept in `.env`, `app_core/rag.py`, `.env.example`, and the notebook. Current project limits can be checked in the [AI Studio rate-limit dashboard](https://aistudio.google.com/rate-limit?timeRange=last-28-days); quota and access can change by account/project/model.

An API key was accidentally copied into a template/output earlier in the project work. If that key has not already been rotated, revoke it in Google AI Studio and replace it in the local `.env`. Never put a real key in this PDF, notebook output, screenshots, or source control.

### Spelling, paraphrases, and “learning” repeated questions

The system supports common spelling fixes and some corpus-based typo correction, normalized tokens, topic-specific query expansions, and semantic search with MiniLM. These reduce wording mismatches, but they do not remove OOV cases or guarantee 100% coverage. No finite corpus can answer a rule it does not contain.

When a supported answer is produced, local citations are validated before it is saved. When Gemini is on, the local evidence-backed answer can still be saved; a separately cached online answer is retained only if it has validated local citations or an official AASTMT URL. When a later question is sufficiently close, SQLite can reuse that answer offline. This is retrieval/cache behavior, not fine-tuning, and a saved answer may need checking when regulations change.
