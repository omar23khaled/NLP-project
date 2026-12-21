"""AASTMT AI Academic Assistant - Streamlit entry point."""
from __future__ import annotations

import os
import hashlib
from html import escape
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from app_core.answer_memory import AnswerMemory
from app_core.agent import run_agent
from app_core.rag import DEFAULT_FASTROUTER_MODEL, check_fastrouter_availability
from app_core.retrieval import KnowledgeBase

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

st.set_page_config(
    page_title="AASTMT AI Academic Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    .main {
        background: #0b0f14 !important;
        color: #f1f5f9 !important;
    }
    [data-testid="stHeader"] { background: #0b0f14 !important; }
    [data-testid="stSidebar"] { background: #111827 !important; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span { color: #e5edf7; }
    .hero { padding: 1.3rem 1.6rem; border-radius: 18px; color: white;
        background: linear-gradient(115deg,#102f50 0%,#135879 58%,#147b7b 100%);
        margin-bottom: 1.15rem; box-shadow: 0 8px 24px rgba(0,0,0,.35); }
    .hero h1 { margin: 0 0 .35rem 0; font-size: 2rem; }
    .hero p { margin: 0; opacity: .92; font-size: 1rem; }
    .status-card { background: #1b2430; color: #f1f5f9 !important; border: 1px solid #354253; border-radius: 12px;
        padding: .8rem 1rem; margin: .35rem 0; }
    .status-card * { color: #f1f5f9 !important; }
    .small-muted { color: #cbd5e1; font-size: .9rem; }
    .api-dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: .5rem; vertical-align: middle; }
    .api-dot-online { background: #22c55e; box-shadow: 0 0 8px rgba(34,197,94,.65); }
    .api-dot-offline { background: #ef4444; box-shadow: 0 0 8px rgba(239,68,68,.45); }
    .api-dot-disabled { background: #94a3b8; }
    .api-dot-configured { background: #f59e0b; box-shadow: 0 0 8px rgba(245,158,11,.45); }
    div[data-testid="stChatMessage"] { background: #141b24; color: #f1f5f9;
        border: 1px solid #303c4b; border-radius: 14px; }
    [data-testid="stCaptionContainer"], .stMarkdown, .stText, p, li { color: #e2e8f0; }
    a { color: #7dd3fc !important; }
    div.stButton > button {
        background: #1b2430 !important; color: #f8fafc !important;
        border: 1px solid #475569 !important; border-radius: 10px;
    }
    div.stButton > button:hover { background: #263548 !important; border-color: #7dd3fc !important; }
    [data-testid="stAlert"] { background: #172332; color: #eaf2fb; border: 1px solid #33465c; }
    [data-testid="stChatInput"] { background: #111923 !important; border: 1px solid #46566a !important; }
    [data-testid="stChatInput"] textarea,
    [data-testid="stTextInput"] input { background: #111923 !important; color: #f8fafc !important; }
    [data-testid="stExpander"] { background: #111923; border: 1px solid #334155; }
    code, pre { color: #e2e8f0 !important; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading university sources and building the local search index…")
def load_knowledge_base() -> KnowledgeBase:
    return KnowledgeBase(data_dir=PROJECT_ROOT / "data", storage_dir=PROJECT_ROOT / "storage", build_dense=True)


@st.cache_data(ttl=60, show_spinner=False)
def cached_fastrouter_status(model_name: str, credential_fingerprint: str) -> dict[str, Any]:
    """Check FastRouter gateway/model availability without exposing or sending the key."""
    del credential_fingerprint  # Used only as a private cache invalidator when the key changes.
    return check_fastrouter_availability(os.getenv("FASTROUTER_API_KEY", "").strip() or None, model_name)


def _render_sources(result: dict[str, Any]) -> None:
    with st.expander("Sources and evidence", expanded=False):
        if not result.get("citations"):
            st.info("No source excerpt passed validation for this response.")
        local_number = 0
        web_number = 0
        for citation in result.get("citations", []):
            if citation.get("source_type", "").startswith("live_"):
                web_number += 1
                citation_label = f"W{web_number}"
            else:
                local_number += 1
                citation_label = f"E{local_number}"
            if citation.get("source_type", "").startswith("live_"):
                page = ("Live official-site search result" if citation.get("source_type") == "live_official_web_search"
                        else "Live web search result")
            else:
                page = f"PDF page {citation['page_number']}" if citation["page_number"] is not None else "Web snapshot (no PDF page)"
            st.markdown(f"**[{citation_label}] {citation['document_name']}** · {page} · `{citation['document_id']}`")
            st.caption(
                f"{citation['source_status']} · Authority {citation['authority_level']} · {citation['verification_status']} · "
                f"College: {citation['college_applicability']} · Campus: {citation['campus_applicability']}"
            )
            if citation.get("publication_date") or citation.get("effective_date"):
                st.caption(f"Publication date: {citation.get('publication_date') or 'not stated'} · Effective date: {citation.get('effective_date') or 'not stated'}")
            if citation.get("excerpt"):
                st.markdown(f"> {citation['excerpt']}")
            elif citation.get("source_type", "").startswith("live_"):
                st.caption("Live web search citation; check the linked page and its authority before relying on it.")
            else:
                st.caption("Retrieved local source excerpt.")
            if citation.get("source_url"):
                st.markdown(f"[Open source page]({citation['source_url']})")
            st.divider()
        if result.get("invalid_citations"):
            st.warning(f"{len(result['invalid_citations'])} citation(s) did not pass source-text validation and were excluded.")


def _render_agent_summary(result: dict[str, Any]) -> None:
    with st.expander("Agent Reasoning & Retrieved Evidence", expanded=False):
        summary = result.get("agent_summary", {})
        st.markdown(f"**Search plan:** {summary.get('planner', 'Not available')}")
        st.caption(summary.get("plan_note", ""))
        st.markdown(f"**Search operations:** {summary.get('search_operations', 0)} / {summary.get('operation_limit', 4)}")
        for op in result.get("operations", []):
            st.write(f"- `{op['tool']}` — {op['status']} — {op['hits']} hits")
        st.markdown(f"**Sources inspected:** {', '.join(summary.get('sources_inspected', [])) or 'None'}")
        st.markdown(f"**Citation check:** {summary.get('citation_validation', 'Not available')}")
        st.markdown(f"**Evidence check:** {summary.get('evidence_signal', 'Not available')}")
        st.markdown(f"**Online search completed:** {'Yes' if summary.get('online_fallback_used') else 'No'}")
        st.caption(f"Online search status: {summary.get('online_fallback_status', 'Status unavailable.')}")
        discrepancies = result.get("possible_discrepancies", [])
        if discrepancies:
            st.warning("The agent found possible source differences. These are review flags, not confirmed contradictions.")
            for item in discrepancies[:5]:
                st.write(f"- {', '.join(item['document_ids'])}: {item['status']}")
        else:
            st.write("No possible discrepancy was flagged among the retrieved passages.")


def _render_message(message: dict[str, Any]) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        result = message.get("result")
        if result and message["role"] == "assistant":
            st.caption(f"Mode: {result.get('mode', 'unknown')} · Evidence: {result.get('evidence_status', 'unknown')}")
            status = result.get("agent_summary", {}).get("online_fallback_status", "Online search status unavailable.")
            st.caption(f"Online search status: {status}")
            _render_sources(result)
            _render_agent_summary(result)
            if result.get("error"):
                st.warning(f"FastRouter could not complete the request: {result['error']}")


st.sidebar.markdown("## 🎓 AASTMT Academic AI")
model = st.sidebar.text_input("FastRouter model", value=os.getenv("FASTROUTER_MODEL", DEFAULT_FASTROUTER_MODEL), help="Uses FASTROUTER_MODEL from .env unless changed here.").strip() or DEFAULT_FASTROUTER_MODEL
api_key = os.getenv("FASTROUTER_API_KEY", "").strip()
use_fastrouter_ai = st.sidebar.toggle(
    "Use FastRouter AI (online)",
    value=False,
    help=("OFF: use local RAG and saved, source-checked answers only. ON: search local documents and request a live web search for every question, "
          "then answer from the available evidence through FastRouter."),
)
if use_fastrouter_ai and api_key:
    credential_fingerprint = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    fastrouter_status = cached_fastrouter_status(model, credential_fingerprint)
    fastrouter_ready = bool(fastrouter_status.get("available"))
    fastrouter_dot_class = "api-dot-configured" if fastrouter_ready else "api-dot-offline"
    fastrouter_status_text = fastrouter_status.get("message", "FastRouter status is unavailable.")
elif use_fastrouter_ai:
    fastrouter_ready = False
    fastrouter_dot_class = "api-dot-offline"
    fastrouter_status_text = "FastRouter is not configured for this app: add a replacement FASTROUTER_API_KEY to .env. Local RAG remains available."
else:
    fastrouter_ready = False
    fastrouter_dot_class = "api-dot-disabled"
    fastrouter_status_text = "AI is OFF. No FastRouter request is made; local RAG remains available."
st.sidebar.markdown(
    f"<div class='status-card'><span class='api-dot {fastrouter_dot_class}'></span>"
    f"<b>FastRouter status</b><br>{escape(fastrouter_status_text)}</div>",
    unsafe_allow_html=True,
)
st.sidebar.caption("ON sends every question and selected local excerpts to FastRouter Chat Completions and requests live web search. OFF stays offline and can reuse saved local answers. Model access, API key, connection, search quota, and account credits affect online requests.")
if st.sidebar.button("Reload documents from data", use_container_width=True):
    load_knowledge_base.clear()
    st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []
if st.sidebar.button("Clear conversation", use_container_width=True):
    st.session_state.messages = []
    st.rerun()

try:
    with st.spinner("Preparing the local knowledge base…"):
        kb = load_knowledge_base()
except FileNotFoundError as exc:
    st.error(f"Source manifest is missing: {exc}. Check data/source_manifest.json.")
    st.stop()
except RuntimeError as exc:
    st.error(f"No usable source documents were loaded. {exc}")
    st.stop()
except Exception as exc:
    st.error(f"The knowledge base could not start ({type(exc).__name__}). Check the installed requirements and source files.")
    st.exception(exc)
    st.stop()

status = kb.status()
mode_label = ("Local RAG + FastRouter configured" if fastrouter_ready
              else "Local RAG + online search requested (API unavailable)" if use_fastrouter_ai
              else "Local RAG only (offline mode)")
st.sidebar.markdown(f"<div class='status-card'><b>System mode</b><br>{mode_label}</div>", unsafe_allow_html=True)
st.sidebar.markdown(f"<div class='status-card'><b>Sources loaded</b><br>{status['documents']}</div>", unsafe_allow_html=True)
st.sidebar.markdown(f"<div class='status-card'><b>Text chunks</b><br>{status['chunks']}</div>", unsafe_allow_html=True)
saved_answers = AnswerMemory(kb.storage_dir).count(kb.corpus_fingerprint)
st.sidebar.markdown(f"<div class='status-card'><b>Saved offline answers</b><br>{saved_answers}</div>", unsafe_allow_html=True)
st.sidebar.caption("Source-checked local answers and FastRouter answers with official AASTMT citations are saved in storage/answer_memory.sqlite3. OFF mode can reuse saved answers and close paraphrases when local matching is available.")
st.sidebar.markdown(f"<div class='status-card'><b>Embedding model</b><br>{status['embedding_model']}</div>", unsafe_allow_html=True)
st.sidebar.caption(f"Search index: {status['mode']} · {status['vectors']} vectors")
if status["missing_sources"]:
    st.sidebar.warning("Missing sources: " + ", ".join(status["missing_sources"]))
if status["load_errors"]:
    with st.sidebar.expander("Source/index notes"):
        for error in status["load_errors"]:
            st.write(error)

st.markdown("""
<div class="hero">
  <h1>AASTMT AI Academic Assistant</h1>
  <p>Your intelligent assistant for understanding university academic regulations and student policies.</p>
</div>
""", unsafe_allow_html=True)

st.markdown("Ask about AASTMT, CAI, or another topic. With online AI ON, the assistant searches both project sources and the web; with it OFF, it uses project sources and saved answers.")

if not st.session_state.messages:
    st.info("Welcome. Try one of these questions to explore the knowledge base:")
    examples = [
        "What happens when a CAI student's GPA falls below 2.0?",
        "What minimum final exam mark does the CAI grading page state?",
        "What are the CAI scholarship requirements?",
        "What bus routes and fares are published for El Alamein?",
        "Can I take an extra course at another AASTMT college?",
        "Can I smoke inside an AASTMT building?",
        "What happens if a student gets into a fight?",
    ]
    cols = st.columns(2)
    for index, example in enumerate(examples):
        if cols[index % 2].button(example, key=f"example_{index}", use_container_width=True):
            st.session_state.pending_question = example

for message in st.session_state.messages:
    _render_message(message)

prompt = st.chat_input("Ask about academic regulations or student policies…", max_chars=1200)
question = prompt or st.session_state.pop("pending_question", None)
if question:
    clean_question = question.strip()
    if not clean_question:
        st.warning("Please type a question before sending.")
    elif len(clean_question) > 1200:
        st.warning("Please keep the question under 1,200 characters.")
    else:
        st.session_state.messages.append({"role": "user", "content": clean_question})
        with st.chat_message("user"):
            st.markdown(clean_question)
        with st.chat_message("assistant"):
            with st.spinner("Searching and checking source evidence…"):
                try:
                    result = run_agent(
                        clean_question, kb,
                        model=model, top_k=6, max_search_operations=4,
                        use_gemini_planner=False, use_gemini_generation=False,
                        allow_online_fallback=use_fastrouter_ai,
                        fastrouter_api_key=api_key or None,
                    )
                    st.markdown(result["answer"])
                    st.caption(f"Mode: {result['mode']} · Evidence: {result['evidence_status']}")
                    st.caption(f"Online search status: {result['agent_summary'].get('online_fallback_status', 'Status unavailable.')}")
                    _render_sources(result)
                    _render_agent_summary(result)
                    if result.get("error"):
                        st.warning(f"FastRouter note: {result['error']}")
                    st.session_state.messages.append({"role": "assistant", "content": result["answer"], "result": result})
                except ValueError as exc:
                    st.warning(str(exc))
                except Exception as exc:
                    safe_error = f"The assistant encountered an error ({type(exc).__name__}). Your local documents are still available; try again or use retrieval-only mode."
                    st.error(safe_error)
                    st.session_state.messages.append({"role": "assistant", "content": safe_error})
