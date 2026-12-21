"""Project-local cache for previously validated, source-grounded RAG answers."""
from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .retrieval import (KnowledgeBase, SearchHit, correct_query_spelling,
                        expand_policy_query, tokenize)

_STOPWORDS = {
    "a", "an", "and", "am", "are", "as", "at", "be", "can", "could", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "me", "my", "of", "on", "or", "the",
    "to", "was", "what", "when", "where", "which", "who", "will", "with", "would", "you",
}
_ATTENDANCE = {"absence", "attendance", "miss", "skip", "attend", "absenteeism"}
_LOAD = {"half", "light", "load", "term", "semester", "survive", "remain", "stay", "probation", "warning"}


def _query_intent(question: str) -> str:
    tokens = set(tokenize(question))
    if tokens & _ATTENDANCE and tokens & {"many", "often", "allowed", "limit", "maximum", "percentage", "percent", "times", "miss", "skip"}:
        return "attendance_limit"
    asks_duration = bool(tokens & {"term", "semester", "survive", "remain", "stay", "long", "duration"})
    if tokens & _LOAD and asks_duration:
        return "light_load_duration"
    if tokens & _LOAD:
        return "light_load_rule"
    if tokens & {"smoke", "cigarette", "vape", "hookah", "shisha"}:
        return "smoking_rule"
    if tokens & {"fight", "assault", "violence", "conduct"}:
        return "conduct_rule"
    if tokens & {"scholarship", "grant", "grants", "aid"}:
        return "scholarship"
    if tokens & {"bus", "buses", "transport", "transportation", "route", "fare", "fares", "commute"}:
        return "transport"
    if tokens & {"tuition", "fee", "fees", "payment", "invoice", "price", "cost"}:
        return "tuition"
    if tokens & {"faculty", "doctor", "professor", "lecturer", "instructor", "dean", "staff", "teacher"}:
        return "faculty"
    if tokens & {"appeal", "review", "remark", "remarking", "regrade", "recheck", "complaint"}:
        return "appeal"
    if tokens & {"fail", "failure", "retake", "repeat", "grade", "exam", "mark", "score"}:
        return "grade_policy"
    if (tokens & {"course", "elective", "class", "credit"}) and tokens & {
            "outside", "external", "cross", "another", "other", "extra", "university", "college", "elsewhere"}:
        return "external_course"
    # General local answers may also be reused for close paraphrases. Use a higher
    # similarity threshold below because these questions do not have a narrow intent tag.
    return "general"


def _normalize_question(question: str, kb: KnowledgeBase) -> str:
    corrected = correct_query_spelling(question, kb.vocabulary)
    return " ".join(token for token in tokenize(corrected) if token not in _STOPWORDS)


def _numbers(question: str) -> set[str]:
    return {value.casefold() for value in re.findall(r"\d+(?:\.\d+)?%?", question)}


def _duration_unit(question: str) -> str | None:
    tokens = set(tokenize(question))
    if tokens & {"year", "years"}:
        return "year"
    if tokens & {"term", "semester", "semesters"}:
        return "semester"
    return None


class AnswerMemory:
    """Project-local SQLite memory for validated RAG answers and cited Gemini answers.

    Local citations are revalidated against the current corpus. Saved online answers
    retain their official source URLs and are labeled with their saved date offline.
    """

    def __init__(self, storage_dir: str | Path):
        self.storage_dir = Path(storage_dir).resolve()
        self.path = self.storage_dir / "answer_memory.sqlite3"

    def _connect(self) -> sqlite3.Connection:
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=10)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS answers (
                corpus_fingerprint TEXT NOT NULL,
                intent TEXT NOT NULL,
                normalized_question TEXT NOT NULL,
                original_question TEXT NOT NULL,
                answer TEXT NOT NULL,
                citation_chunk_ids TEXT NOT NULL,
                question_vector TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (corpus_fingerprint, intent, normalized_question)
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS online_answers (
                corpus_fingerprint TEXT NOT NULL,
                intent TEXT NOT NULL,
                normalized_question TEXT NOT NULL,
                original_question TEXT NOT NULL,
                answer TEXT NOT NULL,
                citations_json TEXT NOT NULL,
                question_vector TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (corpus_fingerprint, intent, normalized_question)
            )
        """)
        connection.commit()
        return connection

    @contextmanager
    def _connection(self):
        """Commit or roll back, then close SQLite handles (important on Windows)."""
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _embedding(question: str, kb: KnowledgeBase) -> list[float] | None:
        if kb.index is None:
            return None
        try:
            corrected = correct_query_spelling(question, kb.vocabulary)
            expanded = expand_policy_query(corrected)
            return [float(value) for value in kb._embed([expanded])[0].tolist()]
        except Exception:
            return None

    def count(self, corpus_fingerprint: str | None = None) -> int:
        try:
            with self._connection() as connection:
                if corpus_fingerprint:
                    row = connection.execute(
                        """SELECT
                             (SELECT COUNT(*) FROM answers WHERE corpus_fingerprint = ?) +
                             (SELECT COUNT(*) FROM online_answers WHERE corpus_fingerprint = ?)""",
                        (corpus_fingerprint, corpus_fingerprint),
                    ).fetchone()
                else:
                    row = connection.execute(
                        "SELECT (SELECT COUNT(*) FROM answers) + (SELECT COUNT(*) FROM online_answers)"
                    ).fetchone()
                return int(row[0]) if row else 0
        except (OSError, sqlite3.Error):
            return 0

    def store(self, question: str, answer: str, citations: list[dict[str, Any]], kb: KnowledgeBase) -> bool:
        if not question.strip() or not answer.strip() or not citations:
            return False
        if any(not citation.get("chunk_id") or not kb.validate_citation(citation) for citation in citations):
            return False
        normalized = _normalize_question(question, kb)
        if not normalized:
            return False
        intent = _query_intent(question)
        vector = self._embedding(question, kb)
        try:
            with self._connection() as connection:
                connection.execute(
                    """INSERT OR REPLACE INTO answers
                       (corpus_fingerprint, intent, normalized_question, original_question, answer,
                        citation_chunk_ids, question_vector)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (kb.corpus_fingerprint, intent, normalized, question, answer,
                     json.dumps([citation["chunk_id"] for citation in citations]),
                     json.dumps(vector) if vector is not None else None),
                )
            return True
        except (OSError, sqlite3.Error, TypeError, ValueError):
            return False

    def store_online(self, question: str, answer: str, citations: list[dict[str, Any]], kb: KnowledgeBase) -> bool:
        """Persist an online answer only when it has local or official AASTMT citations."""
        if not question.strip() or not answer.strip() or not citations:
            return False
        safe_citations: list[dict[str, Any]] = []
        has_official_web = False
        for citation in citations:
            if citation.get("source_type") == "live_official_web_search":
                uri = citation.get("source_url", "")
                parsed = urlparse(uri)
                host = (parsed.hostname or "").casefold()
                if parsed.scheme != "https" or not (host == "aast.edu" or host.endswith(".aast.edu")):
                    continue
                safe_citations.append(citation)
                has_official_web = True
            elif citation.get("chunk_id") and kb.validate_citation(citation):
                safe_citations.append(citation)
        if not safe_citations or not has_official_web and not any(
                citation.get("source_type") != "live_web_search" for citation in safe_citations):
            return False
        normalized = _normalize_question(question, kb)
        if not normalized:
            return False
        intent = _query_intent(question)
        vector = self._embedding(question, kb)
        try:
            with self._connection() as connection:
                connection.execute(
                    """INSERT OR REPLACE INTO online_answers
                       (corpus_fingerprint, intent, normalized_question, original_question, answer,
                        citations_json, question_vector)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (kb.corpus_fingerprint, intent, normalized, question, answer,
                     json.dumps(safe_citations), json.dumps(vector) if vector is not None else None),
                )
            return True
        except (OSError, sqlite3.Error, TypeError, ValueError):
            return False

    def _lookup_online(self, question: str, kb: KnowledgeBase) -> dict[str, Any] | None:
        """Load a saved Gemini answer for offline use, preserving web links and its date."""
        normalized = _normalize_question(question, kb)
        if not normalized:
            return None
        intent = _query_intent(question)
        intents = ((intent, "exact_only") if intent == "general"
                   else (intent, "general", "exact_only"))
        placeholders = ", ".join("?" for _ in intents)
        try:
            with self._connection() as connection:
                rows = connection.execute(
                    """SELECT normalized_question, original_question, answer, citations_json,
                              question_vector, created_at
                       FROM online_answers WHERE corpus_fingerprint = ? AND intent IN (""" + placeholders + ")",
                    (kb.corpus_fingerprint, *intents),
                ).fetchall()
        except (OSError, sqlite3.Error):
            return None
        if not rows:
            return None
        candidate_vector = self._embedding(question, kb)
        input_numbers = _numbers(question)
        best: tuple[float, Any] | None = None
        for row in rows:
            saved_normalized, saved_question, answer, citations_json, vector_json, created_at = row
            saved_numbers = _numbers(saved_question)
            if input_numbers and saved_numbers and input_numbers != saved_numbers:
                continue
            input_unit, saved_unit = _duration_unit(question), _duration_unit(saved_question)
            if input_unit and saved_unit and input_unit != saved_unit:
                continue
            if normalized == saved_normalized:
                score = 1.0
            elif candidate_vector is None or not vector_json:
                continue
            else:
                try:
                    saved_vector = json.loads(vector_json)
                    if len(candidate_vector) != len(saved_vector):
                        continue
                    score = sum(a * b for a, b in zip(candidate_vector, saved_vector))
                except (TypeError, ValueError, json.JSONDecodeError):
                    continue
                if score < (0.88 if intent == "general" else 0.80):
                    continue
            if best is None or score > best[0]:
                best = (score, (answer, citations_json, saved_question, created_at))
        if best is None:
            return None
        answer, citations_json, saved_question, created_at = best[1]
        try:
            citations = json.loads(citations_json)
        except (TypeError, json.JSONDecodeError):
            return None
        chunks_by_id = {chunk.chunk_id: chunk for chunk in kb.chunks}
        local_chunks = []
        for citation in citations:
            if citation.get("source_type", "").startswith("live_"):
                parsed = urlparse(citation.get("source_url", ""))
                if parsed.scheme != "https" or not parsed.hostname:
                    return None
                continue
            chunk = chunks_by_id.get(citation.get("chunk_id"))
            if chunk is None or not kb.validate_citation(citation):
                return None
            local_chunks.append(chunk)
        if not citations:
            return None
        current_citations = [kb.citation_for(chunk) for chunk in local_chunks]
        current_citations.extend(citation for citation in citations
                                if citation.get("source_type", "").startswith("live_"))
        source_ids = sorted({chunk.document_id for chunk in local_chunks})
        source_metadata = [kb.inspect_source_metadata(document_id) for document_id in source_ids]
        source_metadata = [source for source in source_metadata if source]
        hits = [SearchHit(chunk, score=1.0, rank=rank) for rank, chunk in enumerate(local_chunks, 1)]
        return {
            "question": question,
            "model": "saved Gemini answer",
            "answer": (f"**Saved online answer (last searched {created_at} UTC).** This is an offline copy; "
                       f"check the linked official page for current policy.\n\n{answer}"),
            "mode": "cached online answer",
            "evidence_status": "reused from local storage; saved web information may have changed",
            "citations": current_citations,
            "hits": hits,
            "sources_inspected": source_metadata,
            "operations": [],
            "possible_discrepancies": [],
            "invalid_citations": [],
            "error": None,
            "evidence_signal": {"sufficient": True, "reason": "revalidated saved online answer", "matched_query_terms": []},
            "agent_summary": {
                "planner": "project-local online-answer memory",
                "plan_note": f"Reused a saved online answer for: {saved_question}",
                "search_operations": 0,
                "operation_limit": 0,
                "tools_executed": [],
                "sources_inspected": source_ids,
                "citation_validation": "local citations were revalidated; saved web links are retained",
                "evidence_signal": "reused saved online answer",
                "possible_discrepancy_count": 0,
                "generation_mode": "cached online answer",
                "online_fallback_used": False,
                "online_fallback_attempted": False,
                "online_fallback_status": f"Reused saved answer from {created_at} UTC; no online request was made.",
                "answer_memory_hit": True,
            },
        }

    def lookup(self, question: str, kb: KnowledgeBase) -> dict[str, Any] | None:
        online_cached = self._lookup_online(question, kb)
        if online_cached:
            return online_cached
        normalized = _normalize_question(question, kb)
        if not normalized:
            return None
        intent = _query_intent(question)
        try:
            with self._connection() as connection:
                intents = ((intent, "exact_only") if intent == "general"
                           else (intent, "general", "exact_only"))
                placeholders = ", ".join("?" for _ in intents)
                rows = connection.execute(
                    """SELECT normalized_question, original_question, answer, citation_chunk_ids, question_vector
                       FROM answers WHERE corpus_fingerprint = ? AND intent IN (""" + placeholders + ")",
                    (kb.corpus_fingerprint, *intents),
                ).fetchall()
        except (OSError, sqlite3.Error):
            return None
        if not rows:
            return None

        candidate_vector = self._embedding(question, kb)
        input_numbers = _numbers(question)
        best: tuple[float, Any] | None = None
        for row in rows:
            saved_normalized, saved_question, answer, chunk_ids_json, vector_json = row
            saved_numbers = _numbers(saved_question)
            if input_numbers and saved_numbers and input_numbers != saved_numbers:
                continue
            input_unit, saved_unit = _duration_unit(question), _duration_unit(saved_question)
            if input_unit and saved_unit and input_unit != saved_unit:
                continue
            if normalized == saved_normalized:
                score = 1.0
            elif candidate_vector is None or not vector_json:
                continue
            else:
                try:
                    saved_vector = json.loads(vector_json)
                    if len(candidate_vector) != len(saved_vector):
                        continue
                    score = sum(a * b for a, b in zip(candidate_vector, saved_vector))
                except (TypeError, ValueError, json.JSONDecodeError):
                    continue
                # Keep paraphrase reuse conservative; topic intent and numeric constraints
                # must also match. No fuzzy cache reuse is attempted without embeddings.
                threshold = 0.88 if intent == "general" else 0.80
                if score < threshold:
                    continue
            if best is None or score > best[0]:
                best = (score, (answer, chunk_ids_json, saved_question))
        if best is None:
            return None

        answer, chunk_ids_json, saved_question = best[1]
        try:
            wanted_ids = json.loads(chunk_ids_json)
        except (TypeError, json.JSONDecodeError):
            return None
        chunks_by_id = {chunk.chunk_id: chunk for chunk in kb.chunks}
        chunks = [chunks_by_id[chunk_id] for chunk_id in wanted_ids if chunk_id in chunks_by_id]
        if not chunks or len(chunks) != len(wanted_ids):
            return None
        citations = [kb.citation_for(chunk) for chunk in chunks]
        if any(not kb.validate_citation(citation) for citation in citations):
            return None
        hits = [SearchHit(chunk, score=1.0, rank=rank) for rank, chunk in enumerate(chunks, 1)]
        source_ids = sorted({chunk.document_id for chunk in chunks})
        source_metadata = [kb.inspect_source_metadata(document_id) for document_id in source_ids]
        source_metadata = [source for source in source_metadata if source]
        return {
            "question": question,
            "model": "local answer memory",
            "answer": answer,
            "mode": "cached local RAG",
            "evidence_status": "served from project-local answer memory; citations revalidated against current sources",
            "citations": citations,
            "hits": hits,
            "sources_inspected": source_metadata,
            "operations": [],
            "possible_discrepancies": [],
            "invalid_citations": [],
            "error": None,
            "evidence_signal": {"sufficient": True, "reason": "validated local answer-memory match",
                                "matched_query_terms": []},
            "agent_summary": {
                "planner": "project-local answer memory",
                "plan_note": f"Reused a validated answer saved for: {saved_question}",
                "search_operations": 0,
                "operation_limit": 0,
                "tools_executed": [],
                "sources_inspected": source_ids,
                "citation_validation": "cached citations matched the current source text",
                "evidence_signal": "validated local answer-memory match",
                "possible_discrepancy_count": 0,
                "generation_mode": "cached local RAG",
                "online_fallback_used": False,
                "online_fallback_attempted": False,
                "online_fallback_status": "Skipped because a validated local answer-memory match was used.",
                "answer_memory_hit": True,
            },
        }
