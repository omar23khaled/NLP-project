"""Bounded tool-using research assistant over the local AASTMT sources."""
from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from collections import Counter
from typing import Any

from .answer_memory import AnswerMemory
from .rag import (DEFAULT_FASTROUTER_MODEL, DEFAULT_GEMINI_MODEL, evidence_signal,
                  generate_fastrouter_online_search_answer, generate_grounded_answer,
                  get_gemini_client, retrieval_only_answer, validate_citations)
from .retrieval import (KnowledgeBase, SearchHit, correct_query_spelling, expand_policy_query,
                        focused_policy_queries, tokenize)

ALLOWED_SEARCH_TOOLS = {"bm25_search", "dense_search", "hybrid_search"}
MAX_SEARCH_OPERATIONS = 4


def bm25_search(kb: KnowledgeBase, query: str, top_k: int = 6) -> list[SearchHit]:
    return kb.bm25_search(query, top_k)


def dense_search(kb: KnowledgeBase, query: str, top_k: int = 6) -> list[SearchHit]:
    return kb.dense_search(query, top_k)


def hybrid_search(kb: KnowledgeBase, query: str, top_k: int = 6) -> list[SearchHit]:
    return kb.hybrid_search(query, top_k)


def inspect_source_metadata(kb: KnowledgeBase, document_id: str) -> dict[str, Any] | None:
    return kb.inspect_source_metadata(document_id)


def compare_evidence(hits: list[SearchHit]) -> dict[str, Any]:
    """Compare overlapping evidence conservatively; flags are leads for review, not verdicts."""
    pairs: list[dict[str, Any]] = []
    generic = {"the", "and", "or", "to", "of", "in", "on", "for", "a", "an", "is", "are", "be", "as", "by", "with", "from", "student", "students", "university", "aastmt", "cai", "must", "may", "shall", "will", "course", "courses"}

    def assertions(text: str) -> list[dict[str, Any]]:
        result = []
        for segment in re.split(r"[.!?;\n]+", text):
            values = re.findall(r"\d+(?:\.\d+)?%?", segment)
            terms = {term for term in tokenize(segment) if term not in generic and not re.fullmatch(r"\d+(?:\.\d+)?%?", term)}
            if values and len(terms) >= 3:
                normalized = re.sub(r"\d+(?:\.\d+)?%?", " number ", segment.casefold())
                normalized = re.sub(r"\s+", " ", normalized).strip()
                negated = bool(re.search(r"\b(no|not|never|prohibit|prohibited|shall not|cannot)\b", segment, re.I))
                result.append({"values": values, "terms": terms, "normalized": normalized, "negated": negated})
        return result

    unique: list[SearchHit] = []
    seen: set[str] = set()
    for hit in hits:
        if hit.chunk.chunk_id not in seen:
            unique.append(hit)
            seen.add(hit.chunk.chunk_id)
    for i, left in enumerate(unique):
        left_assertions = assertions(left.chunk.text)
        for right in unique[i + 1:]:
            different_sources = left.chunk.document_id != right.chunk.document_id
            if not different_sources:
                continue
            for left_claim in left_assertions:
                for right_claim in assertions(right.chunk.text):
                    overlap = len(left_claim["terms"] & right_claim["terms"])
                    similarity = SequenceMatcher(None, left_claim["normalized"], right_claim["normalized"]).ratio()
                    if overlap < 4 or similarity < 0.58:
                        continue
                    left_values = {float(value.rstrip("%")) for value in left_claim["values"]}
                    right_values = {float(value.rstrip("%")) for value in right_claim["values"]}
                    numeric_difference = left_values != right_values and bool(left_values and right_values)
                    negation_difference = left_claim["negated"] != right_claim["negated"]
                    if numeric_difference or negation_difference:
                        pairs.append({
                            "document_ids": [left.chunk.document_id, right.chunk.document_id],
                            "overlap_terms": overlap, "text_similarity": round(similarity, 3),
                            "numbers_left": left_claim["values"], "numbers_right": right_claim["values"],
                            "negation_differs": negation_difference,
                            "status": "possible discrepancy; inspect full context and dates",
                        })
                        if len(pairs) >= 12:
                            break
                if len(pairs) >= 12:
                    break
            if len(pairs) >= 12:
                break
    return {"possible_discrepancies": pairs, "unique_sources": sorted({hit.chunk.document_id for hit in unique})}


def validate_citations_tool(kb: KnowledgeBase, hits: list[SearchHit]) -> dict[str, Any]:
    valid, invalid = validate_citations(kb, hits)
    return {"valid": valid, "invalid": invalid, "all_valid": not invalid}


def _deterministic_plan(question: str, dense_available: bool) -> list[dict[str, str]]:
    # Exact-value/rule questions benefit from lexical matching; broad natural-language questions use dense search.
    has_rule_marker = bool(re.search(r"\b(gpa|credit|hour|percent|percentage|article|grade|mark|attendance|minimum|maximum|rule|policy|date)\b|\d", question, re.I))
    primary = "bm25_search" if has_rule_marker or not dense_available else "dense_search"
    alternative = "dense_search" if primary == "bm25_search" and dense_available else "bm25_search"
    plan = [{"tool": primary, "query": question}, {"tool": "hybrid_search", "query": question}]
    if alternative != primary:
        plan.append({"tool": alternative, "query": question})
    return plan


def _gemini_plan(question: str, client: Any, model: str, dense_available: bool) -> tuple[list[dict[str, str]] | None, str | None]:
    if client is None:
        return None, None
    prompt = f"""Choose a bounded retrieval plan for an academic policy question.
Return ONLY JSON shaped like {{"searches":[{{"tool":"bm25_search|dense_search|hybrid_search","query":"short search query"}}]}}.
Return at most two searches. Do not answer the student. Use focused queries, preserve numbers and negation.
Question: {question}
Dense search available: {dense_available}
"""
    try:
        response = client.models.generate_content(model=model, contents=prompt, config={"temperature": 0.0})
        payload = json.loads((getattr(response, "text", None) or "").strip())
        searches = payload.get("searches", [])
        valid = []
        for item in searches[:2]:
            tool = item.get("tool")
            query = str(item.get("query", "")).strip()[:300]
            if tool in ALLOWED_SEARCH_TOOLS and query and (tool != "dense_search" or dense_available):
                valid.append({"tool": tool, "query": query})
        if valid:
            return valid, "Gemini suggested a bounded search plan; tool names and query lengths were validated."
    except Exception:
        pass
    return None, None


def run_agent(question: str, kb: KnowledgeBase, api_key: str | None = None,
              model: str | None = None, top_k: int = 6,
              max_search_operations: int = MAX_SEARCH_OPERATIONS,
              use_gemini_planner: bool = False,
              use_gemini_generation: bool = False,
              allow_online_fallback: bool = False,
              fastrouter_api_key: str | None = None,
              use_answer_memory: bool = True,
              answer_memory: AnswerMemory | None = None) -> dict[str, Any]:
    """Plan and execute real retrieval tools, inspect sources, then ground or abstain."""
    question = (question or "").strip()
    if not question:
        raise ValueError("Enter a question before running the assistant.")
    if len(question) > 1200:
        raise ValueError("Please keep questions under 1,200 characters.")
    retrieval_question = correct_query_spelling(question, kb.vocabulary)
    budget = max(1, min(int(max_search_operations), MAX_SEARCH_OPERATIONS))
    selected_model = model or (DEFAULT_FASTROUTER_MODEL if allow_online_fallback else DEFAULT_GEMINI_MODEL)
    memory = answer_memory or AnswerMemory(kb.storage_dir)
    # Online mode must perform a fresh local search and live online search for each question.
    # Offline mode can reuse only source-validated answers from the project-local SQLite cache.
    if use_answer_memory and not allow_online_fallback:
        cached = memory.lookup(question, kb)
        if cached:
            cached["question"] = question
            cached["model"] = selected_model
            return cached
    planner_client = None
    planner_note = None
    focused_queries = focused_policy_queries(retrieval_question)
    if focused_queries:
        plan = [{"tool": "hybrid_search", "query": retrieval_question}]
        plan.extend({"tool": "bm25_search", "query": query, "weight": weight}
                    for query, weight in focused_queries)
        planner_mode = "local policy vocabulary planner"
        planner_note = "A local policy query expansion maps common student wording to conduct or academic-rule terms."
    else:
        if use_gemini_planner:
            try:
                planner_client = get_gemini_client(api_key)
            except Exception:
                planner_client = None
        plan, planner_note = _gemini_plan(retrieval_question, planner_client, selected_model, kb.index is not None) if planner_client else (None, None)
        if not plan:
            plan = _deterministic_plan(question, kb.index is not None)
            planner_mode = "deterministic retrieval planner"
        else:
            planner_mode = "Gemini-assisted retrieval planner"
        expanded_query = expand_policy_query(retrieval_question)
        if expanded_query != retrieval_question and len(plan) < budget:
            plan.append({"tool": "bm25_search", "query": expanded_query, "weight": 4.0})
    plan = plan[:budget]

    tool_map = {"bm25_search": bm25_search, "dense_search": dense_search, "hybrid_search": hybrid_search}
    aggregated: dict[str, dict[str, Any]] = {}
    operations: list[dict[str, Any]] = []

    def add_results(found: list[SearchHit], weight: float = 1.0) -> None:
        for rank, hit in enumerate(found, 1):
            row = aggregated.setdefault(hit.chunk.chunk_id, {"chunk": hit.chunk, "score": 0.0,
                                                               "bm25_score": hit.bm25_score,
                                                               "dense_score": hit.dense_score})
            row["score"] += weight / (60 + rank)
            if hit.bm25_score is not None:
                row["bm25_score"] = hit.bm25_score
            if hit.dense_score is not None:
                row["dense_score"] = hit.dense_score
    for planned in plan:
        tool_name = planned["tool"]
        if tool_name == "dense_search" and kb.index is None:
            operations.append({"tool": tool_name, "query": planned["query"], "hits": 0,
                               "status": "skipped: dense index unavailable"})
            continue
        try:
            found = tool_map[tool_name](kb, planned["query"], max(top_k, 4))
            add_results(found, float(planned.get("weight", 1.0)))
            operations.append({"tool": tool_name, "query": planned["query"], "hits": len(found), "status": "executed"})
        except Exception as exc:
            operations.append({"tool": tool_name, "query": planned["query"], "hits": 0,
                               "status": f"failed: {type(exc).__name__}"})
    # If retrieval is empty, spend one bounded operation on a lexical fallback.
    if not aggregated and len(operations) < budget:
        fallback = "bm25_search" if kb.index is not None else "hybrid_search"
        try:
            found = tool_map[fallback](kb, retrieval_question, max(top_k, 4))
            add_results(found)
            operations.append({"tool": fallback, "query": retrieval_question, "hits": len(found), "status": "executed fallback"})
        except Exception as exc:
            operations.append({"tool": fallback, "query": question, "hits": 0,
                               "status": f"failed: {type(exc).__name__}"})
    # Merge different tool rankings with rank fusion so unrelated score scales are never compared.
    hits: list[SearchHit] = []
    documents_seen: dict[str, int] = {}
    for row in sorted(aggregated.values(), key=lambda item: item["score"], reverse=True):
        document_id = row["chunk"].document_id
        if documents_seen.get(document_id, 0) >= 2:
            continue
        documents_seen[document_id] = documents_seen.get(document_id, 0) + 1
        hits.append(SearchHit(row["chunk"], row["score"], bm25_score=row["bm25_score"], dense_score=row["dense_score"]))
        if len(hits) >= max(top_k, 1):
            break
    for rank, hit in enumerate(hits, 1):
        hit.rank = rank

    comparison = compare_evidence(hits)
    inspected_ids = sorted({hit.chunk.document_id for hit in hits})
    inspected_sources = [inspect_source_metadata(kb, doc_id) for doc_id in inspected_ids]
    inspected_sources = [source for source in inspected_sources if source]
    citation_report = validate_citations_tool(kb, hits)
    signal = evidence_signal(retrieval_question, hits)
    asks_conflict_handling = bool(re.search(r"\b(contradict|contradiction|conflict|conflicting)\b", retrieval_question, re.I)
                                  and re.search(r"\b(document|documents|source|sources|rules|policies)\b", retrieval_question, re.I))
    # When the toggle is ON, always send the question through online Search, regardless of
    # its wording, topic classifier, or local evidence score. Local RAG excerpts are passed
    # into that call so the response can use both sources.
    online_fallback_attempted = bool(allow_online_fallback)
    if allow_online_fallback:
        generation = {
            "answer": "", "mode": "online search pending", "model": selected_model,
            "evidence_status": "local retrieval completed; live search will be attempted",
            "citations": [], "invalid_citations": citation_report["invalid"], "error": None,
        }
    elif asks_conflict_handling:
        generation = {
            "answer": (
                "This project compares retrieved passages, shows their source scope and dates, and flags possible "
                "differences for review instead of silently choosing a rule. I did not retrieve an official source "
                "that defines AASTMT's process for resolving policy conflicts, so please confirm the applicable rule "
                "with the relevant university department."
            ),
            "mode": "agent transparency",
            "model": selected_model,
            "evidence_status": "explains project behavior; no official conflict-resolution procedure was retrieved",
            "citations": [], "invalid_citations": citation_report["invalid"], "error": None,
        }
    elif use_gemini_generation:
        generation = generate_grounded_answer(
            retrieval_question, kb, hits, api_key=api_key, model=selected_model,
            client=planner_client if planner_client else None,
        )
    else:
        valid_citations, invalid_citations = validate_citations(kb, hits)
        if not signal["sufficient"] or not valid_citations:
            answer = "I could not find clearly relevant evidence in the available sources, so I cannot answer from the current knowledge base."
            mode = "abstained"
            evidence_status = "insufficient"
        else:
            answer = retrieval_only_answer(retrieval_question, valid_citations, signal)
            mode = "local RAG"
            evidence_status = "retrieved from local sources; answer uses cited evidence"
        generation = {"answer": answer, "mode": mode, "model": selected_model,
                      "evidence_status": evidence_status, "citations": valid_citations,
                      "invalid_citations": invalid_citations, "error": None}
    if online_fallback_attempted:
        online_result = generate_fastrouter_online_search_answer(
            question, api_key=fastrouter_api_key, model=selected_model,
            local_citations=citation_report["valid"] if signal["sufficient"] else [],
        )
        # If online access failed but local RAG has enough validated evidence, preserve a
        # useful offline answer instead of replacing it with the search error message.
        if online_result.get("error") and signal["sufficient"] and citation_report["valid"]:
            online_result.update({
                "answer": retrieval_only_answer(retrieval_question, citation_report["valid"], signal),
                "mode": "local RAG (online search unavailable)",
                "evidence_status": "online search failed; answered from validated local evidence",
                "citations": citation_report["valid"],
            })
        generation = online_result
    online_fallback_used = bool(generation.get("online_search_completed"))
    mode = generation["mode"]
    if online_fallback_used and any(citation.get("source_type") == "live_official_web_search"
                                    for citation in generation.get("online_citations", [])):
        fallback_status = "Online search ran and returned official AASTMT source links."
    elif online_fallback_used and generation.get("online_citations"):
        fallback_status = "Online search ran and returned web source links; check their authority before applying them to AASTMT policy."
    elif online_fallback_used:
        fallback_status = "Online search ran, but returned no source links; local evidence was included when available."
    elif generation.get("online_request_completed"):
        fallback_status = "FastRouter answered, but its response did not record a web-search call. Check the source panel."
    elif not allow_online_fallback:
        fallback_status = "Online search is OFF; only local RAG and saved local answers were used."
    elif generation.get("error") and "FASTROUTER_API_KEY" in generation["error"]:
        fallback_status = "Online search was requested but no FastRouter key is configured."
    elif generation.get("error") and "HTTP 429" in generation["error"]:
        fallback_status = "Attempted, but FastRouter rate limit or model quota was reached (HTTP 429)."
    elif generation.get("error") and "HTTP 402" in generation["error"]:
        fallback_status = "Attempted, but FastRouter reports insufficient credits (HTTP 402)."
    elif generation.get("error") and "HTTP 401" in generation["error"]:
        fallback_status = "Attempted, but FastRouter rejected the API key (HTTP 401)."
    elif generation.get("error") and "HTTP 403" in generation["error"]:
        fallback_status = "Attempted, but FastRouter denied access to the account or model (HTTP 403)."
    elif generation.get("error") and "HTTP 404" in generation["error"]:
        fallback_status = "Attempted, but FastRouter did not find the selected model or Chat Completions endpoint (HTTP 404)."
    elif generation.get("error") and "HTTP 502" in generation["error"]:
        fallback_status = "Attempted, but FastRouter could not get a valid response from the selected model (HTTP 502)."
    elif generation.get("error"):
        fallback_status = f"Online search was requested but the FastRouter request failed ({generation['error'].split(':', 1)[0]})."
    else:
        fallback_status = "Online search did not return a verified answer."
    operational_summary = {
        "planner": planner_mode,
        "plan_note": planner_note or "The local rule-based plan selected tools from question form and available indexes.",
        "search_operations": len([item for item in operations if item["status"].startswith("executed")]),
        "operation_limit": budget,
        "tools_executed": operations,
        "sources_inspected": inspected_ids,
        "citation_validation": "all displayed excerpts matched the source text" if citation_report["all_valid"] else "some excerpts failed validation",
        "evidence_signal": signal["reason"],
        "possible_discrepancy_count": len(comparison["possible_discrepancies"]),
        "generation_mode": mode,
        "online_fallback_used": online_fallback_used,
        "online_fallback_attempted": online_fallback_attempted,
        "online_fallback_status": fallback_status,
    }
    result = {
        "question": question,
        "answer": generation["answer"],
        "mode": mode,
        "model": generation["model"],
        "evidence_status": generation["evidence_status"],
        "evidence_signal": signal,
        "hits": hits,
        "citations": (generation.get("citations", []) if online_fallback_used
                      else citation_report["valid"] if signal["sufficient"] else []),
        "invalid_citations": citation_report["invalid"],
        "sources_inspected": inspected_sources,
        "possible_discrepancies": comparison["possible_discrepancies"],
        "operations": operations,
        "agent_summary": operational_summary,
        "error": generation["error"],
    }
    if use_answer_memory and signal["sufficient"] and citation_report["valid"]:
        # Store a strictly local, revalidated answer even when the visible answer also
        # used web search. Offline mode must never depend on or silently reuse web-only claims.
        local_answer = retrieval_only_answer(retrieval_question, citation_report["valid"], signal)
        memory.store(retrieval_question, local_answer, citation_report["valid"], kb)
    if use_answer_memory and online_fallback_used and not generation.get("error"):
        # Keep the actual FastRouter response as an offline copy only when it cites a
        # validated local passage or an official AASTMT web page. Online mode still
        # performs a fresh search on the next turn; offline mode can reuse this copy.
        official_web_citations = [
            citation for citation in generation.get("online_citations", [])
            if citation.get("source_type") == "live_official_web_search"
        ]
        local_citations = citation_report["valid"] if signal["sufficient"] else []
        memory.store_online(
            retrieval_question, generation["answer"],
            local_citations + official_web_citations, kb,
        )
    return result
