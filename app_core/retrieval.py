"""Source-aware PDF/web ingestion and BM25, FAISS, and hybrid retrieval."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import fitz
import numpy as np
from rank_bm25 import BM25Okapi

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_MANIFEST = DEFAULT_DATA_DIR / "source_manifest.json"
DEFAULT_STORAGE_DIR = PROJECT_ROOT / "storage"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 900
CHUNK_OVERLAP = 140
TOKEN_PATTERN = re.compile(r"[a-zA-Z]+(?:['’][a-zA-Z]+)?|\d+(?:\.\d+)?%?|[\u0600-\u06ff]+")
TOKEN_NORMALIZATION = {
    "smoking": "smoke", "smoked": "smoke", "smokes": "smoke",
    "fighting": "fight", "fights": "fight", "fought": "fight",
    "assaulted": "assault", "assaults": "assault",
    "absent": "absence", "absences": "absence", "absenteeism": "absence",
    "terms": "term", "semesters": "semester", "survived": "survive",
    "exams": "exam", "examination": "exam", "examinations": "exam",
    "failed": "fail", "fails": "fail", "failing": "fail", "failure": "fail", "failures": "fail",
    "courses": "course", "grades": "grade", "retakes": "retake",
    "repeated": "repeat", "repeating": "repeat",
    "cigarettes": "cigarette", "cigars": "cigar",
    "vaping": "vape", "vaped": "vape", "hookahs": "hookah",
    "verbally": "verbal", "physically": "physical",
    "buildings": "building", "facilities": "facility",
    "violations": "violation", "violating": "violate",
}
COMMON_SPELLING_FIXES = {
    "absense": "absence", "absance": "absence", "abscent": "absence",
    "attendence": "attendance", "attendace": "attendance",
    "regualtion": "regulation", "regulaton": "regulation", "regultion": "regulation",
    "semster": "semester", "semetser": "semester", "semseter": "semester",
    "halflod": "half load", "halflode": "half load",
}


def preprocess_text(text: str) -> str:
    """Normalize extracted text while preserving values, punctuation, and negation."""
    text = unicodedata.normalize("NFKC", text or "")
    text = text.replace("\u00ad", "").replace("\x00", "")
    text = re.sub(r"[\u200b-\u200f\ufeff]", "", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n+ *", "\n", text)
    return text.strip()


def tokenize(text: str) -> list[str]:
    """Keep numbers and negations as searchable tokens."""
    return [TOKEN_NORMALIZATION.get(item.casefold().replace("’", "'"), item.casefold().replace("’", "'"))
            for item in TOKEN_PATTERN.findall(text or "")]


def correct_query_spelling(query: str, vocabulary: set[str] | None = None) -> str:
    """Correct clear typos against the local corpus without changing the user's displayed text."""
    known = vocabulary or set()

    def replace(match: re.Match[str]) -> str:
        raw = match.group(0)
        word = raw.casefold().replace("’", "'")
        if word in COMMON_SPELLING_FIXES:
            return COMMON_SPELLING_FIXES[word]
        canonical = TOKEN_NORMALIZATION.get(word, word)
        if canonical in known or len(word) < 5 or not known:
            return canonical
        candidates = [candidate for candidate in known
                      if candidate[:1] == word[:1] and abs(len(candidate) - len(word)) <= 2]
        ranked = sorted(((SequenceMatcher(None, word, candidate).ratio(), candidate)
                         for candidate in candidates), reverse=True)
        if ranked and ranked[0][0] >= 0.86 and (len(ranked) == 1 or ranked[0][0] - ranked[1][0] >= 0.025):
            return ranked[0][1]
        return canonical

    return TOKEN_PATTERN.sub(replace, unicodedata.normalize("NFKC", query or ""))


def expand_policy_query(query: str) -> str:
    """Add small, explicit vocabulary expansions for common student phrasing."""
    terms = set(tokenize(query))
    additions: list[str] = []
    if terms & {"smoke", "cigarette", "cigar", "vape", "hookah", "shisha", "tobacco"}:
        additions.extend([
            "smoking policy", "cigarettes", "electronic cigarettes", "electronic smoking",
            "vape", "hookah", "shisha", "inside Academy buildings and facilities",
            "student affairs behavioral violation",
        ])
    if terms & {"fight", "assault", "violence", "violent", "hit", "punched"}:
        additions.extend([
            "student conduct", "physically or verbally offensive behavior to a person", "Article Ten violation",
            "incident report investigation Student Affairs Committee appropriate disciplinary action",
            "suspended pending investigation", "triggering violence fueling conflicts",
        ])
    if "gpa" in terms and ("load" in terms or "half" in terms or "credit" in terms):
        additions.extend(["academic probation", "GPA below 2.00", "academic load", "light load", "12 credit hours"])
    if terms & {"absence", "attendance", "miss", "missed"}:
        additions.extend(["attendance absence percentage of course hours", "15% without acceptable excuse",
                          "20% with acceptable excuse", "forced withdrawal"])
    if "load" in terms and terms & {"half", "light", "semester", "term", "survive", "remain", "stay", "probation", "warning", "gpa"}:
        additions.extend(["academic probation warning list below GPA 2.0", "maximum 12 credit hours light load",
                          "maximum limit 3 consecutive semesters", "dismissed by end of third semester"])
    if terms & {"fail", "exam", "grade", "retake", "repeat"}:
        additions.extend(["failed course F failing grade recorded permanent report semester cumulative GPA",
                          "failed courses must repeat retake course grade maximum B 3.00",
                          "course pass 50/100 total 12/40 final exam academic probation GPA below 2.0"])
    if terms & {"scholarship", "scholarships", "grant", "grants", "financial", "aid"}:
        additions.extend(["CAI excellence scholarship highest cumulative GPA at least 3.4 15 students major full tuition semester no summer regular attendance",
                          "student scholarship eligibility tuition exemption same major previous study hours completed"])
    if terms & {"bus", "buses", "transport", "transportation", "route", "routes", "fare", "fares", "commute"}:
        additions.extend(["El Alamein student bus routes Alexandria timetable stops fares transportation fees Wi-Fi GPS",
                          "AASTMT Alamein campus transportation Student Affairs bus service additional fees"])
    if terms & {"fee", "fees", "tuition", "cost", "costs", "payment", "invoice", "price", "prices"}:
        additions.extend(["2026-2027 tuition fees bulletin College Artificial Intelligence Alamein categories A 68% B 63% C term tuition USD",
                          "CAI Alamein current tuition amount fee category financial aid scholarship additional transport housing fees"])
    if terms & {"faculty", "doctor", "doctors", "professor", "professors", "lecturer", "lecturers", "instructor", "instructors", "dean", "staff", "teacher", "teachers"}:
        additions.extend(["College of Artificial Intelligence El Alamein faculty staff dean vice dean head department associate professor teaching assistant",
                          "CAI Alamein faculty roster official staff directory"])
    if terms & {"course", "courses", "elective", "electives", "class", "classes", "credit", "credits"} and terms & {"outside", "external", "cross", "another", "other", "extra", "university", "college", "elsewhere"}:
        additions.extend(["AASTMT Article 13 taking courses at other universities prior college approval one complete semester equivalent course maximum 50 percent",
                          "CAI cross college registration extra elective at another AASTMT college current approval policy academic advisor"])
    if terms & {"appeal", "appeals", "review", "remark", "remarking", "regrade", "recheck", "complaint", "complaints", "rights"}:
        additions.extend(["AASTMT student appeals Article 22 academic rule special circumstances Academy President",
                          "student grade review appeal deadline CAI El Alamein official student appeal portal"])
    if terms & {"contact", "contacts", "email", "phone", "telephone", "whatsapp"}:
        additions.extend(["College of Artificial Intelligence El Alamein contact cai@aast.edu WhatsApp phone",
                          "AASTMT CAI student office contact information official"])
    return query if not additions else f"{query} {' '.join(additions)}"


def focused_policy_queries(query: str) -> list[tuple[str, float]]:
    """Return concise local search variants for recurring student-policy paraphrases."""
    terms = set(tokenize(query))
    if terms & {"fight", "assault", "violence", "violent", "hit", "punched"}:
        return [
            ("physical verbal infringement person student conduct offensive", 4.0),
            ("Student Affairs Committee investigation appropriate disciplinary action suspend pending", 3.0),
        ]
    if terms & {"smoke", "cigarette", "cigar", "vape", "hookah", "shisha", "tobacco"}:
        return [("smoking inside Academy buildings facilities cigarettes electronic vape hookah shisha", 4.0)]
    if terms & {"absence", "attendance", "absenteeism", "miss", "missed"}:
        return [("attendance absence absenteeism course hours 15% 20% without excuse acceptable excuse forced withdrawal", 4.5)]
    if "load" in terms and terms & {"gpa", "half", "light", "semester", "term", "survive", "remain", "stay", "probation", "warning"}:
        queries = [("GPA below 2.0 academic probation warning list maximum 12 credit hours light load", 4.5)]
        if terms & {"semester", "term", "survive", "remain", "stay"}:
            queries.append(("maximum limit for student warning listing 3 consecutive semesters", 6.0))
        return queries
    if terms & {"fail", "retake", "repeat"} or ("exam" in terms and "multiple" in terms):
        return [
            ("failed course F grade permanent report semester cumulative GPA repeat retake", 5.0),
            ("CAI grading system pass 50/100 total 12/40 final exam failed course repeat", 4.0),
            ("CAI GPA below 2.0 academic probation warning reduced academic load", 3.5),
        ]
    if terms & {"scholarship", "scholarships", "grant", "grants", "financial", "aid"}:
        return [("CAI El Alamein scholarship highest cumulative GPA 3.4 15 students major previous hours attendance summer", 5.0)]
    if terms & {"bus", "buses", "transport", "transportation", "route", "routes", "fare", "fares", "commute"}:
        return [("El Alamein student bus transportation routes Alexandria timetable stops fares Wi-Fi GPS additional fees", 5.0)]
    if terms & {"fee", "fees", "tuition", "cost", "costs", "payment", "invoice", "price", "prices"}:
        return [("2026 2027 tuition fees bulletin CAI Artificial Intelligence Alamein category A 68 B 63 C USD term", 5.0)]
    if terms & {"faculty", "doctor", "doctors", "professor", "professors", "lecturer", "lecturers", "instructor", "instructors", "dean", "staff", "teacher", "teachers"}:
        return [("CAI El Alamein faculty roster dean vice dean head department associate professor lecturers teaching assistants", 5.0)]
    if terms & {"course", "courses", "elective", "electives", "class", "classes", "credit", "credits"} and terms & {"outside", "external", "cross", "another", "other", "extra", "university", "college", "elsewhere"}:
        return [
            ("AASTMT Article 13 taking courses at other universities accredited college approval one semester equivalent maximum 50 percent", 5.0),
            ("CAI education transcript transferred course another college at Academy cross college registration approval", 4.0),
        ]
    if terms & {"appeal", "appeals", "review", "remark", "remarking", "regrade", "recheck", "complaint", "complaints", "rights"}:
        return [("AASTMT Education Regulations Article 22 student appeals academic rule special circumstances Academy President", 5.0)]
    if terms & {"contact", "contacts", "email", "phone", "telephone", "whatsapp"}:
        return [("CAI El Alamein contact email cai@aast.edu WhatsApp phone official", 5.0)]
    return []


@dataclass(frozen=True)
class Source:
    document_id: str
    title: str
    filename: str
    path: str
    source_url: str | None
    college_applicability: str
    campus_applicability: str
    publication_date: str | None
    effective_date: str | None
    authority_level: str
    source_type: str
    verification_status: str
    source_status: str
    content_sha256: str
    page_count: int | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int | None
    text: str
    source_url: str | None
    college_applicability: str
    campus_applicability: str
    publication_date: str | None
    effective_date: str | None
    authority_level: str
    source_type: str
    verification_status: str
    source_status: str
    actual_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SearchHit:
    chunk: Chunk
    score: float
    rank: int | None = None
    bm25_score: float | None = None
    dense_score: float | None = None


def _load_manifest(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Source manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest.get("documents"), list):
        raise ValueError("The source manifest must contain a documents list.")
    return manifest


def _resolve_source_path(raw_path: str, data_dir: Path) -> Path:
    supplied = Path(raw_path)
    candidates = [supplied] if supplied.is_absolute() else [PROJECT_ROOT / supplied, data_dir / supplied]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return candidates[0].resolve()


def _make_chunks(source: Source, page_texts: list[tuple[int | None, str]], chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[Chunk]:
    if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Chunk size must be positive and overlap must be smaller than chunk size.")
    result: list[Chunk] = []
    for page_number, raw_text in page_texts:
        text = preprocess_text(raw_text)
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            if end < len(text):
                boundary = max(
                    text.rfind(". ", start + chunk_size // 2, end),
                    text.rfind("\n", start + chunk_size // 2, end),
                )
                if boundary > start:
                    end = boundary + 1
            excerpt = text[start:end].strip()
            if excerpt:
                signature = f"{source.document_id}|{page_number}|{start}|{excerpt}".encode("utf-8")
                result.append(Chunk(
                    chunk_id=hashlib.sha1(signature).hexdigest()[:16],
                    document_id=source.document_id,
                    document_name=source.title,
                    page_number=page_number,
                    text=excerpt,
                    source_url=source.source_url,
                    college_applicability=source.college_applicability,
                    campus_applicability=source.campus_applicability,
                    publication_date=source.publication_date,
                    effective_date=source.effective_date,
                    authority_level=source.authority_level,
                    source_type=source.source_type,
                    verification_status=source.verification_status,
                    source_status=source.source_status,
                    actual_path=source.path,
                ))
            if end >= len(text):
                break
            start = max(start + 1, end - overlap)
    return result


def load_corpus(data_dir: str | Path = DEFAULT_DATA_DIR, manifest_path: str | Path | None = None) -> tuple[list[Chunk], list[dict[str, Any]], list[str], list[str], dict[str, Any]]:
    """Load manifest sources plus new local PDFs/text files, preserving pages and reporting issues."""
    data_path = Path(data_dir).resolve()
    manifest_file = Path(manifest_path).resolve() if manifest_path else data_path / "source_manifest.json"
    manifest = _load_manifest(manifest_file)
    chunks: list[Chunk] = []
    documents: list[dict[str, Any]] = []
    missing: list[str] = []
    errors: list[str] = []
    seen_hashes: dict[str, str] = {}

    entries = list(manifest["documents"])
    declared_paths = {
        _resolve_source_path(str(entry.get("file", "")), data_path)
        for entry in entries if entry.get("file")
    }
    # New files can be dropped into data/ and picked up on the next load. They are
    # deliberately marked unverified until their authority and scope are recorded.
    for path in sorted(data_path.rglob("*")):
        if not path.is_file() or path.suffix.casefold() not in {".pdf", ".txt"}:
            continue
        resolved = path.resolve()
        if resolved in declared_paths:
            continue
        relative = resolved.relative_to(PROJECT_ROOT).as_posix()
        slug = re.sub(r"[^a-z0-9]+", "_", path.stem.casefold()).strip("_") or "local_source"
        document_id = f"local_{slug}"
        if any(entry.get("document_id") == document_id for entry in entries):
            document_id = f"{document_id}_{hashlib.sha1(relative.encode('utf-8')).hexdigest()[:8]}"
        entries.append({
            "document_id": document_id, "title": path.stem.replace("_", " "), "file": relative,
            "college_applicability": "Not stated; CAI applicability is unverified",
            "campus_applicability": "Not stated", "publication_date": None, "effective_date": None,
            "authority_level": "C", "source_type": "local_unverified_document",
            "verification_status": "unverified local file",
            "source_status": "Auto-discovered in data; verify authority, dates, and CAI applicability",
        })
        declared_paths.add(resolved)
        errors.append(f"Auto-discovered {relative} as an unverified local source; add its metadata to source_manifest.json to mark official scope.")

    for entry in entries:
        if not entry.get("ingest", True):
            continue
        relative_file = str(entry.get("file", ""))
        path = _resolve_source_path(relative_file, data_path)
        if not path.is_file():
            missing.append(relative_file)
            continue
        try:
            content = path.read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            if digest in seen_hashes:
                documents.append({
                    "document_id": entry.get("document_id"), "name": entry.get("title"),
                    "file": relative_file, "duplicate_of": seen_hashes[digest], "pages": 0, "chunks": 0,
                })
                continue
            document_id = str(entry["document_id"])
            seen_hashes[digest] = document_id
            if path.suffix.casefold() == ".pdf":
                with fitz.open(path) as pdf:
                    page_texts = [(number + 1, page.get_text("text")) for number, page in enumerate(pdf)]
                    page_count: int | None = len(pdf)
            else:
                page_texts = [(None, content.decode("utf-8", errors="replace"))]
                page_count = None
            source = Source(
                document_id=document_id, title=str(entry.get("title", path.stem)), filename=path.name,
                path=str(path), source_url=entry.get("source_url"),
                college_applicability=str(entry.get("college_applicability", "Not stated")),
                campus_applicability=str(entry.get("campus_applicability", "Not stated")),
                publication_date=entry.get("publication_date"), effective_date=entry.get("effective_date"),
                authority_level=str(entry.get("authority_level", "C")),
                source_type=str(entry.get("source_type", "unknown")),
                verification_status=str(entry.get("verification_status", "unknown")),
                source_status=str(entry.get("source_status", "Requires confirmation")),
                content_sha256=digest, page_count=page_count,
            )
            local_chunks = _make_chunks(source, page_texts)
            empty_pages = [page for page, text in page_texts if len(preprocess_text(text)) < 20]
            if empty_pages:
                errors.append(f"{source.title}: pages with little/no extractable text: {empty_pages}")
            if not local_chunks:
                errors.append(f"{source.title}: no text chunks extracted")
            chunks.extend(local_chunks)
            documents.append({**source.to_dict(), "file": relative_file,
                              "pages": page_count if page_count is not None else 1,
                              "chunks": len(local_chunks), "empty_pages": empty_pages})
        except Exception as exc:
            errors.append(f"{entry.get('title', relative_file)}: {type(exc).__name__}: {exc}")
    return chunks, documents, missing, errors, manifest


class BM25Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = list(chunks)
        self.tokens = [tokenize(chunk.text) for chunk in chunks]
        self.index = BM25Okapi(self.tokens) if chunks else None

    def search(self, query: str, top_k: int = 6) -> list[SearchHit]:
        if top_k <= 0:
            return []
        terms = tokenize(query)
        if not terms or self.index is None:
            return []
        scores = self.index.get_scores(terms)
        ranked = sorted(range(len(scores)), key=lambda item: float(scores[item]), reverse=True)
        hits: list[SearchHit] = []
        documents_seen: dict[str, int] = {}
        for idx in ranked:
            if scores[idx] <= 0:
                continue
            chunk = self.chunks[idx]
            if documents_seen.get(chunk.document_id, 0) >= 2:
                continue
            documents_seen[chunk.document_id] = documents_seen.get(chunk.document_id, 0) + 1
            hits.append(SearchHit(chunk, float(scores[idx]), len(hits) + 1, bm25_score=float(scores[idx])))
            if len(hits) >= top_k:
                break
        return hits


def _corpus_fingerprint(chunks: list[Chunk]) -> str:
    # Include source scope and authority metadata so a policy-scope update also
    # invalidates answer memory and rebuilds the cached source index.
    payload = "\n".join(json.dumps(asdict(chunk), sort_keys=True, ensure_ascii=False) for chunk in chunks)
    return hashlib.sha256((EMBEDDING_MODEL_NAME + payload).encode("utf-8")).hexdigest()


class KnowledgeBase:
    """Shared source collection; dense indexing builds automatically when enabled."""
    def __init__(self, data_dir: str | Path = DEFAULT_DATA_DIR, storage_dir: str | Path = DEFAULT_STORAGE_DIR, build_dense: bool = True):
        self.data_dir = Path(data_dir).resolve()
        self.storage_dir = Path(storage_dir).resolve()
        self.chunks, self.documents, self.missing_sources, self.load_errors, self.manifest = load_corpus(self.data_dir)
        if not self.chunks:
            details = "; ".join(self.missing_sources + self.load_errors) or "no readable source text"
            raise RuntimeError(f"The local knowledge base is empty: {details}")
        self.corpus_fingerprint = _corpus_fingerprint(self.chunks)
        self.vocabulary = {term for chunk in self.chunks for term in tokenize(chunk.text)}
        self.bm25 = BM25Retriever(self.chunks)
        self.faiss = None
        self.index = None
        self.embedding_model = None
        self.embedding_dimension = None
        self.embedding_error = None
        self.mode = "BM25 retrieval-only"
        if build_dense:
            try:
                self._load_or_build_index()
                self.mode = "BM25 + FAISS hybrid retrieval"
            except Exception as exc:
                self.embedding_error = f"{type(exc).__name__}: {exc}"
                self.load_errors.append(f"Dense retrieval unavailable; using BM25: {self.embedding_error}")

    def _model(self):
        if self.embedding_model is None:
            from sentence_transformers import SentenceTransformer
            # Dense search is strictly local at runtime. If the model is not cached,
            # KnowledgeBase records the issue and continues with BM25 retrieval.
            self.embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME, local_files_only=True)
        return self.embedding_model

    def _embed(self, texts: list[str]) -> np.ndarray:
        vectors = self._model().encode(texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or not np.isfinite(vectors).all():
            raise ValueError("Embedding model returned invalid vectors.")
        return vectors

    def _load_or_build_index(self) -> None:
        import faiss
        self.faiss = faiss
        index_path = self.storage_dir / "faiss.index"
        metadata_path = self.storage_dir / "faiss_metadata.json"
        fingerprint = self.corpus_fingerprint
        if index_path.is_file() and metadata_path.is_file():
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                index = faiss.read_index(str(index_path))
                if (metadata.get("fingerprint") == fingerprint
                        and metadata.get("embedding_model") == EMBEDDING_MODEL_NAME
                        and index.ntotal == len(self.chunks)):
                    self.index = index
                    self.embedding_dimension = int(index.d)
                    return
            except Exception:
                pass
        vectors = self._embed([chunk.text for chunk in self.chunks])
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        tmp_index = index_path.with_suffix(".tmp")
        tmp_meta = metadata_path.with_suffix(".tmp")
        faiss.write_index(index, str(tmp_index))
        tmp_meta.write_text(json.dumps({
            "fingerprint": fingerprint, "embedding_model": EMBEDDING_MODEL_NAME,
            "dimensions": int(vectors.shape[1]), "chunks": len(self.chunks),
        }, indent=2), encoding="utf-8")
        tmp_index.replace(index_path)
        tmp_meta.replace(metadata_path)
        self.index = index
        self.embedding_dimension = int(index.d)

    def bm25_search(self, query: str, top_k: int = 6) -> list[SearchHit]:
        return self.bm25.search(query, top_k)

    def dense_search(self, query: str, top_k: int = 6) -> list[SearchHit]:
        if self.faiss is None or self.index is None or not query.strip() or top_k <= 0:
            return []
        vector = self._embed([query])
        scores, ids = self.index.search(vector, min(top_k * 3, len(self.chunks)))
        hits: list[SearchHit] = []
        documents_seen: dict[str, int] = {}
        for score, idx in zip(scores[0].tolist(), ids[0].tolist()):
            if idx < 0:
                continue
            chunk = self.chunks[idx]
            if documents_seen.get(chunk.document_id, 0) >= 2:
                continue
            documents_seen[chunk.document_id] = documents_seen.get(chunk.document_id, 0) + 1
            hits.append(SearchHit(chunk, float(score), len(hits) + 1, dense_score=float(score)))
            if len(hits) >= top_k:
                break
        return hits

    def hybrid_search(self, query: str, top_k: int = 6, rrf_k: int = 60) -> list[SearchHit]:
        if self.faiss is None or self.index is None:
            return self.bm25_search(query, top_k)
        if top_k <= 0:
            return []
        sparse = self.bm25_search(query, max(top_k * 3, top_k))
        dense = self.dense_search(query, max(top_k * 3, top_k))
        combined: dict[str, dict[str, Any]] = {}
        for method, results in (("bm25", sparse), ("dense", dense)):
            for rank, hit in enumerate(results, 1):
                row = combined.setdefault(hit.chunk.chunk_id, {"chunk": hit.chunk, "score": 0.0})
                row["score"] += 1.0 / (rrf_k + rank)
                row[method] = hit.score
        ranked = sorted(combined.values(), key=lambda row: row["score"], reverse=True)
        result: list[SearchHit] = []
        documents_seen: dict[str, int] = {}
        for row in ranked:
            document_id = row["chunk"].document_id
            if documents_seen.get(document_id, 0) >= 2:
                continue
            documents_seen[document_id] = documents_seen.get(document_id, 0) + 1
            result.append(SearchHit(row["chunk"], row["score"], len(result) + 1, row.get("bm25"), row.get("dense")))
            if len(result) >= top_k:
                break
        return result

    def search(self, query: str, tool: str = "hybrid", top_k: int = 6) -> list[SearchHit]:
        if tool == "bm25":
            return self.bm25_search(query, top_k)
        if tool == "dense":
            return self.dense_search(query, top_k)
        if tool == "hybrid":
            return self.hybrid_search(query, top_k)
        raise ValueError(f"Unknown retrieval tool: {tool}")

    def status(self) -> dict[str, Any]:
        unique_docs = {doc.get("document_id") for doc in self.documents if not doc.get("duplicate_of")}
        return {"mode": self.mode, "documents": len(unique_docs), "chunks": len(self.chunks),
                "vectors": int(self.index.ntotal) if self.index is not None else 0,
                "dimensions": self.embedding_dimension, "missing_sources": list(self.missing_sources),
                "load_errors": list(self.load_errors), "embedding_model": EMBEDDING_MODEL_NAME}

    def inspect_source_metadata(self, document_id: str) -> dict[str, Any] | None:
        return next((dict(doc) for doc in self.documents if doc.get("document_id") == document_id), None)

    def citation_for(self, chunk: Chunk) -> dict[str, Any]:
        return {"chunk_id": chunk.chunk_id, "document_id": chunk.document_id,
                "document_name": chunk.document_name, "page_number": chunk.page_number,
                "excerpt": chunk.text, "source_url": chunk.source_url,
                "publication_date": chunk.publication_date, "effective_date": chunk.effective_date,
                "authority_level": chunk.authority_level, "source_type": chunk.source_type,
                "verification_status": chunk.verification_status, "source_status": chunk.source_status,
                "college_applicability": chunk.college_applicability,
                "campus_applicability": chunk.campus_applicability}

    def validate_citation(self, citation: dict[str, Any]) -> bool:
        chunk = next((item for item in self.chunks if item.chunk_id == citation.get("chunk_id")), None)
        if not chunk or citation.get("document_id") != chunk.document_id or citation.get("excerpt") != chunk.text:
            return False
        if citation.get("page_number") != chunk.page_number or citation.get("document_name") != chunk.document_name:
            return False
        if chunk.page_number is not None:
            try:
                with fitz.open(chunk.actual_path) as pdf:
                    if chunk.page_number < 1 or chunk.page_number > len(pdf):
                        return False
                    page_text = preprocess_text(pdf[chunk.page_number - 1].get_text("text"))
                    return chunk.text in page_text
            except Exception:
                return False
        try:
            source_text = preprocess_text(Path(chunk.actual_path).read_text(encoding="utf-8"))
            return chunk.text in source_text
        except Exception:
            return False


def format_source_label(chunk: Chunk) -> str:
    page = f", PDF p. {chunk.page_number}" if chunk.page_number is not None else ""
    return f"{chunk.document_name}{page} [{chunk.document_id}]"
