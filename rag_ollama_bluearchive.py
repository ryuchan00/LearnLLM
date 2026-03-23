#!/usr/bin/env python3
"""Build and query a local RAG index for https://bluearchive.wikiru.jp/ using Ollama + ChromaDB."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import deque
from dataclasses import dataclass
from typing import Iterable, Sequence
from urllib.parse import parse_qsl, quote, unquote, urldefrag, urlencode, urljoin, urlparse

import chromadb
import requests
from bs4 import BeautifulSoup


DISALLOWED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".webp",
    ".svg",
    ".pdf",
    ".zip",
    ".rar",
    ".7z",
    ".mp4",
    ".mp3",
    ".css",
    ".js",
    ".php",
}
DISALLOWED_CMD_VALUES = {
    "edit",
    "diff",
    "backup",
    "rename",
    "freeze",
    "unfreeze",
    "copy",
    "new",
    "list",
    "rss",
    "filelist",
    "upload",
    "login",
    "logout",
    "search",
}
ALLOWED_QUERY_KEYS = {"page", "cmd"}
DISALLOWED_BARE_QUERIES = {
    "RecentChanges",
    "Help",
    "MenuBar",
    "InterWikiName",
    "FormattingRules",
    "PukiWiki",
    "SandBox",
}
DISALLOWED_PAGE_PREFIXES = (
    "コメント/",
    "添付/",
)
DISALLOWED_PAGE_KEYWORDS = (
    "掲示板",
    "コメント欄",
)
DEFAULT_SEED_PAGE_NAMES = [
    "キャラクター一覧",
    "学校別",
    "プロフィール一覧",
    "メインストーリー",
    "用語集",
    "リオ",
    "トキ",
    "★3",
    "★2",
    "★1",
]
NOISE_LINE_PATTERNS = [
    "当サイトは年齢制限なし",
    "過激なアダルトワード",
    "ルールの抜け穴",
    "閲覧者が快適に利用",
    "行為は違反に当たります",
    "言葉遣いには注意して発言しましょう",
    "喧嘩腰な書き込み",
    "乱暴な呼び方で威圧",
]
QUERY_STOP_PHRASES = [
    "について教えて",
    "を教えて",
    "について",
    "とは",
    "って何",
    "教えて",
    "知りたい",
    "概要",
    "まとめ",
]
TRAILING_PARTICLES = ("について", "とは", "の", "を", "は", "が", "に", "で", "と", "へ", "も")
LOW_PRIORITY_PAGE_KEYWORDS = (
    "一覧",
    "イベント",
    "ストーリー",
    "任務",
    "募集",
    "総力戦",
    "戦術",
    "対抗戦",
    "合同",
    "ステータス",
    "よくある質問",
    "FAQ",
    "用語集",
    "キャラ呼称",
)
MOJIBAKE_MARKERS = ("繝", "縺", "荳", "螟", "譛")


@dataclass
class PageDocument:
    url: str
    title: str
    text: str


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, base_url: str, timeout: int = 120) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def _post(self, path: str, payload: dict) -> dict:
        url = f"{self.base_url}{path}"
        try:
            response = self.session.post(url, json=payload, timeout=self.timeout)
        except requests.RequestException as exc:
            raise OllamaError(f"Failed request to {url}: {exc}") from exc

        if response.status_code >= 400:
            snippet = response.text.strip().replace("\n", " ")[:220]
            raise OllamaError(f"Ollama API error ({response.status_code}) at {url}: {snippet}")

        try:
            return response.json()
        except json.JSONDecodeError as exc:
            raise OllamaError(f"Invalid JSON from {url}: {response.text[:180]}") from exc

    def embed(self, model: str, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []

        payload = {"model": model, "input": list(texts)}
        try:
            data = self._post("/api/embed", payload)
            if "embeddings" in data:
                return data["embeddings"]
            if "embedding" in data:
                return [data["embedding"]]
        except OllamaError:
            # Fallback for older Ollama versions.
            pass

        embeddings: list[list[float]] = []
        for text in texts:
            data = self._post("/api/embeddings", {"model": model, "prompt": text})
            embedding = data.get("embedding")
            if not embedding:
                raise OllamaError("/api/embeddings returned no 'embedding' field")
            embeddings.append(embedding)
        return embeddings

    def generate(self, model: str, prompt: str, temperature: float = 0.2) -> str:
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
        }
        data = self._post("/api/generate", payload)
        response = data.get("response", "")
        if not response:
            raise OllamaError("/api/generate returned empty 'response' field")
        return response.strip()


def normalize_query_value(value: str) -> str:
    normalized = value
    for _ in range(3):
        decoded = unquote(normalized)
        if decoded == normalized:
            break
        normalized = decoded
    return normalized


def extract_page_name_from_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.query and "=" not in parsed.query and "&" not in parsed.query:
        return unquote(parsed.query)
    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    return query.get("page", "")


def normalize_url(url: str) -> str:
    clean_url, _ = urldefrag(url)
    parsed = urlparse(clean_url)

    if parsed.scheme not in {"http", "https"}:
        return ""

    path = parsed.path or "/"
    path = re.sub(r"/+", "/", path)
    if path != "/" and path.endswith("/"):
        path = path[:-1]

    if parsed.query and "=" not in parsed.query and "&" not in parsed.query:
        # PukiWiki links are often in bare-query form: "?<page_name>".
        # Keep that format and normalize percent-encoding to a single level.
        raw_query = normalize_query_value(parsed.query)
        query = quote(raw_query, safe="/:+-_.~()")
    else:
        query_items = []
        for k, v in parse_qsl(parsed.query, keep_blank_values=True):
            normalized_v = normalize_query_value(v)
            query_items.append((k, normalized_v))

        # Some wiki links arrive as ?page=<name>. Canonicalize to bare-query form
        # to avoid top-page fallbacks and keep URL keys stable.
        page_value = ""
        cmd_value = ""
        for k, v in query_items:
            if k == "page" and v and not page_value:
                page_value = v
            if k == "cmd":
                cmd_value = v.lower()
        if page_value and cmd_value in {"", "read"}:
            query = quote(page_value, safe="/:+-_.~()")
            return parsed._replace(path=path, query=query, fragment="").geturl()

        query = urlencode(sorted(query_items)) if query_items else ""
    return parsed._replace(path=path, query=query, fragment="").geturl()


def is_content_url(url: str, allowed_host: str) -> bool:
    parsed = urlparse(url)
    if parsed.netloc != allowed_host:
        return False

    lowered_path = parsed.path.lower()
    for ext in DISALLOWED_EXTENSIONS:
        if lowered_path.endswith(ext):
            return False

    if parsed.query and "=" not in parsed.query and "&" not in parsed.query:
        bare_query = unquote(parsed.query)
        if bare_query in DISALLOWED_BARE_QUERIES:
            return False
        if any(bare_query.startswith(prefix) for prefix in DISALLOWED_PAGE_PREFIXES):
            return False
        if any(keyword in bare_query for keyword in DISALLOWED_PAGE_KEYWORDS):
            return False
        return True

    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    if any(key not in ALLOWED_QUERY_KEYS for key in query):
        return False

    page_value = query.get("page")
    if page_value in DISALLOWED_BARE_QUERIES:
        return False
    if page_value and any(page_value.startswith(prefix) for prefix in DISALLOWED_PAGE_PREFIXES):
        return False
    if page_value and any(keyword in page_value for keyword in DISALLOWED_PAGE_KEYWORDS):
        return False

    cmd_value = query.get("cmd", "").lower()
    if cmd_value and cmd_value != "read":
        return False
    if cmd_value in DISALLOWED_CMD_VALUES:
        return False
    if "plugin" in query:
        return False

    return True


def score_link_priority(url: str) -> int:
    page_name = extract_page_name_from_url(url)
    if not page_name:
        return 0

    score = 0
    if "/" in page_name:
        score -= 2
    if any(keyword in page_name for keyword in LOW_PRIORITY_PAGE_KEYWORDS):
        score -= 2
    if page_name.startswith("★"):
        score += 1
    if re.search(r"[（(].+[)）]", page_name):
        score += 1
    if 2 <= len(page_name) <= 12 and score >= 0:
        score += 2
    return score


def build_seed_urls(start_url: str, extra_seed_urls: Sequence[str]) -> list[str]:
    normalized_start = normalize_url(start_url)
    if not normalized_start:
        raise ValueError(f"Invalid start URL: {start_url}")

    parsed = urlparse(normalized_start)
    root_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path or '/'}"

    candidates = [normalized_start]
    for name in DEFAULT_SEED_PAGE_NAMES:
        candidate = normalize_url(f"{root_url}?{quote(name, safe='/:+-_.~()')}")
        if candidate:
            candidates.append(candidate)

    for raw in extra_seed_urls:
        candidate = normalize_url(raw)
        if candidate:
            candidates.append(candidate)

    deduped: list[str] = []
    seen: set[str] = set()
    for url in candidates:
        if url not in seen:
            seen.add(url)
            deduped.append(url)
    return deduped


def parse_html(html: str) -> BeautifulSoup:
    try:
        return BeautifulSoup(html, "lxml")
    except Exception:
        return BeautifulSoup(html, "html.parser")


def find_content_node(soup: BeautifulSoup):
    selectors = [
        "div#body",
        "div#main",
        "div#content",
        "div#contents",
        "article",
        "main",
    ]

    for selector in selectors:
        candidate = soup.select_one(selector)
        if candidate and len(candidate.get_text(" ", strip=True)) > 100:
            return candidate

    return soup.body if soup.body else soup


def extract_links(soup: BeautifulSoup, base_url: str) -> Iterable[str]:
    link_scope = find_content_node(soup)
    for anchor in link_scope.select("a[href]"):
        href = anchor.get("href", "").strip()
        if not href:
            continue
        absolute = normalize_url(urljoin(base_url, href))
        if absolute:
            yield absolute


def extract_main_text(soup: BeautifulSoup) -> str:
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside"]):
        tag.decompose()
    for tag in soup.select("div.pcomment, div#comment, div#comments, section#comment"):
        tag.decompose()

    node = find_content_node(soup)

    raw = node.get_text("\n", strip=True)
    lines = [re.sub(r"\s+", " ", line).strip() for line in raw.splitlines()]
    lines = [line for line in lines if len(line) > 1]

    cleaned: list[str] = []
    marker_seen = 0
    collected_chars = 0
    for line in lines:
        if "コメントフォーム" in line or "コメント欄" in line:
            marker_seen += 1
            if marker_seen >= 2 or collected_chars >= 3000:
                break
            continue
        if any(pattern in line for pattern in NOISE_LINE_PATTERNS):
            continue
        if cleaned and cleaned[-1] == line:
            continue
        cleaned.append(line)
        collected_chars += len(line)

    return "\n".join(cleaned)


def is_low_signal_document(text: str) -> bool:
    # Guardrail for fallback/top pages accidentally crawled as content.
    if "当サイトはYostarの" in text and "本日の人気ページ30件" in text and "最終更新日時" not in text:
        return True
    return False


def truncate_text_for_index(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    cut = text.rfind("\n", 0, max_chars)
    if cut < max_chars // 2:
        cut = max_chars
    return text[:cut].strip()


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    text = text.strip()
    if not text:
        return []

    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        cut = end

        if end < text_length:
            for sep in ("\n\n", "\n", "。", " "):
                pos = text.rfind(sep, start, end)
                if pos > start + chunk_size // 2:
                    cut = pos + len(sep)
                    break

        chunk = text[start:cut].strip()
        if chunk:
            chunks.append(chunk)

        if cut >= text_length:
            break
        start = max(0, cut - overlap)

    return chunks


def is_possible_mojibake(text: str) -> bool:
    marker_hits = sum(text.count(marker) for marker in MOJIBAKE_MARKERS)
    return marker_hits >= 2


def crawl_site(
    start_url: str,
    seed_urls: Sequence[str],
    max_pages: int,
    max_doc_chars: int,
    request_timeout: int,
    crawl_delay: float,
    user_agent: str,
) -> list[PageDocument]:
    normalized_seeds = build_seed_urls(start_url, seed_urls)
    allowed_host = urlparse(normalized_seeds[0]).netloc

    filtered_seeds = [url for url in normalized_seeds if is_content_url(url, allowed_host)]
    if not filtered_seeds:
        raise ValueError(f"No crawlable seed URL found from start_url={start_url}")

    queue: deque[str] = deque(filtered_seeds)
    visited: set[str] = set()
    queued: set[str] = set(filtered_seeds)
    documents: list[PageDocument] = []

    session = requests.Session()
    session.headers.update({"User-Agent": user_agent})

    while queue and len(visited) < max_pages:
        current = queue.popleft()
        if current in visited:
            continue

        visited.add(current)

        try:
            response = session.get(current, timeout=request_timeout)
        except requests.RequestException as exc:
            print(f"[warn] request failed: {current} ({exc})", file=sys.stderr)
            continue

        if response.status_code >= 400:
            print(f"[warn] http {response.status_code}: {current}", file=sys.stderr)
            continue

        content_type = response.headers.get("Content-Type", "").lower()
        if "text/html" not in content_type:
            continue

        soup = parse_html(response.text)
        title = soup.title.get_text(" ", strip=True) if soup.title else current
        text = extract_main_text(soup)
        text = truncate_text_for_index(text, max_chars=max_doc_chars)
        if len(text) >= 120 and not is_low_signal_document(text):
            documents.append(PageDocument(url=current, title=title, text=text))

        for link in extract_links(soup, current):
            if link in visited or link in queued:
                continue
            if is_content_url(link, allowed_host):
                if score_link_priority(link) >= 2:
                    queue.appendleft(link)
                else:
                    queue.append(link)
                queued.add(link)

        if crawl_delay > 0:
            time.sleep(crawl_delay)

        if len(visited) % 25 == 0:
            print(f"[crawl] visited={len(visited)} docs={len(documents)} queue={len(queue)}", flush=True)

    return documents


def build_chunks(
    documents: Sequence[PageDocument],
    chunk_size: int,
    overlap: int,
    max_embed_chars: int,
) -> list[dict]:
    if max_embed_chars < 80:
        raise ValueError("max_embed_chars must be >= 80")

    chunks: list[dict] = []
    for doc in documents:
        pieces = split_text(doc.text, chunk_size=chunk_size, overlap=overlap)
        for idx, piece in enumerate(pieces):
            if len(piece) <= max_embed_chars:
                sub_pieces = [piece]
            else:
                embed_overlap = min(max(20, max_embed_chars // 6), max_embed_chars - 1)
                sub_pieces = split_text(piece, chunk_size=max_embed_chars, overlap=embed_overlap)

            for sub_idx, sub_piece in enumerate(sub_pieces):
                stable_key = f"{doc.url}#{idx}.{sub_idx}"
                chunk_id = hashlib.sha1(stable_key.encode("utf-8")).hexdigest()
                chunks.append(
                    {
                        "id": chunk_id,
                        "document": sub_piece,
                        "metadata": {
                            "url": doc.url,
                            "title": doc.title,
                            "chunk_index": idx,
                            "sub_chunk_index": sub_idx,
                        },
                    }
                )
    return chunks


def is_context_length_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return "context length" in message and "exceed" in message


def ingest(args: argparse.Namespace) -> None:
    print("[step] crawling website...", flush=True)
    documents = crawl_site(
        start_url=args.start_url,
        seed_urls=args.seed_url or [],
        max_pages=args.max_pages,
        max_doc_chars=args.max_doc_chars,
        request_timeout=args.request_timeout,
        crawl_delay=args.crawl_delay,
        user_agent=args.user_agent,
    )
    if not documents:
        raise RuntimeError("No crawlable HTML documents found. Check URL or filters.")

    print(f"[step] crawled documents: {len(documents)}", flush=True)
    print("[step] splitting into chunks...", flush=True)
    chunks = build_chunks(
        documents,
        chunk_size=args.chunk_size,
        overlap=args.chunk_overlap,
        max_embed_chars=args.max_embed_chars,
    )
    if not chunks:
        raise RuntimeError("No text chunks generated.")
    print(f"[step] total chunks: {len(chunks)}", flush=True)

    print(f"[step] creating embeddings with model '{args.embedding_model}'...", flush=True)
    ollama = OllamaClient(base_url=args.ollama_base_url, timeout=args.ollama_timeout)

    db = chromadb.PersistentClient(path=args.db_path)
    if args.reset:
        try:
            db.delete_collection(args.collection)
            print(f"[info] deleted existing collection: {args.collection}", flush=True)
        except Exception:
            pass

    collection = db.get_or_create_collection(name=args.collection, metadata={"hnsw:space": "cosine"})

    for start in range(0, len(chunks), args.embed_batch_size):
        batch = chunks[start : start + args.embed_batch_size]
        texts = [c["document"] for c in batch]
        try:
            embeddings = ollama.embed(args.embedding_model, texts)
        except OllamaError as exc:
            if not is_context_length_error(exc):
                raise
            # Fallback: retry one-by-one and truncate if a single chunk still exceeds context.
            print("[warn] embedding batch exceeded context length; retrying safely", flush=True)
            embeddings = []
            for chunk in batch:
                text = chunk["document"]
                try:
                    embedding = ollama.embed(args.embedding_model, [text])[0]
                except OllamaError as single_exc:
                    if not is_context_length_error(single_exc):
                        raise
                    safe_text = text[: max(args.max_embed_chars // 2, 120)]
                    chunk["document"] = safe_text
                    chunk["metadata"]["truncated_for_embedding"] = True
                    embedding = ollama.embed(args.embedding_model, [safe_text])[0]
                embeddings.append(embedding)

        if len(embeddings) != len(batch):
            raise RuntimeError("Embedding result size does not match input chunk size")

        collection.upsert(
            ids=[c["id"] for c in batch],
            documents=[c["document"] for c in batch],
            metadatas=[c["metadata"] for c in batch],
            embeddings=embeddings,
        )
        print(f"[embed] indexed {min(start + len(batch), len(chunks))}/{len(chunks)}", flush=True)

    print(f"[done] collection='{args.collection}' count={collection.count()} db_path='{args.db_path}'", flush=True)


def format_context(query_result: dict) -> tuple[str, list[dict]]:
    ids_list = query_result.get("ids", [[]])[0]
    docs = query_result.get("documents", [[]])[0]
    metas = query_result.get("metadatas", [[]])[0]
    dists = query_result.get("distances", [[]])[0]

    hits: list[dict] = []
    for i, doc in enumerate(docs):
        hit_id = ids_list[i] if i < len(ids_list) else ""
        metadata = metas[i] if i < len(metas) else {}
        distance = dists[i] if i < len(dists) else None
        hits.append({"id": hit_id, "document": doc, "metadata": metadata, "distance": distance})

    blocks: list[str] = []
    for idx, hit in enumerate(hits, start=1):
        md = hit["metadata"] or {}
        blocks.append(
            "\n".join(
                [
                    f"[{idx}]",
                    f"Title: {md.get('title', 'N/A')}",
                    f"URL: {md.get('url', 'N/A')}",
                    f"Distance: {hit['distance']}",
                    "Content:",
                    hit["document"],
                ]
            )
        )
    return "\n\n".join(blocks), hits


def format_hits_context(hits: Sequence[dict]) -> str:
    blocks: list[str] = []
    for idx, hit in enumerate(hits, start=1):
        md = hit.get("metadata") or {}
        blocks.append(
            "\n".join(
                [
                    f"[{idx}]",
                    f"Title: {md.get('title', 'N/A')}",
                    f"URL: {md.get('url', 'N/A')}",
                    f"Distance: {hit.get('distance')}",
                    "Content:",
                    hit.get("document", ""),
                ]
            )
        )
    return "\n\n".join(blocks)


def extract_query_terms(question: str) -> list[str]:
    cleaned = question
    for phrase in QUERY_STOP_PHRASES:
        cleaned = cleaned.replace(phrase, " ")

    raw_terms = re.findall(r"[0-9A-Za-z一-龯ぁ-んァ-ヴー]{2,}", cleaned)
    terms: list[str] = []
    for term in raw_terms:
        normalized = term
        for particle in TRAILING_PARTICLES:
            if normalized.endswith(particle) and len(normalized) - len(particle) >= 2:
                normalized = normalized[: -len(particle)]
                break
        if len(normalized) >= 2:
            terms.append(normalized)
    # Keep order while removing duplicates.
    deduped: list[str] = []
    seen = set()
    for term in terms:
        if term not in seen:
            seen.add(term)
            deduped.append(term)
    return deduped


def rerank_hits(hits: Sequence[dict], terms: Sequence[str], top_k: int) -> list[dict]:
    if not terms:
        return list(hits)[:top_k]

    def score(hit: dict) -> tuple[float, float]:
        md = hit.get("metadata") or {}
        title = md.get("title", "")
        body = hit.get("document", "")
        url = unquote(md.get("url", ""))
        page_name = extract_page_name_from_url(url)
        title_hits = sum(1 for term in terms if term in title)
        body_hits = sum(1 for term in terms if term in body)
        url_hits = sum(1 for term in terms if term in url)
        page_exact_hits = sum(1 for term in terms if term == page_name)
        title_exact_hits = sum(1 for term in terms if term == title or f"/{term}" in title)
        lexical_score = page_exact_hits * 12 + title_exact_hits * 8 + title_hits * 5 + url_hits * 4 + body_hits
        distance = hit.get("distance")
        distance_value = float(distance) if distance is not None else 1.0
        # Higher lexical score first, then smaller vector distance.
        return (lexical_score, -distance_value)

    ranked = sorted(hits, key=score, reverse=True)
    selected: list[dict] = []
    per_url_count: dict[str, int] = {}
    for hit in ranked:
        md = hit.get("metadata") or {}
        url = md.get("url", "")
        current = per_url_count.get(url, 0)
        if current >= 2:
            continue
        per_url_count[url] = current + 1
        selected.append(hit)
        if len(selected) >= top_k:
            break
    return selected


def lexical_search_hits(collection, terms: Sequence[str], limit: int) -> list[dict]:
    if not terms:
        return []

    all_rows = collection.get(include=["documents", "metadatas"], limit=collection.count())
    ids = all_rows.get("ids", [])
    docs = all_rows.get("documents", [])
    metas = all_rows.get("metadatas", [])

    scored: list[tuple[int, dict]] = []
    for idx, doc in enumerate(docs):
        metadata = metas[idx] if idx < len(metas) else {}
        title = (metadata or {}).get("title", "")
        url = unquote((metadata or {}).get("url", ""))
        page_name = extract_page_name_from_url(url)

        title_hits = sum(1 for term in terms if term in title)
        body_hits = sum(1 for term in terms if term in doc)
        url_hits = sum(1 for term in terms if term in url)
        page_exact_hits = sum(1 for term in terms if term == page_name)
        score = page_exact_hits * 12 + title_hits * 5 + url_hits * 4 + body_hits
        if score <= 0:
            continue

        scored.append(
            (
                score,
                {
                    "id": ids[idx] if idx < len(ids) else "",
                    "document": doc,
                    "metadata": metadata,
                    "distance": None,
                },
            )
        )

    scored.sort(key=lambda x: x[0], reverse=True)
    return [hit for _, hit in scored[:limit]]


def merge_hits(primary: Sequence[dict], secondary: Sequence[dict]) -> list[dict]:
    merged: list[dict] = []
    seen: set[str] = set()

    for hit in list(primary) + list(secondary):
        hit_id = hit.get("id")
        if hit_id:
            key = f"id:{hit_id}"
        else:
            md = hit.get("metadata") or {}
            key = f"url:{md.get('url', '')}|doc:{hash(hit.get('document', ''))}"
        if key in seen:
            continue
        seen.add(key)
        merged.append(hit)
    return merged


def retrieve_hits(
    collection,
    query_embedding: list[float],
    question: str,
    top_k: int,
) -> tuple[list[dict], str]:
    n_results = min(max(top_k * 12, top_k), max(collection.count(), 1))
    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )
    _context, vector_hits = format_context(result)
    if not vector_hits:
        return [], ""

    terms = extract_query_terms(question)
    lexical_hits = lexical_search_hits(collection, terms=terms, limit=max(top_k * 8, top_k))
    merged_hits = merge_hits(vector_hits, lexical_hits)
    selected = rerank_hits(merged_hits, terms=terms, top_k=top_k)
    context = format_hits_context(selected)
    return selected, context


def build_prompt(question: str, context: str) -> str:
    return f"""You are a retrieval-augmented assistant.
Answer in Japanese.
Use only facts from the context below.
If information is missing, say what is missing instead of guessing.
When using a source, include citation numbers like [1], [2].

Context:
{context}

Question:
{question}

Answer:
"""


def ask(args: argparse.Namespace) -> None:
    if is_possible_mojibake(args.question):
        print(
            "[warn] Question text may be mojibake. If possible, run with UTF-8 locale "
            "(e.g. LANG=ja_JP.UTF-8).",
            file=sys.stderr,
        )

    db = chromadb.PersistentClient(path=args.db_path)
    collection = db.get_or_create_collection(name=args.collection, metadata={"hnsw:space": "cosine"})
    if collection.count() == 0:
        raise RuntimeError(f"Collection '{args.collection}' is empty. Run ingest first.")

    ollama = OllamaClient(base_url=args.ollama_base_url, timeout=args.ollama_timeout)
    query_embedding = ollama.embed(args.embedding_model, [args.question])[0]
    hits, context = retrieve_hits(collection, query_embedding, args.question, args.top_k)
    if not context:
        raise RuntimeError("No context retrieved from vector DB")

    prompt = build_prompt(args.question, context)
    answer = ollama.generate(model=args.llm_model, prompt=prompt, temperature=args.temperature)

    print("\n=== Answer ===")
    print(answer)
    print("\n=== Sources ===")

    seen_urls: set[str] = set()
    for idx, hit in enumerate(hits, start=1):
        md = hit["metadata"] or {}
        url = md.get("url", "N/A")
        title = md.get("title", "N/A")
        if url in seen_urls:
            continue
        seen_urls.add(url)
        print(f"[{idx}] {title} - {url}")


def retrieve(args: argparse.Namespace) -> None:
    if is_possible_mojibake(args.question):
        print(
            "[warn] Question text may be mojibake. If possible, run with UTF-8 locale "
            "(e.g. LANG=ja_JP.UTF-8).",
            file=sys.stderr,
        )

    db = chromadb.PersistentClient(path=args.db_path)
    collection = db.get_or_create_collection(name=args.collection, metadata={"hnsw:space": "cosine"})
    if collection.count() == 0:
        raise RuntimeError(f"Collection '{args.collection}' is empty. Run ingest first.")

    ollama = OllamaClient(base_url=args.ollama_base_url, timeout=args.ollama_timeout)
    query_embedding = ollama.embed(args.embedding_model, [args.question])[0]
    hits, context = retrieve_hits(collection, query_embedding, args.question, args.top_k)
    if not context:
        raise RuntimeError("No context retrieved from vector DB")

    if args.json_output:
        sources = []
        for hit in hits:
            metadata = hit.get("metadata") or {}
            sources.append(
                {
                    "title": metadata.get("title", "N/A"),
                    "url": metadata.get("url", "N/A"),
                    "distance": hit.get("distance"),
                }
            )
        print(json.dumps({"question": args.question, "context": context, "sources": sources}, ensure_ascii=False))
        return

    print("=== Context ===")
    print(context)
    print("\n=== Sources ===")
    seen_urls: set[str] = set()
    for idx, hit in enumerate(hits, start=1):
        md = hit["metadata"] or {}
        url = md.get("url", "N/A")
        title = md.get("title", "N/A")
        if url in seen_urls:
            continue
        seen_urls.add(url)
        print(f"[{idx}] {title} - {url}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build/query Blue Archive wiki RAG with Ollama + ChromaDB")

    parser.add_argument("--db-path", default="./vector_db", help="ChromaDB persistence directory")
    parser.add_argument("--collection", default="bluearchive_wikiru", help="Collection name")
    parser.add_argument("--ollama-base-url", default="http://127.0.0.1:11434", help="Ollama base URL")
    parser.add_argument("--ollama-timeout", type=int, default=120, help="Ollama HTTP timeout in seconds")
    parser.add_argument("--embedding-model", default="mxbai-embed-large", help="Ollama embedding model")

    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Crawl site and build vector DB")
    ingest_parser.add_argument("--start-url", default="https://bluearchive.wikiru.jp/", help="Crawler start URL")
    ingest_parser.add_argument("--max-pages", type=int, default=120, help="Maximum pages to crawl")
    ingest_parser.add_argument(
        "--max-doc-chars",
        type=int,
        default=12000,
        help="Maximum characters kept per crawled page (0 to disable)",
    )
    ingest_parser.add_argument("--request-timeout", type=int, default=12, help="HTTP timeout in seconds")
    ingest_parser.add_argument("--crawl-delay", type=float, default=0.1, help="Delay between crawl requests")
    ingest_parser.add_argument(
        "--user-agent",
        default="LearnLLM-RAG-StudyBot/1.0 (+local-study)",
        help="User-Agent for crawler",
    )
    ingest_parser.add_argument("--chunk-size", type=int, default=500, help="Chunk size (characters)")
    ingest_parser.add_argument("--chunk-overlap", type=int, default=80, help="Chunk overlap (characters)")
    ingest_parser.add_argument(
        "--max-embed-chars",
        type=int,
        default=320,
        help="Maximum characters per chunk before embedding safety split",
    )
    ingest_parser.add_argument("--embed-batch-size", type=int, default=32, help="Embedding batch size")
    ingest_parser.add_argument(
        "--seed-url",
        action="append",
        default=[],
        help="Additional seed URL(s) to prioritize crawl coverage",
    )
    ingest_parser.add_argument("--reset", action="store_true", help="Delete existing collection before ingest")
    ingest_parser.set_defaults(func=ingest)

    ask_parser = subparsers.add_parser("ask", help="Ask question against vector DB")
    ask_parser.add_argument("question", help="Question text")
    ask_parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")
    ask_parser.add_argument("--llm-model", default="qwen2.5:7b", help="Ollama text generation model")
    ask_parser.add_argument("--temperature", type=float, default=0.2, help="Generation temperature")
    ask_parser.set_defaults(func=ask)

    retrieve_parser = subparsers.add_parser("retrieve", help="Retrieve context from vector DB")
    retrieve_parser.add_argument("question", help="Question text")
    retrieve_parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")
    retrieve_parser.add_argument("--json-output", action="store_true", help="Print JSON output")
    retrieve_parser.set_defaults(func=retrieve)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    try:
        args.func(args)
    except Exception as exc:  # noqa: BLE001
        print(f"[error] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
