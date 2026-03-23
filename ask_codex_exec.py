#!/usr/bin/env python3
"""Retrieve local RAG context and ask Codex via `codex exec`."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys


def build_codex_prompt(question: str, context: str) -> str:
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ask Codex using local RAG context")
    parser.add_argument("question", help="Question text")

    parser.add_argument("--db-path", default="./vector_db", help="ChromaDB persistence directory")
    parser.add_argument("--collection", default="bluearchive_wikiru", help="Collection name")
    parser.add_argument("--ollama-base-url", default="http://127.0.0.1:11434", help="Ollama base URL")
    parser.add_argument("--ollama-timeout", type=int, default=120, help="Ollama HTTP timeout in seconds")
    parser.add_argument("--embedding-model", default="mxbai-embed-large", help="Ollama embedding model")
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")

    parser.add_argument("--codex-binary", default="codex", help="Codex CLI binary")
    parser.add_argument("--codex-model", default="", help="Optional Codex model name")
    parser.add_argument("--print-context", action="store_true", help="Print retrieved context before asking")
    parser.add_argument("--dry-run", action="store_true", help="Only print prompt; do not call codex")

    return parser


def retrieve_context(args: argparse.Namespace) -> str:
    cmd = [
        sys.executable,
        "rag_ollama_bluearchive.py",
        "--db-path",
        args.db_path,
        "--collection",
        args.collection,
        "--ollama-base-url",
        args.ollama_base_url,
        "--ollama-timeout",
        str(args.ollama_timeout),
        "--embedding-model",
        args.embedding_model,
        "retrieve",
        args.question,
        "--top-k",
        str(args.top_k),
        "--json-output",
    ]

    env = os.environ.copy()
    # Parent/child locale mismatch can corrupt Japanese text; force UTF-8 JSON over pipes.
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"

    completed = subprocess.run(cmd, capture_output=True, text=False, env=env)
    if completed.returncode != 0:
        stderr_text = completed.stderr.decode("utf-8", errors="replace").strip()
        stdout_text = completed.stdout.decode("utf-8", errors="replace").strip()
        detail = stderr_text or stdout_text or "unknown error"
        raise RuntimeError(f"Failed to retrieve context: {detail}")

    try:
        payload = json.loads(completed.stdout.decode("utf-8"))
    except json.JSONDecodeError as exc:
        snippet = completed.stdout.decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"Invalid JSON from retrieve command: {snippet}") from exc

    context = payload.get("context", "")
    if not context:
        raise RuntimeError("No context retrieved from vector DB")
    return context


def is_possible_mojibake(text: str) -> bool:
    return sum(text.count(marker) for marker in ("繝", "縺", "荳", "螟", "譛")) >= 2


def run_codex(args: argparse.Namespace, prompt: str) -> int:
    cmd = [args.codex_binary, "exec", "--skip-git-repo-check"]
    if args.codex_model:
        cmd.extend(["--model", args.codex_model])
    cmd.append("-")

    env = os.environ.copy()
    env.setdefault("LANG", "C.UTF-8")
    env.setdefault("LC_ALL", "C.UTF-8")
    completed = subprocess.run(cmd, input=prompt.encode("utf-8"), env=env)
    if completed.returncode < 0:
        signal_num = -completed.returncode
        raise RuntimeError(
            f"`codex exec` crashed by signal {signal_num}. "
            "Try `--dry-run` first and then pipe manually: `python3 ask_codex_exec.py ... --dry-run | codex exec -`"
        )
    return completed.returncode


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    args = build_parser().parse_args()
    if is_possible_mojibake(args.question):
        print(
            "[warn] Question text may be mojibake. If possible, run with UTF-8 locale "
            "(e.g. LANG=ja_JP.UTF-8).",
            file=sys.stderr,
        )

    context = retrieve_context(args)
    prompt = build_codex_prompt(args.question, context)

    if args.print_context:
        print("=== Retrieved Context ===", file=sys.stderr)
        print(context, file=sys.stderr)
        print("=== End Context ===", file=sys.stderr)

    if args.dry_run:
        print(prompt)
        return

    raise SystemExit(run_codex(args, prompt))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"[error] {exc}", file=sys.stderr)
        raise SystemExit(1)
