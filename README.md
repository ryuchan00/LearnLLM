# Ollama + RAG 学習用セットアップ（Blue Archive Wiki）

このリポジトリは、`https://bluearchive.wikiru.jp/` を対象に、
**ローカル環境の Ollama と ChromaDB で RAG を構築する学習用サンプル**です。

実装は [`rag_ollama_bluearchive.py`](./rag_ollama_bluearchive.py) にまとまっています。

## 0. 使い方（クイックスタート）

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
ollama pull mxbai-embed-large
ollama pull qwen2.5:7b
python3 rag_ollama_bluearchive.py ingest --reset
python3 rag_ollama_bluearchive.py ask "対策委員会編の概要を教えて"
```

最短では上の7行で、ベクトルDB作成から質問応答まで試せます。

## 1. 何を作るか

このサンプルで作るのは次の流れです。

1. Wiki をクロールして本文テキストを収集
2. テキストをチャンク分割
3. Ollama の埋め込みモデルでベクトル化
4. ChromaDB に保存（ベクトルDB）
5. 質問時に類似チャンクを検索して、Ollama の生成モデルに渡して回答

## 2. RAG の全体像（ざっくり）

- **Ingest（事前準備）**
  - ドキュメントをベクトルDBに入れる工程
- **Retrieve（検索）**
  - 質問文をベクトル化し、近いチャンクを top-k 件取り出す
- **Generate（生成）**
  - 取り出したチャンクだけを文脈として LLM に回答させる

これで、LLM の事前学習にない最新/特定ドメイン情報にも回答しやすくなります。

## 3. 前提条件

- Python 3.10+
- Ollama がローカルで起動している
- ネットワーク接続（初回クロール時）

## 4. セットアップ

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Ollama モデルを準備します（例）。

```bash
ollama pull mxbai-embed-large
ollama pull qwen2.5:7b
```

## 5. ベクトルDBを作る（Ingest）

```bash
python3 rag_ollama_bluearchive.py ingest \
  --start-url "https://bluearchive.wikiru.jp/" \
  --max-pages 120 \
  --chunk-size 500 \
  --chunk-overlap 80 \
  --reset
```

主なオプション:

- `--max-pages`: 何ページまでクロールするか
- `--max-doc-chars`: 1ページあたり何文字まで保持するか（長すぎるページの暴走防止）
- `--crawl-delay`: サイトへの負荷を下げる待機秒
- `--chunk-size`: 1チャンクの文字数
- `--chunk-overlap`: 前後チャンクの重なり
- `--max-embed-chars`: 埋め込み前に安全分割する最大文字数（`input length exceeds context length` 回避）
- `--seed-url`: 追加で優先クロールしたいURL（複数回指定可）
- `--reset`: 既存コレクションを削除して再構築

デフォルトのシードには `リオ` / `トキ` も含めてあります（未収録になりやすいキャラの取りこぼし対策）。

実行後、デフォルトでは `./vector_db` に ChromaDB が保存されます。

## 6. 質問する（Ask）

```bash
python3 rag_ollama_bluearchive.py ask \
  "アビドス高等学校の特徴を教えて" \
  --top-k 5 \
  --llm-model qwen2.5:7b
```

出力:

- `=== Answer ===` 回答本文
- `=== Sources ===` 参照元ページ一覧

## 6.1 Codex/Claude にも読ませられる？

読ませられます。  
ポイントは、**「モデルを再学習させる」のではなく、検索した文脈を毎回プロンプトに渡す**ことです。

- このリポジトリで使う共通部分:
  - 質問を埋め込みに変換
  - ChromaDB で top-k 検索
  - 取得チャンクを `context` として整形
- 生成先だけ差し替える:
  - Ollama（現状実装済み）
  - OpenAI/Codex 系モデル
  - Claude

処理の考え方（擬似コード）:

```python
question = "アビドス高等学校の特徴を教えて"
context, sources = retrieve_from_vector_db(question)  # ChromaDB 検索結果

prompt = f"""
以下のContextだけを根拠に日本語で回答してください。
不足情報は不足と明記してください。
Context:
{context}
Question:
{question}
"""

# ここを差し替えるだけ
answer_openai = call_openai_or_codex_api(prompt)
answer_claude = call_claude_api(prompt)
```

注意:

- RAGの品質は「検索結果の質」で大きく決まります（`top-k`, `chunk-size` の調整が重要）。
- APIの具体的な呼び出しコードは、SDK更新があるため各公式ドキュメントの最新記法を参照してください。
- セキュリティのため、APIキーは環境変数（例: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`）で管理してください。

## 6.2 ベクトルDBの基本仕組み（次元の考え方）

ベクトルDBでは、テキストを「意味ベクトル」に変換して保存し、距離の近さで検索します。

1. テキストを埋め込みモデルでベクトル化（例: `[0.12, -0.03, ...]`）
2. ベクトル + 元テキスト + メタデータ（URLなど）を保存
3. 質問文も同じ埋め込みモデルでベクトル化
4. コサイン距離などで近いベクトルを `top-k` 件取り出す
5. 取り出した本文をLLMに渡して回答を作る（RAG）

次元数について:

- 次元数（`d`）は埋め込みモデルごとに固定です
- 例として 384 / 768 / 1024 / 1536 / 3072 などがあります（モデル依存）
- 同じコレクションでは基本的に同じ埋め込みモデルを使ってください
- 次元が異なるベクトルは同じインデックスに混ぜられません

このプロジェクトでの次元確認（取り込み後）:

```bash
python3 - <<'PY'
import chromadb

db = chromadb.PersistentClient(path="./vector_db")
col = db.get_collection("bluearchive_wikiru")
row = col.get(limit=1, include=["embeddings"])

if row["embeddings"]:
    print("embedding dimension =", len(row["embeddings"][0]))
else:
    print("collection is empty; run ingest first")
PY
```

## 6.3 Codex CLI でRAG回答するスクリプト

このリポジトリには `ask_codex_exec.py` を追加しています。  
処理は「ChromaDB検索 -> Context生成 -> `codex exec` に投入」です。

実行コマンド:

```bash
source .venv/bin/activate
python3 ask_codex_exec.py "対策委員会編の概要を教えて"
```

モデル指定の例:

```bash
python3 ask_codex_exec.py "対策委員会編の概要を教えて" --codex-model gpt-5.3-codex
```

Context確認だけしたい場合:

```bash
python3 ask_codex_exec.py "対策委員会編の概要を教えて" --dry-run --print-context
```

`segmentation fault` が出る場合のフォールバック:

```bash
python3 ask_codex_exec.py "対策委員会編の概要を教えて" --dry-run \
  | codex exec --skip-git-repo-check -
```

補足:

- `warning: Codex could not find system bubblewrap ...` は「同梱版を使って継続する」警告です。実行継続できるなら致命的ではありません。
- `mcp startup: no servers` もMCP未設定の通知で、RAG連携そのものには通常影響しません。

## 7. コードの読みどころ（学習向け）

### 7-1. クロール処理

`crawl_site()` が BFS で同一ドメイン内リンクをたどります。

- 不要URL（画像/CSS/編集系クエリ）は `is_content_url()` で除外
- HTML本文抽出は `extract_main_text()` で実施

### 7-2. チャンク分割

`split_text()` は文字数ベースで切り、
可能なら改行や句点で自然な区切りになるようにしています。

### 7-3. 埋め込み

`OllamaClient.embed()` で埋め込みを取得します。

- 新API: `/api/embed`
- 旧API: `/api/embeddings`（フォールバック）

### 7-4. ベクトルDB保存

`ingest()` で `collection.upsert()` します。

- ID は `url + chunk_index` から SHA1 で安定生成
- 同じデータを再投入しても上書きしやすい設計

### 7-5. 検索 + 生成

`ask()` の処理:

1. 質問を埋め込み
2. ChromaDB で類似チャンク検索
3. 取得したチャンクをプロンプトに詰める
4. `/api/generate` で回答生成

## 8. よく調整するポイント

- 回答精度を上げたい:
  - `--top-k` を増やす（例: 5 -> 8）
  - `--chunk-size` を見直す（長すぎるとノイズ増）
  - `--max-pages` を増やす（対象ページのカバレッジを増やす）
  - `--seed-url` で知りたい領域のページを優先クロールする
- 速度を上げたい:
  - `--max-pages` を減らす
  - `--embed-batch-size` を調整
- メモリを抑えたい:
  - 小さい埋め込みモデルに変更
  - クロールページ数を抑える

## 8.1 よく使うコマンド例

再構築せずに追加入力（既存コレクションにupsert）:

```bash
python3 rag_ollama_bluearchive.py ingest --max-pages 200
```

DB保存先やコレクション名を変更:

```bash
python3 rag_ollama_bluearchive.py \
  --db-path ./db_ba \
  --collection ba_study \
  ingest --reset
```

別モデルで回答:

```bash
python3 rag_ollama_bluearchive.py ask "ゲヘナ学園の説明をして" --llm-model llama3.1:8b
```

特定トピックを優先して再構築（例: ホシノ）:

```bash
python3 rag_ollama_bluearchive.py ingest --reset \
  --max-pages 180 \
  --seed-url "https://bluearchive.wikiru.jp/?%E3%83%9B%E3%82%B7%E3%83%8E"
```

検索だけ先に確認:

```bash
python3 rag_ollama_bluearchive.py retrieve "ホシノについて教えて" --json-output
```

## 8.2 よくあるエラー

`The virtual environment was not created successfully because ensurepip is not available`:

Ubuntu/Debian では `python3.10-venv` が不足している可能性があります。

```bash
sudo apt-get update
sudo apt-get install -y python3.10-venv
python3 -m venv .venv
```

`ModuleNotFoundError: No module named 'chromadb'`:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`Failed request to http://127.0.0.1:11434`:

- Ollamaが起動していない可能性があります
- `ollama list` で接続確認し、必要なら Ollama を起動してください

埋め込みモデル未取得エラー:

```bash
ollama pull mxbai-embed-large
```

`Ollama API error ... input length exceeds the context length`:

- 本実装では `--max-embed-chars` で自動安全分割します
- 必要に応じてさらに小さくしてください（例: `--max-embed-chars 240`）

質問やContextが `繝...` のように文字化けする:

```bash
export LANG=ja_JP.UTF-8
export LC_ALL=ja_JP.UTF-8
```

その後、同じコマンドを再実行してください。

## 9. 注意点

- 対象サイトの利用規約・robots.txt・アクセス負荷に配慮してください。
- このコードは学習用の最小実装です。運用用途では以下を追加してください。
  - 再クロール差分更新
  - HTML抽出の品質改善
  - キャッシュ、リトライ戦略
  - 評価指標（RAGAS等）

## 10. すぐ試せる最短コマンド

```bash
python3 rag_ollama_bluearchive.py ingest --reset
python3 rag_ollama_bluearchive.py ask "対策委員会編の概要を教えて"
```
