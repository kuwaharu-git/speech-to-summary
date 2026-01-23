# 音声要約パイプライン（Whisper + LLM）

## 概要
音声ファイル（例: mp3）をWhisperで文字起こしし、LLM（Ollama/llama3.2:3b）で日本語要約するパイプラインです。

- 2つの実行方法：CLIモード（`main.py`）と Web UI（`app.py` / Streamlit）
- 2ノード構成（文字起こし・要約）を `StateGraph` で管理
- 音声ファイルは `data/` ディレクトリに配置

## 使い方

### CLIモード（`main.py`）
```sh
uv sync
python main.py
# → 音声ファイルパスを入力（例: data/sample.mp3）
```

### Web UI（`app.py`）
```sh
uv sync
streamlit run app.py
# → ブラウザで http://localhost:8501 にアクセス
```

## 依存・要件
- Python 3.9+
- [Whisper](https://github.com/openai/whisper)
- [LangChain](https://github.com/langchain-ai/langchain)
- [LangGraph](https://github.com/langchain-ai/langgraph)
- [Ollama](https://ollama.com/)（llama3.2:3b モデルを利用）

※初回実行時にWhisperモデルの重みを自動DL。Ollamaのセットアップ・モデル準備も必要。

## 設計・開発ワークフロー
- すべての状態は `GraphState` TypedDict で管理
- 30秒ごとに音声を分割し逐次文字起こし
- 要約プロンプトは日本語・誤字修正指示付き
- 言語検出・出力はprintで表示
- テスト・ビルドスクリプトは未実装（必要に応じて拡張）

## 主要ファイル
- `main.py` : CLIパイプライン本体・ノード定義
- `app.py` : Streamlit Web UI・ノード定義（UIコンポーネント付き）
- `pyproject.toml` : 依存管理
- `data/` : 音声ファイル配置用
- `.github/copilot-instructions.md` : Copilot用開発ガイドライン

---

### 拡張・カスタマイズ
- ノード追加やパイプライン変更時は `.github/copilot-instructions.md` も更新してください。
