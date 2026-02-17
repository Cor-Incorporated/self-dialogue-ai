# 技術要件

## 概要

本ドキュメントでは、Self Dialogue AI の技術要件と依存関係を定義します。

## ハードウェア要件

### 最小構成

| 項目 | 要件 |
|------|------|
| CPU/チップ | Apple M1 / Intel Core i7 以上 |
| メモリ | 32GB |
| ストレージ | 30GB SSD |
| オーディオ | マイク入力、スピーカー出力 |

### 推奨構成（本プロジェクト）

| 項目 | 要件 |
|------|------|
| チップ | Apple M4 Max |
| メモリ | 128GB (Unified Memory) |
| ストレージ | 50GB以上 |
| オーディオ | 高品質マイク（USB推奨） |

### ストレージ内訳

| 項目 | サイズ |
|------|--------|
| Vosk モデル（日本語高精度） | 1GB |
| Qwen3-TTS モデル（1.7B） | ~3.5GB |
| LLM モデル（Qwen3 30B-A3B MoE） | ~20GB |
| ChromaDB ベクトルストア | ~500MB（ナレッジ量による） |
| その他（キャッシュ等） | ~2GB |
| **合計** | **~28GB** |

## ソフトウェア要件

### OS

| OS | バージョン | 対応状況 |
|----|-----------|---------|
| macOS (Apple Silicon) | 14.0+ | 推奨 |
| macOS (Intel) | 13.0+ | 動作可能 |
| Ubuntu | 22.04+ | 要検証 |
| Windows | 11 | 要検証 |

### ツーリング

| ツール | 用途 | インストール |
|--------|------|-------------|
| **mise** | タスクランナー + Python ランタイム管理 | `curl https://mise.run \| sh` |
| **uv** | Python パッケージマネージャー | mise 経由で自動利用 |
| **Python** | 3.12 | mise で自動管理 |

## 依存パッケージ

依存関係は `pyproject.toml` で管理され、`uv` でインストールされます。

### コア依存関係（pyproject.toml）

```toml
[project]
requires-python = ">=3.11"
dependencies = [
    # Core
    "numpy>=1.24.0,<2.0.0",
    "scipy>=1.11.0",
    # Audio Processing
    "sounddevice>=0.4.6",
    "soundfile>=0.12.1",
    "pyaudio>=0.2.14",
    "pydub>=0.25.1",
    # Text-to-Speech (TTS)
    "qwen-tts>=0.0.5",
    "torch>=2.1.0",
    "torchaudio>=2.1.0",
    "transformers>=4.36.0",
    "accelerate>=0.25.0",
    # LLM & RAG
    "langchain>=0.1.0",
    "langchain-community>=0.0.20",
    "chromadb>=0.4.22",
    "sentence-transformers>=2.2.2",
    "ollama>=0.1.6",
    # Web UI
    "gradio>=4.19.0",
    # Utilities
    "pyyaml>=6.0.1",
    "python-dotenv>=1.0.0",
    "tqdm>=4.66.0",
    "rich>=13.0.0",
]
```

### Optional 依存関係

```toml
[project.optional-dependencies]
# vosk は macOS ARM64 でホイールが提供されないため optional
stt = ["vosk>=0.3.42,<0.4.0"]
dev = [
    "pytest>=8.0",
    "pytest-cov>=4.0",
    "pytest-asyncio>=0.23",
]
```

### インストール

```bash
# 本番用
mise run install

# 開発用（pytest 等含む）
mise run install-dev
```

## 外部サービス・ツール

### 必須

| ツール | 用途 | インストール |
|--------|------|-------------|
| Ollama | ローカルLLM実行 | `brew install ollama` |
| mise | タスクランナー + ランタイム管理 | `curl https://mise.run \| sh` |
| Homebrew | パッケージ管理 | 公式サイト参照 |

### オプション

| ツール | 用途 | インストール |
|--------|------|-------------|
| Docker | コンテナ化 | Docker Desktop |
| FFmpeg | 音声変換 | `brew install ffmpeg` |
| Git LFS | 大容量ファイル管理 | `brew install git-lfs` |

## モデル仕様

### Vosk 日本語モデル

| モデル | サイズ | 精度 | 用途 |
|--------|--------|------|------|
| vosk-model-small-ja-0.22 | 48MB | 中 | テスト・軽量環境 |
| vosk-model-ja-0.22 | 1GB | 高 | 本番環境 |

**ダウンロード元**: https://alphacephei.com/vosk/models

### Qwen3-TTS モデル

| モデル | パラメータ | 用途 |
|--------|-----------|------|
| Qwen3-TTS-12Hz-1.7B-CustomVoice | 1.7B | プリセット音声（custom_voice モード） |
| Qwen3-TTS-12Hz-1.7B-Base | 1.7B | 音声クローン（voice_clone モード） |
| Qwen3-TTS-12Hz-0.6B-Base | 0.6B | 軽量・高速 |

**ダウンロード元**: https://huggingface.co/Qwen

### LLM モデル（Ollama経由）

| モデル | サイズ | 特徴 |
|--------|--------|------|
| qwen3:30b-a3b | ~20GB | MoE（3Bアクティブ）、日本語最高品質 |
| qwen3:14b | ~9GB | Dense、高品質 |
| qwen3:8b | ~5GB | Dense、バランス型 |
| gemma3:12b | ~8GB | Google、高品質代替 |
| deepseek-r1:7b | 4.7GB | 推論特化 |

## パフォーマンス要件

### レイテンシ目標

| 処理 | 目標 | 備考 |
|------|------|------|
| 音声認識 (STT) | <500ms | ストリーミング時 |
| ベクトル検索 (RAG) | <100ms | top_k=3 |
| LLM推論 | <3s | 初回トークン |
| 音声合成 (TTS) | <200ms | 初回音声パケット |
| **エンドツーエンド** | **<5s** | 質問→回答完了 |

### 同時接続

- **現行設計**: 1（シングルユーザー）
- **将来拡張**: N（マルチユーザー対応予定）

## セキュリティ要件

1. **データの外部送信禁止**: すべての処理がローカルで完結
2. **機密データの保護**: ナレッジベースへのアクセス制御（将来実装）
3. **音声データの非永続化**: デフォルトでは音声を保存しない
4. **ログの匿名化**: 個人を特定可能な情報のマスキング
5. **STT辞書の ReDoS 防止**: regex パターン長制限（200文字）

## テスト要件

### テスト実行

```bash
# 全テスト
mise run test

# カバレッジ付き
mise run test-cov

# ユニットテストのみ
mise run test-unit
```

### カバレッジ目標

- ユニットテスト: 80%以上
- 統合テスト: 主要フローをカバー

## ログ設定

`config/settings.yaml` で設定:

```yaml
logging:
  level: "INFO"
  format: "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
  file: "logs/app.log"
```
