# Adaptive-Memory-Agent

Adaptive-Memory-Agent is a command-line prototype of an adaptive memory agent. It combines short-term conversation memory, long-term vector memory, user profile reflection, and DashScope/Qwen generation into one interactive system.

The project is intended as a clean research and engineering baseline: the agent can remember useful interactions, retrieve relevant memories, and gradually adapt response style through a structured user profile.

## Features

- Short-term memory: keeps recent conversation turns and injects a clipped history into prompts.
- Long-term vector memory: uses `sentence-transformers` embeddings and FAISS retrieval.
- FadeMem lifecycle: applies importance, fusion count, time decay, turn decay, LML/SML layering, and soft forgetting.
- Adaptive user profile: updates global communication preferences and domain-specific behavior through reflection.
- Multi-user isolation: stores profiles, memories, and logs under each `user_id`.
- Safe local defaults: `.env`, `data/`, virtual environments, and Python caches are ignored by Git.

## Project Structure

```text
.
├── main.py                    # CLI entry point
├── configs/
│   ├── prompts.py             # Prompt templates, profile enums, value aliases
│   └── settings.py            # Runtime config, domains, model names, memory parameters
├── core/
│   ├── controller.py          # One-turn agent orchestration
│   ├── llm/adapter.py         # DashScope adapter and output parsing
│   ├── memory/session.py      # Short-term session memory
│   ├── memory/vector_store.py # FadeMem vector store and persistence
│   └── profile/               # User profile manager and reflector
├── utils/                     # JSON parsing, logging, quality checks, redaction
├── .env.example               # Environment variable template
├── requirements.txt
└── LICENSE
```

## Requirements

- Python 3.10 or 3.11 is recommended.
- A DashScope API key.
- Network access for the first embedding model download, unless the model is already cached.

Default models:

```text
LLM_MODEL_NAME=qwen2.5-14b-instruct
EMBEDDING_MODEL_NAME=BAAI/bge-small-zh-v1.5
```

`HF_ENDPOINT` defaults to `https://hf-mirror.com` in `configs/settings.py`. You can override it in `.env`.

## Quick Start

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create your local environment file:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set your API key:

```env
DASH_SCOPE_API_KEY=your_dashscope_api_key_here
```

Run the agent:

```powershell
python main.py
```

## Configuration

Supported environment variables:

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `DASH_SCOPE_API_KEY` | Yes | empty | DashScope API key used by the Qwen model call. |
| `AGENT_USER_ID` | No | `local_user` | Default user namespace for profiles, memories, and logs. |
| `LLM_MODEL_NAME` | No | `qwen2.5-14b-instruct` | DashScope generation model name. |
| `EMBEDDING_MODEL_NAME` | No | `BAAI/bge-small-zh-v1.5` | SentenceTransformers embedding model. |
| `AGENT_DEBUG` | No | `false` | Enables verbose retrieval/profile/debug output. Keep off for normal use. |
| `HF_ENDPOINT` | No | `https://hf-mirror.com` | Hugging Face endpoint for model downloads. |
| `DASHSCOPE_MAX_RETRIES` | No | `3` | LLM retry count for transient failures. |
| `DASHSCOPE_RETRY_BASE_DELAY` | No | `1.0` | Base retry delay in seconds. |
| `DASHSCOPE_RETRY_MAX_DELAY` | No | `20.0` | Maximum retry delay in seconds. |

System environment variables take priority over `.env`.

## CLI Usage

Inside the interactive session:

- Ask normal questions to chat with the agent.
- Type `clear` to clear the current short-term session.
- Type `切换用户 new_user_id` to switch user storage.
- Type `exit`, `quit`, or `退出` to save and exit.

## Runtime Data

Runtime data is created under `data/` when the agent runs:

```text
data/
├── profiles/   # user profile JSON files
├── memories/   # FAISS indexes and memory metadata
└── logs/       # interaction logs and negative samples
```

`data/` is ignored by Git because it may contain private user inputs, profile traits, retrieved memories, and interaction logs.

## FAISS And Embedding Notes

The project depends on `faiss-cpu`. On some Windows/Python combinations, `pip install faiss-cpu` may fail. If that happens:

- Use Python 3.10 or 3.11.
- Try a Conda environment.
- Use WSL/Linux if native Windows wheels are unavailable.

The first run may download `BAAI/bge-small-zh-v1.5`. Startup will be faster after the model is cached.

## Troubleshooting

### `未设置环境变量 DASH_SCOPE_API_KEY`

Make sure `.env` exists in the project root and contains `DASH_SCOPE_API_KEY`. You can also set `DASH_SCOPE_API_KEY` as a system environment variable.

### Too much terminal output

Set `AGENT_DEBUG=false` or remove it from `.env`. Debug mode is off by default because debug output can include retrieved memories, profile signals, and internal reasoning metadata.

### Import error for `faiss` or `sentence_transformers`

Reinstall dependencies inside the active virtual environment:

```powershell
pip install -r requirements.txt
```

If FAISS still fails on Windows, try Conda or WSL.

## Security And Privacy

- Do not commit `.env`.
- Do not commit `data/`.
- Keep `AGENT_DEBUG=false` for normal use.
- Review logs before sharing them.
- Avoid pasting private user data into issues or pull requests.

## GitHub Upload Checklist

Before publishing:

```powershell
Test-Path .env
Test-Path data
Get-ChildItem -Recurse -Directory -Force -Filter __pycache__
```

Expected for a clean public upload:

- `.env` should not exist in the repository snapshot.
- `data/` should not exist in the repository snapshot.
- `__pycache__/` directories should not exist.

Then initialize a fresh repository if needed:

```powershell
git init
git add .
git commit -m "Initial public release"
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
