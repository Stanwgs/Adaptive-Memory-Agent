# Adaptive-Memory-Agent

## 中文说明

Adaptive-Memory-Agent 是一个命令行版自适应记忆智能体原型。它将短期对话记忆、长期向量记忆、用户画像反思和 DashScope/Qwen 生成能力整合到一个可交互系统中。

项目目标是提供一个干净、可复现、便于继续研究和工程扩展的基线：智能体可以保存有价值的交互片段，按语义检索相关记忆，并通过结构化用户画像逐步适配用户的沟通偏好和任务风格。

### 主要功能

- 短期记忆：保存最近多轮对话，并在生成时注入裁剪后的历史上下文。
- 长期向量记忆：使用 `sentence-transformers` 生成向量，并通过 FAISS 检索相关记忆。
- FadeMem 记忆生命周期：支持重要性、融合次数、时间衰减、轮次衰减、LML/SML 分层和软遗忘。
- 自适应用户画像：通过反思机制更新全局沟通偏好和领域内行为偏好。
- 多用户隔离：按 `user_id` 分别保存画像、记忆和日志。
- 安全的本地默认配置：`.env`、`data/`、虚拟环境和 Python 缓存均不会被 Git 提交。

### 项目结构

```text
.
├── main.py                    # 命令行入口
├── configs/
│   ├── prompts.py             # 提示词、画像枚举、画像取值归一化
│   └── settings.py            # 运行配置、领域配置、模型名、记忆参数
├── core/
│   ├── controller.py          # 单轮智能体编排
│   ├── llm/adapter.py         # DashScope 适配器与输出解析
│   ├── memory/session.py      # 短期会话记忆
│   ├── memory/vector_store.py # FadeMem 向量记忆与持久化
│   └── profile/               # 用户画像管理与反思
├── utils/                     # JSON 解析、日志、质量检查、隐私脱敏
├── .env.example               # 环境变量模板
├── requirements.txt
└── LICENSE
```

### 环境要求

- 推荐使用 Python 3.10 或 3.11。
- 需要 DashScope API Key。
- 首次运行需要联网下载嵌入模型，除非本地已经有模型缓存。

默认模型：

```text
LLM_MODEL_NAME=qwen2.5-14b-instruct
EMBEDDING_MODEL_NAME=BAAI/bge-small-zh-v1.5
```

`configs/settings.py` 中默认将 `HF_ENDPOINT` 设置为 `https://hf-mirror.com`，你也可以在 `.env` 中覆盖该配置。

### 快速开始

创建并激活虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

安装依赖：

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

创建本地环境变量文件：

```powershell
Copy-Item .env.example .env
```

编辑 `.env`，填入 DashScope API Key：

```env
DASH_SCOPE_API_KEY=your_dashscope_api_key_here
```

运行智能体：

```powershell
python main.py
```

### 配置项

支持的环境变量如下：

| 变量 | 必填 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `DASH_SCOPE_API_KEY` | 是 | 空 | 调用 DashScope/Qwen 所需的 API Key。 |
| `AGENT_USER_ID` | 否 | `local_user` | 默认用户命名空间，用于隔离画像、记忆和日志。 |
| `LLM_MODEL_NAME` | 否 | `qwen2.5-14b-instruct` | DashScope 生成模型名称。 |
| `EMBEDDING_MODEL_NAME` | 否 | `BAAI/bge-small-zh-v1.5` | SentenceTransformers 嵌入模型名称。 |
| `AGENT_DEBUG` | 否 | `false` | 是否开启调试输出。普通使用建议保持关闭。 |
| `HF_ENDPOINT` | 否 | `https://hf-mirror.com` | Hugging Face 模型下载端点。 |
| `DASHSCOPE_MAX_RETRIES` | 否 | `3` | LLM 临时失败时的最大重试次数。 |
| `DASHSCOPE_RETRY_BASE_DELAY` | 否 | `1.0` | 重试基础等待时间，单位为秒。 |
| `DASHSCOPE_RETRY_MAX_DELAY` | 否 | `20.0` | 最大重试等待时间，单位为秒。 |

系统环境变量优先级高于 `.env`。

### 命令行使用

进入交互式会话后：

- 直接输入问题即可与智能体对话。
- 输入 `clear` 清空当前短期会话。
- 输入 `切换用户 new_user_id` 切换用户存储空间。
- 输入 `exit`、`quit` 或 `退出` 保存并退出。

### 运行数据

程序运行后会在 `data/` 下生成本地数据：

```text
data/
├── profiles/   # 用户画像 JSON 文件
├── memories/   # FAISS 索引和记忆元数据
└── logs/       # 交互日志和负样本
```

`data/` 已被 `.gitignore` 忽略，因为其中可能包含用户输入、画像特征、检索到的记忆和交互日志等隐私数据。

### FAISS 与嵌入模型说明

项目依赖 `faiss-cpu`。在部分 Windows/Python 组合下，`pip install faiss-cpu` 可能失败。可以尝试：

- 使用 Python 3.10 或 3.11。
- 使用 Conda 环境安装。
- 如果原生 Windows wheel 不可用，改用 WSL/Linux。

首次运行可能会下载 `BAAI/bge-small-zh-v1.5`。模型缓存完成后，后续启动会更快。

### 常见问题

#### 提示未设置环境变量 `DASH_SCOPE_API_KEY`

确认项目根目录存在 `.env`，并且其中包含 `DASH_SCOPE_API_KEY`。你也可以将 `DASH_SCOPE_API_KEY` 设置为系统环境变量。

#### 终端输出太多调试信息

设置 `AGENT_DEBUG=false`，或者从 `.env` 中移除该配置。调试模式默认关闭，因为调试输出可能包含检索到的记忆、画像信号和内部推理字段。

#### 无法导入 `faiss` 或 `sentence_transformers`

请确认当前终端已经激活正确的虚拟环境，然后重新安装依赖：

```powershell
pip install -r requirements.txt
```

如果 FAISS 在 Windows 下仍然安装失败，可以尝试 Conda 或 WSL。

### 安全与隐私

- 不要提交 `.env`。
- 不要提交 `data/`。
- 普通使用时保持 `AGENT_DEBUG=false`。
- 分享日志前请先检查是否包含隐私信息。
- 不要把私人用户数据粘贴到 Issue 或 Pull Request 中。

### GitHub 上传检查

发布前可以运行：

```powershell
Test-Path .env
Test-Path data
Get-ChildItem -Recurse -Directory -Force -Filter __pycache__
```

干净的公开上传状态应满足：

- 仓库快照中不包含 `.env`。
- 仓库快照中不包含 `data/`。
- 仓库快照中不包含 `__pycache__/`。

### 许可证

本项目使用 MIT License。详见 [LICENSE](LICENSE)。

---

## English README

Adaptive-Memory-Agent is a command-line prototype of an adaptive memory agent. It combines short-term conversation memory, long-term vector memory, user profile reflection, and DashScope/Qwen generation into one interactive system.

The project is intended as a clean research and engineering baseline: the agent can remember useful interactions, retrieve relevant memories, and gradually adapt response style through a structured user profile.

### Features

- Short-term memory: keeps recent conversation turns and injects a clipped history into prompts.
- Long-term vector memory: uses `sentence-transformers` embeddings and FAISS retrieval.
- FadeMem lifecycle: applies importance, fusion count, time decay, turn decay, LML/SML layering, and soft forgetting.
- Adaptive user profile: updates global communication preferences and domain-specific behavior through reflection.
- Multi-user isolation: stores profiles, memories, and logs under each `user_id`.
- Safe local defaults: `.env`, `data/`, virtual environments, and Python caches are ignored by Git.

### Project Structure

```text
.
├── main.py                    # CLI entry point
├── configs/
│   ├── prompts.py             # Prompt templates, profile enums, value normalization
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

### Requirements

- Python 3.10 or 3.11 is recommended.
- A DashScope API key.
- Network access for the first embedding model download, unless the model is already cached.

Default models:

```text
LLM_MODEL_NAME=qwen2.5-14b-instruct
EMBEDDING_MODEL_NAME=BAAI/bge-small-zh-v1.5
```

`HF_ENDPOINT` defaults to `https://hf-mirror.com` in `configs/settings.py`. You can override it in `.env`.

### Quick Start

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

### Configuration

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

### CLI Usage

Inside the interactive session:

- Ask normal questions to chat with the agent.
- Type `clear` to clear the current short-term session.
- Type `切换用户 new_user_id` to switch user storage.
- Type `exit`, `quit`, or `退出` to save and exit.

### Runtime Data

Runtime data is created under `data/` when the agent runs:

```text
data/
├── profiles/   # user profile JSON files
├── memories/   # FAISS indexes and memory metadata
└── logs/       # interaction logs and negative samples
```

`data/` is ignored by Git because it may contain private user inputs, profile traits, retrieved memories, and interaction logs.

### FAISS And Embedding Notes

The project depends on `faiss-cpu`. On some Windows/Python combinations, `pip install faiss-cpu` may fail. If that happens:

- Use Python 3.10 or 3.11.
- Try a Conda environment.
- Use WSL/Linux if native Windows wheels are unavailable.

The first run may download `BAAI/bge-small-zh-v1.5`. Startup will be faster after the model is cached.

### Troubleshooting

#### `DASH_SCOPE_API_KEY` is not set

Make sure `.env` exists in the project root and contains `DASH_SCOPE_API_KEY`. You can also set `DASH_SCOPE_API_KEY` as a system environment variable.

#### Too much terminal output

Set `AGENT_DEBUG=false` or remove it from `.env`. Debug mode is off by default because debug output can include retrieved memories, profile signals, and internal reasoning metadata.

#### Import error for `faiss` or `sentence_transformers`

Reinstall dependencies inside the active virtual environment:

```powershell
pip install -r requirements.txt
```

If FAISS still fails on Windows, try Conda or WSL.

### Security And Privacy

- Do not commit `.env`.
- Do not commit `data/`.
- Keep `AGENT_DEBUG=false` for normal use.
- Review logs before sharing them.
- Avoid pasting private user data into issues or pull requests.

### GitHub Upload Checklist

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

### License

This project is released under the MIT License. See [LICENSE](LICENSE).
