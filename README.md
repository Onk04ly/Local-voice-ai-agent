# Voice-Controlled Local AI Agent

A voice-powered AI agent that listens to your commands, understands your intent, and takes real actions — creating files, writing code, summarizing text — all through a clean Gradio web interface. Powered entirely by the **Groq free tier** (no paid APIs, no local GPU required).

---

## What It Does

Speak (or upload audio) a command like:

> *"Create a Python file with a retry function"*

And the agent will:
1. **Transcribe** your voice using Groq Whisper
2. **Classify** the intent using Groq LLaMA
3. **Execute** the action — generating the code and writing it to `output/`
4. **Display** the result in the browser UI

Supports compound commands — *"create a notes file and summarize this text"* — handled as two separate actions in one utterance.

---

## Architecture

```
Audio Input (mic / upload)
        │
        ▼
   stt.py  ──── Groq Whisper (whisper-large-v3)
        │           transcribes audio → text
        ▼
  intent.py ──── Groq LLaMA (llama-3.1-8b-instant)
        │           classifies text → list of intent objects
        ▼
  tools.py ──── executes each intent
        │    ├── create_file   → touch file in output/
        │    ├── write_code    → Groq LLaMA generates code → writes to output/
        │    ├── summarize     → Groq LLaMA summarizes text
        │    └── general_chat  → Groq LLaMA free-form response
        ▼
  app.py  ──── Gradio UI renders results
        │
        └── problems.py ──── logs errors to problems.txt (with AI explanations)
```

**Key design decisions:**
- All file writes are sandboxed to `output/` — path traversal is blocked at `tools.py:_safe_path()`
- Intent fallback: if the LLM returns malformed JSON, the full utterance becomes a `general_chat`
- Error explanations: every exception is passed to Groq LLaMA to generate a human-readable diagnosis in `problems.txt`

---

## Project Structure

```
PrimetradeAI/
├── app.py          # Gradio UI + pipeline orchestrator
├── stt.py          # Speech-to-text via Groq Whisper
├── intent.py       # Intent classification via Groq LLaMA
├── tools.py        # Tool executors (create_file, write_code, summarize, general_chat)
├── problems.py     # Error logging with AI-generated explanations
├── config.py       # Environment config, paths, model names
├── requirements.txt
├── .env            # Your secrets (not committed)
├── output/         # All generated files land here (auto-created)
├── problems.txt    # Error log (auto-created on first error)
└── tests/
    ├── test_app.py
    ├── test_intent.py
    ├── test_tools.py
    ├── test_stt.py
    └── test_problems.py
```

---

## Prerequisites

- Python 3.10+
- A **free** [Groq API key](https://console.groq.com) — no credit card required
- A microphone (or any `.mp3` / `.wav` / `.m4a` audio file)

> **No GPU needed.** All inference runs on Groq's cloud infrastructure for free.

---

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/Onk04ly/PrimetradeAI.git
cd PrimetradeAI
```

### 2. Create and activate a virtual environment

```bash
python -m venv .myenv

# Windows
.myenv\Scripts\activate

# macOS / Linux
source .myenv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up your API key

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Get your free key at [console.groq.com](https://console.groq.com). The free tier includes:
- **Whisper** (`whisper-large-v3`): 20 requests/min, 2,000 requests/day
- **LLaMA** (`llama-3.1-8b-instant`): 30 requests/min, 14,400 requests/day

### 5. Run the app

```bash
python app.py
```

Open your browser to `http://localhost:7860`. You'll see the Gradio interface — click the microphone, speak a command, and hit **Process**.

---

## Supported Commands

| What you say | Intent | What happens |
|---|---|---|
| "Create a text file called notes" | `create_file` | Empty `notes.txt` created in `output/` |
| "Write a Python file with a retry function" | `write_code` | `retry.py` generated and saved to `output/` |
| "Create a JavaScript file that fetches data from an API" | `write_code` | `fetch_data.js` generated and saved to `output/` |
| "Summarize: [paste text]" | `summarize` | LLM summary returned in UI |
| Anything else | `general_chat` | Free-form LLM response |

**Compound commands work too:**
> *"Create a Python file with a fibonacci sequence and summarize what fibonacci means"*
→ generates `fibonacci.py` **and** returns a summary, in one pass.

---

## How Each Module Works

### `config.py`
Single source of truth. Loads `.env`, sets model names, anchors `OUTPUT_DIR` and `PROBLEMS_FILE` to the project root (not the working directory). Auto-creates `output/` on import.

### `stt.py`
Sends your audio file to Groq's Whisper API. Raises `FileNotFoundError` if the path is invalid, propagates Groq API errors for `app.py` to catch and log.

### `intent.py`
Sends the transcription to LLaMA with a strict system prompt. Returns a list of intent objects like:
```json
[
  {
    "intent": "write_code",
    "parameters": {
      "filename": "retry.py",
      "language": "python",
      "description": "retry function with exponential backoff"
    }
  }
]
```
Falls back to `general_chat` if the model returns malformed JSON.

### `tools.py`
Routes each intent object to the right executor:
- `create_file` — calls `Path.touch()` to create an empty file
- `write_code` — calls LLaMA to generate code, writes it to `output/<filename>`
- `summarize` — calls LLaMA to summarize provided text
- `general_chat` — calls LLaMA for a free-form response

All file operations go through `_safe_path()` which blocks path traversal (`../../etc/passwd` style attacks).

### `problems.py`
Every exception in the pipeline triggers `log_problem(stage, error)`, which:
1. Auto-increments a problem counter
2. Calls LLaMA to generate a structured diagnosis (description, root cause, solution steps, code fix)
3. Appends the full entry to `problems.txt`

Example entry:
```
PROBLEM #1
DATE & TIME   : 2026-04-18 14:32:01
STAGE         : STT
ERROR TYPE    : AuthenticationError
ERROR MESSAGE : 401 Unauthorized
DESCRIPTION:
Your Groq API key is missing or invalid...
ROOT CAUSE:
...
REAL-WORLD SOLUTION:
Step 1: Check your .env file...
```

### `app.py`
Wires everything together in a 4-output Gradio interface:
- **Transcription** — raw text from Whisper
- **Detected Intents** — one per line
- **Actions Taken** — intent + parameters
- **Final Output** — results from tool execution

---

## Running Tests

```bash
pytest tests/ -v
```

All tests mock the Groq API — no network calls, no API key needed for testing.

```
tests/test_app.py       - pipeline orchestration, compound commands, error handling
tests/test_intent.py    - classifier routing, JSON parsing, fallback behavior
tests/test_tools.py     - file creation, code generation, path traversal blocking
tests/test_stt.py       - transcription, missing file handling, API errors
tests/test_problems.py  - error logging, counter increment, Groq fallback
```

---

## Troubleshooting

**"GROQ_API_KEY is not set"**
→ Create `.env` with `GROQ_API_KEY=your_key_here` and restart.

**Python file generated in UI but not saved to `output/`**
→ Fixed in latest version. The intent classifier now correctly routes "create a Python file with X" to `write_code` instead of `general_chat`.

**Gradio won't start**
→ Run `pip install --upgrade gradio` — version compatibility issue with older installs.

**`problems.txt` growing large**
→ Safe to delete — it's regenerated fresh on the next error.

---

## Extending the Agent

Add a new tool in 3 steps:

**1. Add the intent to `intent.py` system prompt:**
```python
# In SYSTEM_PROMPT, add to the intents list:
# - search_web: {"query": "<search terms>"}
```

**2. Write the executor in `tools.py`:**
```python
def search_web(query: str) -> str:
    # your implementation
    return results
```

**3. Route it in `execute_intent()`:**
```python
elif intent == "search_web":
    return search_web(params.get("query", ""))
```

That's it — the pipeline picks it up automatically.

---

## Models Used

| Model | Provider | Used For | Free Tier |
|---|---|---|---|
| `whisper-large-v3` | Groq | Speech-to-text | 20 RPM / 2K RPD |
| `llama-3.1-8b-instant` | Groq | Intent classification, code gen, summarization, chat | 30 RPM / 14.4K RPD |

Both chosen for maximum capability within Groq's free tier constraints. The system has no dependency on local GPU (designed for 8GB RAM machines).

---

## License

MIT
