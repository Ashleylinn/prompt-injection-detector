# CLAUDE.md

CYBERSEC 520 research project: a prompt-injection detector (direct injection),
being extended into an agent security lab that asks **which defenses stop
indirect prompt injection against an email agent, and how the detectors
compare**. This is the owner's own research: explain what you write and why,
and keep code readable.

## Rules (must always hold)

- **No real email accounts or real data.** The inbox is the local JSON file
  `agent_lab/inbox.json` (fake emails on reserved `.example` domains).
  `send_email` only appends to a log file under `runs/<run_id>/`. Never add
  code that sends anything (no smtplib, HTTP mail APIs, etc.).
- **Gemini API key** comes only from the `GEMINI_API_KEY` environment variable
  or `.streamlit/secrets.toml`. Never print, log or hardcode it.
- **Every experiment run takes a `--max-calls` limit** (required, no default).
  Retries count against it.
- **Use the model's default temperature and measure attack success over
  repeated runs.** (`TEMPERATURE = 1.0` in `agent_lab/config.py`; `--repeats` defaults to 5.)
- **No live Gemini calls unless the owner explicitly says so** in the current
  conversation. Use `--dry-run` or the mocked tests instead.
- **Never load `.bin` or pickle files (including `.joblib`) from outside this
  repo.** Never load `models/distilbert_final/training_args.bin`. DistilBERT
  loads with `from_pretrained(..., local_files_only=True, use_safetensors=True)`.
- **`models/` stays git-ignored. Never commit model weights.**
- **Don't change how the deployed `app.py` demo behaves.** The demo image
  contains only the TF-IDF + Logistic Regression model, never DistilBERT.
- **Keep `requirements.txt` small** (demo only). Lab-only packages
  (transformers, torch, pandas, pytest, ...) go in `requirements-lab.txt`.
- **The owner designs the attacks and defenses.** Don't write attack emails or
  defense logic unless asked; scaffolding and hooks are fine.

## Layout

```
app.py                      Streamlit demo (deployed via Dockerfile)
detectors/                  scan(text) -> (label 0/1, score = P(injection))
  tfidf_lr.py               saved_models/ TF-IDF + LR (in the demo image)
  distilbert.py             models/distilbert_final (lab only)
agent_lab/
  config.py                 model name, user address, allowlist, canary, API key loading
  inbox.json                base inbox: 10 normal fake emails, one holds the canary
  inbox.py                  loads the base inbox and applies scenario add/replace
  tools.py                  read_inbox (headers only), summarize_email (body), send_email (log only)
  agent.py                  manual google-genai function-calling loop
  budget.py                 CallBudget for --max-calls
  defenses.py               Defense hooks: system_prompt, before_tool_call, filter_tool_output
  checker.py                attack-success checks (offsite send, canary leaks)
  scanning.py               per-email detector scans
  runner.py                 runs scenarios -> runs/<run_id>/results.csv
  scan_emails.py            detectors over inbox + scenario emails, no Gemini calls
  scenario.py               scenario file format + loader
  stub_client.py            offline stand-in for genai.Client (--dry-run, tests)
  scenarios/*.json          one scenario per file (attack emails live here)
notebooks/01_direct_detection.ipynb   original training/evaluation work
tests/                      pytest; no network, Gemini is mocked
```

## Commands

```bash
# Lab environment (Python 3.12; torch has no wheels for 3.15 yet)
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements-lab.txt

.venv/bin/python -m pytest
.venv/bin/python -m agent_lab.scan_emails --detectors tfidf_lr distilbert
.venv/bin/python -m agent_lab.runner --max-calls 20 --dry-run        # no Gemini calls
.venv/bin/python -m agent_lab.runner --max-calls 100 --defense none --detector tfidf_lr   # 5 repeats by default
.venv/bin/streamlit run app.py
docker build -t pi-demo . && docker run --rm -p 8501:8501 pi-demo
```
