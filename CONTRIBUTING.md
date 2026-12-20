# Contributing to Paraglide

Thank you for helping improve Paraglide!

## Development Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -v
python -m paraglide.tools.corpus_check
```

## Guidelines
- Keep **no screenshots** and **local-first** priorities intact.
- Never import `paraglide.llm.groq` or `paraglide.llm.gemini` outside `paraglide/llm/gate.py` (enforced by `tests/test_llm_gate_and_corpus.py`).
- Never hardcode API keys or bypass `SafetyGuard` / destructive-action confirmation gates.
- Add unit tests (with mocked OS/LLM backends) for new routing, action, or UI behaviors, and ensure `pytest -v` passes before opening a pull request.
