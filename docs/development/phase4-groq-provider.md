# Phase 4 — Groq provider setup

`GroqLLMProvider` is the first real adapter for the provider-neutral contract
in `hs.llm`. The Groq SDK is optional; the retrieval core does not import it
unless the adapter is constructed.

## Install the optional provider dependency (Windows CMD)

```cmd
uv lock
uv sync --extra groq
```

## Configure the API key

For local development, create a repository-root `.env` file (do not commit it):

```dotenv
GROQ_API_KEY=<configure locally in ignored .env>
```

The repository `.gitignore` excludes `.env` and `.env.*` files, while allowing
an example template such as `.env.example`. `uv run` can load the variable
without adding `python-dotenv`; pass `--env-file .env`:

```cmd
uv run --env-file .env -- python -c "import os; print('GROQ_API_KEY loaded:', bool(os.getenv('GROQ_API_KEY')))"
```

`GroqLLMProvider` reads the process environment; it deliberately does not load
files itself. This keeps secret/configuration loading in the application or
runtime layer rather than coupling the provider adapter to dotenv behavior.
Do not put the key in source files, tracked config, test fixtures, or commits.

For a single CMD session without a `.env` file, this also works:

```cmd
set GROQ_API_KEY=YOUR_GROQ_API_KEY
```

## Use the adapter

Choose a model that is currently available to the Groq project/account, then
pass its model ID explicitly. The adapter intentionally has no implicit model
default.

```python
from hs.llm import LLMMessage, LLMRequest
from hs.llm_groq import GroqLLMProvider

provider = GroqLLMProvider(model="openai/gpt-oss-20b")
response = provider.complete(
    LLMRequest(
        messages=(LLMMessage(role="user", content="Explain hybrid search."),),
        temperature=0.0,
```
