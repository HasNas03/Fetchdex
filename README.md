# Fetchdex

Fetchdex searches local `.txt` and `.md` notes through a FastAPI application.

- `GET /search` returns relevant document passages without an LLM.
- `POST /ask` uses retrieved passages to generate a grounded Qwen answer.

## First-time setup

```bash
cd ~/Desktop/Fetchdex
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
ollama pull qwen3:1.7b
```

## Run Fetchdex

Starting from a new terminal:

```bash
cd ~/Desktop/Fetchdex
./run.sh
```

The script starts Ollama when needed and then starts FastAPI. Press `Ctrl+C` to
stop Fetchdex.

API startup automatically indexes the `.txt` and `.md` files in `documents/`.
Restart the API after changing those files.

Open the interactive API page:

<http://127.0.0.1:8000/docs>

## Example requests

Semantic search:

```bash
curl --get "http://127.0.0.1:8000/search" \
  --data-urlencode "query=what is switch in Java" \
  --data-urlencode "chunks=3"
```

Grounded RAG:

```bash
curl -X POST "http://127.0.0.1:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{"question":"what is switch in Java"}'
```

## Tests and evaluation

```bash
python -m unittest discover -s tests -v
python -m evaluation.run retrieval
python -m evaluation.run rag
```
