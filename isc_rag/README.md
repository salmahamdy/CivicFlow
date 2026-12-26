# GAFI ISC Guide 2026: service-aware retrieval for CivicFlow

Answers questions in English, Arabic, Egyptian Arabic or a mix with cited passages from GAFI's Investor Service Center guide.

```
question
  -> query_understanding.py   intent, company type, wanted content, language   (rules; optional Ollama or Groq fallback)
  -> router.py, stage 1       which service?   gafi_service_catalog, 82 services
  -> router.py, stage 2       which chunks?    gafi_isc_guide, 453 chunks, filtered by service and content type
  -> evidence                 ordered text, page citations, company-type conditions, or a question back to the user
```

## Install and build

```bash
unset PYTHONPATH                        # needed if ROS is loaded in this terminal
pip install -r requirements.txt pytest
python index.py build                   # 453 detailed chunks; downloads the embedding model once (about 2.2 GB)
python service_catalog.py               # data/chunks.jsonl -> data/services.jsonl
python service_index.py build           # 82 services
python service_index.py status
```

Storage is `./qdrant_data`, or a server with `QDRANT_URL` / `--url`. On-disk storage allows one program at a time.
`isc_rag` must sit next to CivicFlow's `backend` folder, or set `CIVICFLOW_BACKEND`.

## Ask

```bash
python router.py "What documents are required to establish an LLC?"
python router.py "بكام تأسيس منشأة فردية؟"
python router.py "عايز أفتح شركة"                       # asks which type of company
python router.py "establish an LLC and renew my residence permit"
python router.py "عايز أنهي وجود شركتي قانونيا" --llm groq   # or --llm ollama
```

From Python: `Router(client, Embedder()).retrieve(question)` returns a `RetrievalResult`. Check `status` first:
`answered`, `partially_answered`, `needs_clarification` or `out_of_scope`.

| Variable | Used for | Default |
|---|---|---|
| `EMBED_MODEL` | embeddings; rebuild both indexes after changing it | `intfloat/multilingual-e5-large` |
| `OLLAMA_MODEL`, `OLLAMA_BASE_URL` | `--llm ollama`, local | as in `backend/agent.py` |
| `GROQ_API_KEY`, `GROQ_MODEL` | `--llm groq`; sends the question to Groq | none, `openai/gpt-oss-120b` |

Never commit an API key.

## Test and evaluate

```bash
python -m pytest                                 # logic tests; no model needed
RUN_MODEL_TESTS=1 python -m pytest -k model -s   # real embedding model; rebuilds indexes in memory, takes minutes
RUN_LLM_TESTS=groq python -m pytest test_query_understanding.py -s
python evaluate.py                               # needs both indexes; writes data/eval_report.md and data/eval_results.json
```

`data/eval_queries.jsonl` holds 104 labelled questions. The 66 `dev` questions were used to improve the rules. The 38 `test`
questions were not, so quote their score. Once you fix something because of a `test` miss, move that question to `dev` and add new ones.

## Files

| File | Role |
|---|---|
| `pipeline.py`, `image_text.json`, `flow_order.json` | English PDF to `data/chunks.jsonl` |
| `index.py` | Embedding model, BM25, `gafi_isc_guide` |
| `arabic_text.py` | Correct text from the Arabic PDF, `data/pages_ar.jsonl` (not chunked yet) |
| `service_catalog.py`, `service_aliases.json`, `service_titles_ar.json` | `data/services.jsonl` |
| `service_index.py` | `gafi_service_catalog` |
| `query_understanding.py` | Question to structured query |
| `router.py` | Service choice, chunk retrieval, evidence |
| `evaluate.py`, `data/eval_queries.jsonl` | Comparison with the unfiltered and filtered baselines |

To rebuild the chunks from the PDF: `python pipeline.py guide.pdf --source-url https://...`, then all the build commands above.

## Rules worth knowing
- Scores from RRF order results. They are not confidence. A service is chosen by rules, or when dense and BM25 search agree.
- No service code ever comes from an LLM, and every code is checked against the catalog.
- `legal_structures: ["any"]` means the guide sets no restriction. Filters must match the wanted structure OR "any".
- The fee table on pp. 19-20 is printed under I.B but also serves I.A and I.E.
- A line limited to other company types stays in the text and is flagged in `conditions` (`includes_requested: false`).
- Some pictures in the PDF hide outdated service times under the current text. Never OCR the embedded pictures.
- The English guide is a translation; the Arabic text prevails. The Arabic PDF at hand is older (May 2026).
- `source_url` is GAFI's site, not the PDF's own address, until you pass `--source-url`.

## Known limits
- Unusual wording ("a liaison office", "the girl who helps at home") can lead to a follow-up question or a wrong service.
- Arabic typed in Latin letters is not supported.
- The caller must combine the user's reply to a follow-up question with the original question.
- A new edition of the guide needs the page-specific rules in `pipeline.py`, the Arabic titles and the routing table reviewed.
