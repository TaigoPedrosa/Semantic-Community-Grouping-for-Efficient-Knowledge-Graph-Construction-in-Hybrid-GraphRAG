# Semantic Community Grouping for Efficient Knowledge Graph Construction in Hybrid GraphRAG

This repository contains the paper and reproducible experiment code for **Semantic Community Grouping**, an efficient hybrid GraphRAG *construction* pipeline. Traditional GraphRAG approaches suffer from structural fragmentation by extracting entities from chunks in isolation. In contrast, our pipeline repurposes the chunk embeddings (already required by a flat vector index) to group semantically similar chunks into extraction batches *prior* to processing. This multi document context allows a single LLM call to merge recurring entities and establish explicit cross document connections, yielding a richer and more cohesive subgraph.

Key features and empirical findings of the pipeline include:

* **Structure Aware Segmentation:** Employs a fallback segmentation strategy that leverages heading structures to roll up related blocks. For unstructured web pages, it inherently isolates repetitive boilerplate into noise communities without discarding data.
* **Coverage is Governed by Window Size:** Our experiments demonstrate that the volume of extracted entities is primarily determined by the size of the extraction window, driven by LLM output saturation, rather than by prompt engineering or clustering methods.
* **End Task Evaluation Over Graph Metrics:** Because raw entity counts and connectivity metrics are artifacts of window size, they are poor proxies for graph quality. We evaluate knowledge graphs strictly on their downstream question answering capabilities.
* **Efficiency and Scalability:** The pipeline requires only a single generation call per community and outputs simple (head, relation, tail) triples, drastically reducing token overhead. Its map reduce architecture scales seamlessly across distributed systems like Apache Spark.

Evaluated on the **WildGraphBench** dataset, which features noisy, heterogeneous reference pages, the method ranks **3rd among all reported state of the art systems** by average end task score. Notably, it achieves this by focusing strictly on the *construction* phase, outperforming dedicated GraphRAG systems that employ complex retrieval engineering.

See the compiled manuscript in [`paper.pdf`](paper.pdf) for the full methodology, results, and discussion.
## Repository layout

```
.
├── paper.pdf                 # compiled manuscript
├── paper/                    # LaTeX source (main.tex, references.bib, figures/, SBC template)
├── src/
│   ├── scg/                  # the installable package
│   │   ├── engine/           # KG-construction engine: chunking, clustering, extraction, eval
│   │   └── spark/            # the Spark DAG that orchestrates the engine at scale
│   └── llm_proxy/            # FastAPI caching + audit proxy for all LLM calls
├── scripts/                  # run_local.sh, submit_cluster.sh.example, score.py
├── tests/                    # unit tests + an end-to-end smoke test
├── examples/sample_corpus/   # tiny 2-topic corpus for a self-contained demo
├── .env.example              # single project-wide configuration (copy to .env)
└── pyproject.toml            # src-layout packaging (uv)
```

## Build the paper

The manuscript uses the SBC template bundled in `paper/`. Build with a standard TeX toolchain
(no `latexmk` required):

```bash
cd paper
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Run the pipeline

### Quick start (zero-config demo)

Provide your OpenAI key — either inline or in a project `.env` — then run the script with no args:

```bash
# option A — inline
OPENAI_API_KEY=sk-... ./scripts/run_local.sh

# option B — project .env
cp .env.example .env      # set OPENAI_API_KEY, then:
./scripts/run_local.sh
```

With no arguments, `run_local.sh` installs dependencies (`uv sync`), starts the LLM proxy if it
isn't already running, and runs the bundled example corpus (`examples/sample_corpus` → `runs/demo`).
The proxy caches every LLM call (extraction, embeddings, QA, the scoring judge) in SQLite and audits
token cost, so re-runs are free and reproducible.

### Run your own corpus

```bash
./scripts/run_local.sh --corpus /path/to/corpus_root --out /path/to/output
```

A `corpus_root` must contain `corpus/<domain>/<topic>/reference_pages/*.txt` (markdown documents)
and `QA/<domain>/questions.jsonl` (question/answer pairs). Outputs are written per stage as Parquet,
with final `predictions/` and `gold/` JSONL. Pass `--overwrite` to recompute stages that already
have a `_SUCCESS` marker.

### Manual proxy control

`run_local.sh` starts the proxy for you, but you can manage it directly:

```bash
cd src/llm_proxy && docker compose up -d --build
curl -s localhost:8080/health
```

To reuse an existing cache, point `PROXY_DATA_DIR` (in `.env`) at a previous run's `data/` directory
— see [`src/llm_proxy/README.md`](src/llm_proxy/README.md).

### Score (WildGraphBench judge)

```bash
uv run python scripts/score.py --gold runs/demo/gold --pred runs/demo/predictions --outdir runs/demo/scores
```

Scoring shells out to WildGraphBench's own `tools/eval.py`, so it requires a WildGraphBench checkout
(set `WGB_DIR`, default `benchmark/wildgraphbench/repo`):

```bash
git clone https://github.com/BstWPY/WildGraphBench benchmark/wildgraphbench/repo
```

Dataset: [`Bstwpy/WildGraphBench`](https://huggingface.co/datasets/Bstwpy/WildGraphBench) ·
Repo: [`github.com/BstWPY/WildGraphBench`](https://github.com/BstWPY/WildGraphBench)

## How the pipeline maps to the engine

The method: chunks are embedded → clustered into token-bounded semantic communities → a per-community
LLM call extracts entities/relationships/triples from all members in bulk → the merged graph is
indexed for hybrid (graph + flat) retrieval.

| Spark stage (`scg.spark.stages`) | Engine (`scg.engine`) |
|---|---|
| `chunk` | `markdown_blocks.{markdown_to_chunks, bound_chunks}` |
| `embed` | `clustering.embed.embed_chunks` |
| `ontology` | `extraction.induce_schema` |
| `cluster` | `clustering.community.cluster_chunks` + `clustering.segment.segment_to_token_range` |
| `extract` | `eval.wildgraph.construct.extract_community` |
| `merge` | `extraction.structured._merge_{entities,relationships,triples}` |
| `index` | `clustering.embed.embed_chunks` (entity/chunk indexing) |
| `qa` | `eval.retrieve._top_k` + `eval.generate.answer` |
| `export` | `eval.wildgraph.predict.{write_predictions, write_gold}` |

Each stage writes a `_SUCCESS` marker and its Parquet output under `{out_root}/{stage}/`, so the
pipeline is idempotent and resumable.

## Defaults

| Parameter | Default | Notes |
|---|---|---|
| Extraction model | `gpt-4o-mini` | ontology induction + community extraction |
| Embedding model | `text-embedding-3-small` | chunk + entity indexing |
| QA answer model | `gpt-4o-mini` | answer generation |
| Judge model | `gpt-5-mini` | WildGraphBench scoring |
| Max community tokens | 5000 | upper bound on community size for extraction |
| Top-k (fact / summary) | 5 / 10 | retrieved contexts per question type |

All parameters live in `SparkPipelineConfig` ([`src/scg/spark/config.py`](src/scg/spark/config.py)).

## Cluster deployment

See [`scripts/submit_cluster.sh.example`](scripts/submit_cluster.sh.example) for a documented
`spark-submit` template (venv-pack + a zip of the `scg` package; all executors must reach the proxy).

## Tests

```bash
uv run pytest -q
```

16 tests cover every stage plus an end-to-end smoke test that runs the full DAG on a tiny two-topic
corpus using stub LLM/embedding functions (no API calls).

## Citation

```bibtex
@misc{pedrosa2026scg,
  title  = {Semantic Community Grouping for Efficient Knowledge Graph Construction in Hybrid GraphRAG},
  author = {Pedrosa, Ta{\'\i}go {\'I}talo de Moraes},
  year   = {2026},
  note   = {Universidade Federal de Alagoas (UFAL)}
}
```
