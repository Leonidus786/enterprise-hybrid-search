# Enterprise Hybrid Search

A reproducible Python retrieval-engineering project that combines **BM25 keyword search**, **dense semantic retrieval**, and **Reciprocal Rank Fusion (RRF)**, with an optional **Cross-Encoder reranking** stage.

The project focuses on making retrieval behavior measurable and inspectable: deterministic document and chunk identities, model-revision provenance, persistent index snapshots, per-query ranking traces, ranking metrics, latency measurements, and regression tests.

> **Project scope:** A locally tested retrieval, persistent-index, grounded RAG and authenticated FastAPI engineering prototype. The RAG core is implemented and tested in controlled scenarios; full quality acceptance remains open. This is not a hosted enterprise search product or a production platform.

<p align="center">
  <img src="assets/enterprise-hybrid-search-social-card.png" alt="Enterprise Hybrid Search: BM25 and dense retrieval combined with RRF and optional Cross-Encoder reranking" width="100%" />
</p>

## Project status

**Latest API engineering verification: 13 December 2026**

> **Phase 4 engineering checkpoint:** Grounded RAG is implemented and tested in controlled scenarios. Scientific acceptance remains blocked: the historical citation gold-match precision is 58.74% against a 70% target; independent human faithfulness is unmeasured. No experimental evidence model has been promoted. Not deployed.

| Area                  | Current status                                                                                                                                                                                                                                                                                                            |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Retrieval             | BM25 sparse retrieval, exact Dense cosine search, RRF fusion, and optional Cross-Encoder reranking are implemented.                                                                                                                                                                                                       |
| Ingestion             | JSONL document loading, optional source/title/metadata fields, revision-aware embedding caching, deterministic document/chunk identities, and duplicate document-ID validation are implemented.                                                                                                                           |
| Persistent indexing   | Immutable versioned snapshots use `documents.jsonl`, `chunks.jsonl`, `vectors.npy`, a validated manifest, and artifact checksums.                                                                                                                                                                                         |
| Snapshot lifecycle    | Snapshot loading, persisted DenseIndex initialization, HybridPipeline reconstruction, atomic activation, and explicit rollback are implemented and tested.                                                                                                                                                                |
| Full rebuild          | Deterministic full-corpus rebuild sorts documents by `doc_id`, regenerates chunks, and activates only after snapshot validation.                                                                                                                                                                                          |
| Incremental lifecycle | Insert, update, and delete APIs are implemented. Insert/update embed only affected document chunks; unaffected vectors are reused.                                                                                                                                                                                        |
| Idempotency           | Rebuild/insert/update/delete request fingerprints are stored in operation-aware manifest schema v2. Exact active retries, conflicting requests, and inactive-version protection are tested.                                                                                                                               |
| Failure recovery      | Failure-path tests cover embedding/build, artifact-write, version-promotion, pointer-replacement, invalid staged snapshot, corrupt-active rollback, and orphan-staging isolation. Automatic crash recovery and orphan cleanup are not implemented. Immutable versions are retained; automatic pruning is not implemented. |
| Evaluation            | Document- and chunk-level evaluation, per-query traces, provenance, statistical comparison, and latency tooling are implemented.                                                                                                                                                                                          |
| Tests | 1,396 tests passed in 35.44s in the latest recorded locked Windows API/core regression (13 December 2026). The historical Phase 4 core run recorded 1,262 tests in 19.73s. Local research suite: 299 passed in 17.97s on 7 December 2026 with `jsonschema==4.25.1`; research-only scripts and private artifacts are not part of this checkpoint. |
| Grounded RAG | Provider-neutral orchestration, evidence selection, token budgeting, validated citations, abstention, Groq/Gemini failover, and bounded transport recovery implemented and tested. |
| Product surface | FastAPI endpoints and opt-in single-key authentication are implemented and tested locally; hosted deployment, multi-tenant access control and interviewer-facing demo remain unimplemented. |

### Latest test evidence

The local research suite recorded 299 passing tests on 7 December 2026. These tests belong to the separate local experimental workspace, not the public checkpoint. The historical Phase 4 core regression recorded 1,262 passing tests in 19.73s. The latest combined API/core regression recorded 1,396 passing tests in 35.44s (`uv run --locked --extra api --extra dev pytest -q`), with one Starlette/httpx deprecation warning. The following older results are retained for provenance.

On 3 December 2026, the local Windows core suite (`uv run python -m pytest tests -q`) passed 1,262 cases in 13.59s. The integrated Phase 4 suite passed 45 cases across 22 test functions and six controlled requirements; these overlap the core suite. The standalone experimental suite initially passed 22 of 23 cases; one failed because the optional `jsonschema` dependency was missing. With the explicit `jsonschema==4.25.1` overlay, the failing test passed and the complete standalone suite passed all 23 cases in 0.45s. The initial failure report was retained; core source, `pyproject.toml`, and `uv.lock` hashes were unchanged.

Historical Phase 1 test evidence follows.

The following local Windows regression gates were recorded; dates are shown per run:

| Regression gate                    | Result                   |
| ---------------------------------- | ------------------------ |
| Activation test module             | 21 passed in 2.17s (10 Nov 2026) |
| Phase 1 indexing suite (10 modules) | 175 passed in 5.67s (11 Nov 2026) |
| Full project suite                 | **579 passed in 9.58s** |

These suites overlap; their test counts must not be added together. `git diff --check` completed without whitespace errors on tracked diffs. The untracked lifecycle integration test was separately syntax-checked and checked for trailing whitespace.

These regression results are local, not evidence of external CI, clean-clone installation, deployment or production readiness. A separate limited authenticated BM25 localhost burst/profile experiment is described under Phase 5.

**Acceptance status:** Phase 5.1–5.15 have local regression and scoped integrated HTTP smoke evidence; no deployment or production-scale load acceptance is claimed. Phase 1 closure criteria passed on 11 November 2026; the closure commit records the formal freeze. Deferred ingestion items are explicitly documented below.

## What the project includes

- **BM25 sparse retrieval:** Token-based retrieval with Lucene-style inverse document frequency, term-frequency saturation, and document-length normalisation.
- **Dense retrieval:** Exact cosine-similarity search using NumPy and injected embedding functions.
- **Hybrid retrieval:** Reciprocal Rank Fusion combines sparse and dense rank positions without directly adding scores from different scales.
- **Optional reranking:** A Sentence Transformers Cross-Encoder can rescore a bounded candidate pool.
- **Chunking:** Word-window chunking with configurable size and overlap, plus a no-chunk/whole-document mode.
- **Metadata-aware ingestion:** JSONL documents with required document IDs and text, plus optional source, title, and metadata fields.
- **Deterministic identity:** SHA-256 document and chunk revision identities, including supported document metadata, with explicit duplicate document-ID rejection.
- **Embedding cache:** Persistent per-text NumPy vectors with revision-aware cache identity, configuration-aware isolation, corruption checks, and atomic file replacement.
- **Persistent searchable index:** Immutable versioned snapshots containing document records, chunk records, normalized dense vectors, and a versioned manifest.
- **Index integrity:** Artifact checksums, strict manifest validation, embedding identity checks, vector validation, and corpus fingerprints.
- **Atomic activation:** Validated snapshots are promoted to immutable versions and published through an atomic `CURRENT.json` pointer. Explicit rollback to retained versions is supported.
- **Deterministic rebuild:** Full-corpus rebuild API with canonical document ordering and regenerated chunks and vectors.
- **Incremental mutations:** Insert, update, and delete create new immutable snapshots. Insert/update embed only affected document chunks; vectors for unchanged chunks are reused.
- **Idempotent mutations:** Canonical request fingerprints distinguish exact retries from conflicts and prevent an inactive immutable version from being silently reactivated.
- **Evaluation:** Precision@K, Recall@K, MRR, nDCG@K, candidate recall, per-query traces, and latency reporting.
- **Provenance:** Corpus/query fingerprints, model revision metadata, runtime information, and Git state in saved evaluation artifacts.
- **Grounded RAG:** Provider-neutral generation, evidence ordering, context-budget enforcement, citation membership checks, typed abstentions, prompt profiles, provider routing and bounded per-operation recovery.
- **RAG evaluation:** Resumable SciFact evaluation, evidence lineage, claim and citation metrics, blinded human-review preparation and repeatability measurement.
- **Tests:** Unit, edge-case, regression, schema, persistence, mutation, and integration tests.

## Retrieval flow

```text
                         JSONL corpus
                              |
                              v
                         Text chunking
                              |
                 +------------+------------+
                 |                         |
                 v                         v
            BM25 sparse              Dense cosine
             retrieval                retrieval
                 |                         |
                 +------------+------------+
                              |
                              v
                         RRF rank fusion
                              |
                              v
                  Optional Cross-Encoder
                        reranking
                              |
                              v
                        Ranked results
                              |
                              v
                Evaluation and per-query traces
```

The Cross-Encoder is an optional ranking stage. The recorded SciFact experiments did **not** establish a ranking-metric improvement over Hybrid retrieval, while CPU inference added substantial latency. Run it deliberately and measure it on the target corpus and hardware before adopting it.

## Persistent index architecture

The persistent index uses immutable, versioned snapshots.

```text
index_root/
├── CURRENT.json
├── staging/
└── versions/
    └── <index_id>/
        ├── manifest.json
        ├── documents.jsonl
        ├── chunks.jsonl
        └── vectors.npy
```

- `documents.jsonl` stores validated source documents and their supported metadata.
- `chunks.jsonl` stores deterministic chunk records and revision identities.
- `vectors.npy` stores the normalized `float32` embedding matrix, aligned by chunk order.
- `manifest.json` records corpus fingerprints, embedding identity, chunking configuration, sparse configuration, vector dimensions, and artifact checksums. Operation-aware snapshots also record the operation type and request fingerprint.
- `CURRENT.json` identifies the active immutable snapshot and records previous-version information used by rollback.

The loader validates the manifest, artifact checksums, record counts, corpus identity, chunk consistency, and vector matrix before exposing a snapshot.

A persisted `HybridPipeline` reconstructs BM25 from stored chunks and initializes DenseIndex from precomputed vectors. Loading an existing snapshot does not require re-embedding its documents.

### Manifest compatibility and idempotency

- Generic and legacy snapshots using manifest **schema v1** remain readable.
- Mutation snapshots use manifest **schema v2** and include strict operation metadata.
- The operation metadata contains the operation name (`rebuild`, `insert`, `update`, or `delete`) and a SHA-256 request fingerprint.
- Request fingerprints are computed from canonical JSON. `created_at_utc` is snapshot metadata and is not part of request identity.
- An exact retry returns the existing snapshot only while that version remains active.
- A different request using the same active version ID raises an idempotency conflict.
- An existing inactive version is not reactivated by an operation retry; it remains immutable and raises `FileExistsError`.
- The operation metadata is covered by the manifest checksum referenced by `CURRENT.json`.

### Lifecycle operations

| Operation | Expected behavior                                                                                                                                                                           |
| --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Rebuild   | Sort the input corpus deterministically, regenerate chunks and vectors, and activate a new immutable snapshot. An exact active retry returns the existing snapshot without embedding again. |
| Insert    | Embed only the inserted document's chunks and reuse existing vectors. An exact active retry does not embed again.                                                                           |
| Update    | Replace one document revision, embed its new chunks, and reuse vectors for unchanged documents. An exact active retry does not embed again.                                                 |
| Delete    | Remove the selected document and its vector rows while preserving unaffected vectors. An exact active retry returns the existing snapshot without reactivation.                             |

The mutation APIs create new immutable versions rather than overwriting existing snapshots. Activation currently assumes a **single writer**. Cross-process writer locking is not implemented; callers must serialize concurrent writers.

## Quick start

### Requirements

- Python 3.12.10 was used for the recorded Windows test environment. Consult `pyproject.toml` for the declared supported range; other interpreter versions are not independently validated by these results.
- [`uv`](https://docs.astral.sh/uv/).
- Optional model dependencies and sufficient RAM/disk space for Sentence Transformers models.

### 1. Install development dependencies

```cmd
uv sync --extra dev
```

For real embedding and Cross-Encoder evaluation, install the model extra too:

```cmd
uv sync --extra models --extra dev
```

For the Phase 4 provider adapters, RAG token counter, model dependencies and development tests, use the declared extras together:

```cmd
uv sync --locked --extra dev --extra models --extra groq --extra gemini --extra rag
```

### 2. Run the test suite

```cmd
uv run --locked --extra api --extra dev pytest -q
```

Latest recorded local Windows API/core result (13 December 2026): `1396 passed, 1 warning in 35.44s`.

Historical recorded local core result (3 December 2026):

```text
1262 passed in 13.59s
```

The experimental research suite is maintained separately in the local research workspace. Its 299-test result is not a claim that those tests are included in this public checkpoint. The historical experimental suite used an explicit `jsonschema==4.25.1` overlay; the core dependency contract is unchanged by that overlay.

Test counts and runtime can change as the repository evolves and depend on the local environment. This result is not a substitute for running the suite on the exact checkout being evaluated.

### 3. Run an offline smoke test

```cmd
uv run python scripts/run_eval.py --fake
```

The fake embedding and scoring functions allow the retrieval and evaluation flow to run without downloading models. Fake-model metrics are **smoke-test output only**: do not use them as evidence of retrieval quality or as a comparison between real retrieval models.

### 4. Run a real-model evaluation

```cmd
uv run python scripts/run_eval.py
```

The first run may download the configured models. The historical evaluation CLI supported all four strategies (`bm25`, `dense`, `hybrid`, and `hybrid_rerank`); explicitly select the strategies you want to evaluate. To exclude the reranked strategy from the evaluation, pass an explicit strategy list such as:

```cmd
uv run python scripts/run_eval.py --strategies bm25 dense hybrid
```

The earlier retrieval runner documentation identified eager Cross-Encoder initialization as a refinement item. Phase 2 introduced lazy loading and default-OFF reranking; explicitly select strategies for benchmark comparisons and verify the actual CLI defaults on the checkout being evaluated.

The recorded model revisions are:

| Component     | Model                                  | Pinned revision in the recorded SciFact run |
| ------------- | -------------------------------------- | ------------------------------------------- |
| Embeddings    | `BAAI/bge-small-en-v1.5`               | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`  |
| Cross-Encoder | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `233902d25c440f23af6f7d6e94d2946bac0bee0a`  |

The CLI supports explicit model revisions. See the pinned evaluation command below for a reproducible command shape.

## Input data format

The current corpus loader reads JSONL. Each line represents one document. The required fields are `doc_id` and `text`; `source`, `title`, and `metadata` are optional.

```json
{
  "doc_id": "example_doc",
  "text": "Text to index goes here.",
  "source": "internal-handbook",
  "title": "Example document",
  "metadata": {
    "department": "engineering"
  }
}
```

The query file is a JSON array. Each query has an ID, query text, and relevant document IDs:

```json
[
  {
    "id": "q1",
    "query": "How do I find the relevant passage?",
    "relevant": ["example_doc"]
  }
]
```

For document-level evaluation, `relevant` contains parent document IDs. For chunk-level evaluation, use the chunk-ID space expected by the chunk-level protocol. The bundled `data/sample/` corpus and labels are a small starter dataset, not a representative enterprise benchmark.

## Useful evaluation commands

### Offline smoke test

```cmd
uv run python scripts/run_eval.py --fake
```

### Compare retrieval without reranking

```cmd
uv run python scripts/run_eval.py --strategies bm25 dense hybrid
```

### Explicitly evaluate Hybrid retrieval and reranking

```cmd
uv run python scripts/run_eval.py --strategies hybrid hybrid_rerank --candidate-k 10
```

### Evaluate chunk IDs instead of parent document IDs

```cmd
uv run python scripts/run_eval.py --level chunk
```

### Evaluate each document as one searchable item

```cmd
uv run python scripts/run_eval.py --no-chunk --level doc
```

### Pin model revisions and save a result artifact

```cmd
uv run python scripts/run_eval.py --corpus data/scifact_test/corpus.jsonl --queries data/scifact_test/queries.json --k 10 --retrieval-k 100 --candidate-k 50 --level doc --no-chunk --embedding-revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a --reranker-revision 233902d25c440f23af6f7d6e94d2946bac0bee0a --output results/scifact_doclevel_pinned_v2.json
```

The line-continuation character `^` is for Windows CMD. On shells that use a different continuation syntax, put the command on one line or adjust the separators.

### Cross-Encoder inference options

The evaluation CLI supports the following Cross-Encoder settings. The options affect reranking when `hybrid_rerank` is evaluated:

| Option                  | Purpose                                            | Current default        |
| ----------------------- | -------------------------------------------------- | ---------------------- |
| `--reranker-batch-size` | Number of query/document pairs per inference batch | `8`                    |
| `--reranker-device`     | Explicit inference device, such as `cpu` or `cuda` | Automatic (`None`)     |
| `--reranker-max-length` | Override the model's maximum input length          | Model setting (`None`) |

Example for a CPU run:

```cmd
uv run python scripts/run_eval.py --strategies hybrid hybrid_rerank --candidate-k 10 --reranker-batch-size 8 --reranker-device cpu
```

Batch size 8 is a **provisional, exploratory CPU-oriented default**, not a universal optimum. The profiling sample was small and showed timing variability. Re-profile on the hardware and workload that matter before selecting deployment settings.

### Latency benchmark tooling

The repository includes a dedicated latency runner and an exploratory Cross-Encoder batch-size profiler:

```cmd
uv run python scripts/run_latency.py --help
uv run python scripts/profile_reranker_batch_sizes.py --help
```

Check the script help for the current arguments and defaults before running a benchmark. Keep model loading, warm-up, cache behavior, query selection, trial count, hardware, and strategy ordering explicit in any reported latency result.

## Evaluation methodology

The evaluator supports document-level and chunk-level ranking protocols. It can save aggregate metrics together with per-query traces, input fingerprints, model metadata, runtime details, and the Git state observed during the run.

Metrics used in the project include:

- **Precision@K:** Fraction of the top-K results that are relevant.
- **Recall@K:** Fraction of relevant items retrieved in the top K.
- **MRR:** Mean reciprocal rank of the first relevant result, averaged over queries.
- **nDCG@K:** Ranking quality with position-sensitive gain; graded labels can be used where available.
- **Candidate Recall:** Fraction of relevant items present in the candidate pool passed to later stages.
- **Latency percentiles:** P50/P95/P99 where the benchmark protocol records them.

Document-level and chunk-level results are different evaluation protocols. Do not combine their metrics or confidence intervals in one comparison. A small query set is useful for debugging, but it is not a substitute for a representative held-out evaluation set.

## Recorded benchmark: SciFact document-level retrieval

The recorded pinned-model evaluation used the BEIR SciFact test split:

<details>
<summary>Benchmark scope and model configuration</summary>

- Dataset: BEIR SciFact test split.
- Evaluated queries: 300 / 300.
- Corpus: 5,183 unique documents and 5,183 searchable items.
- Evaluation level: document.
- Chunking: disabled (one searchable item per document).
- `k=10`, `retrieval_k=100`, `candidate_k=50`.
- Embedding model: `BAAI/bge-small-en-v1.5`, revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`.
- Cross-Encoder: `cross-encoder/ms-marco-MiniLM-L-6-v2`, revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`.
- Model revisions were verified against the loaded model/local cached snapshot in the recorded run.
- Embedding cache: disabled for this canonical evaluation.

</details>

| Strategy                   | Precision@10 | Recall@10 | Recall@100 | Candidate Recall@50 | MRR@10 | nDCG@10 |
| -------------------------- | -----------: | --------: | ---------: | ------------------: | -----: | ------: |
| BM25                       |       0.0867 |    0.7816 |     0.8859 |              0.8704 | 0.6340 |  0.6646 |
| Dense                      |       0.0937 |    0.8296 |     0.9433 |              0.9283 | 0.6725 |  0.7057 |
| Hybrid (BM25 + Dense, RRF) |       0.0933 |    0.8331 |     0.9617 |              0.9406 | 0.6765 |  0.7103 |
| Hybrid + Cross-Encoder     |       0.0920 |    0.8211 |     0.9617 |              0.9406 | 0.6568 |  0.6901 |

### Interpretation

- Hybrid retrieval had the highest displayed Recall@10, Recall@100, Candidate Recall@50, MRR@10, and nDCG@10 among these four recorded rows. The paired-bootstrap analysis conducted for this experiment did **not** establish the Dense-versus-Hybrid differences as statistically significant.
- In this run, the Cross-Encoder row was lower than Hybrid on Precision@10, Recall@10, MRR@10, and nDCG@10. It did not demonstrate a ranking-quality improvement on this dataset/configuration.
- These measurements describe one pinned SciFact evaluation. They do not establish performance on private enterprise documents, other domains, multilingual/Hinglish queries, concurrent workloads, or larger corpora.
- The evaluation latency fields in this result artifact are not the dedicated repeated-latency benchmark reported below and should not be presented as production latency.

## Dedicated repeated latency benchmark

A separate latency run used 30 distinct SciFact queries, five measured trials per strategy (150 samples per strategy), and 10 warm-up queries excluded from the measured samples. Model loading was outside the timed samples. Query embedding cache was disabled, document embedding cache was enabled, and strategy order rotated. The recorded environment was CPU-only (8 logical CPU cores, 4 PyTorch threads; CUDA unavailable).

| Strategy               | Total latency P50 (ms) |  P95 (ms) |  P99 (ms) |
| ---------------------- | ---------------------: | --------: | --------: |
| BM25                   |                  60.67 |    123.02 |    179.31 |
| Dense                  |                 130.22 |    314.60 |    471.96 |
| Hybrid                 |                 188.75 |    417.10 |    518.09 |
| Hybrid + Cross-Encoder |               8,845.14 | 12,718.23 | 15,545.64 |

For the recorded reranking run, the Cross-Encoder component itself had P50 latency of approximately **8,667.56 ms** and P95 of approximately **12,446.21 ms**. On this CPU environment, the hybrid-plus-reranker total P50 was about **46.9 times** the Hybrid P50. This is a measurement of the specific benchmark setup, not a universal multiplier or a production service SLA.

## Reranker candidate-depth and batch-size experiments

The candidate-depth diagnostic compares `candidate_k` values of 10, 20, and 50 on the first 30 of 300 SciFact queries. Each setting used one evaluation pass per query and strategy. Candidate recall increased as the pool grew, but the reranker did not improve the displayed ranking metrics and its CPU cost increased substantially with candidate depth.

| Candidate K | Hybrid Candidate Recall@K | Reranked MRR@10 | Reranked nDCG@10 | Reranker component P50 (ms) |
| ----------: | ------------------------: | --------------: | ---------------: | --------------------------: |
|          10 |                     0.843 |           0.679 |            0.721 |                    1,166.90 |
|          20 |                     0.893 |           0.681 |            0.723 |                    2,576.71 |
|          50 |                     0.967 |           0.675 |            0.711 |                    7,279.13 |

These are exploratory 30-query, single-pass comparisons—not repeated latency percentiles and not a final statistical claim. The full diagnostic, including the paired Hybrid comparison and end-to-end timings, is in [`docs/RERANKER_CANDIDATE_DEPTH_DIAGNOSTIC.md`](docs/RERANKER_CANDIDATE_DEPTH_DIAGNOSTIC.md).

A later 30-query `candidate_k=10`, batch-size-8 evaluation recorded Hybrid P50 of **29.75 ms** and Hybrid+Rerank P50 of **918.51 ms**. Ranking values were unchanged from the earlier candidate-K=10 run (reranked MRR@10 `0.679`, nDCG@10 `0.721`). This was a single evaluation pass, not the dedicated repeated-latency protocol; it should not be used to claim a validated speed-up over the earlier run.

### Current reranker decision

Keep Cross-Encoder reranking available as an **optional experiment**, and compare it with the Hybrid baseline on the target dataset before using it. The current evidence does not justify treating it as a default quality improvement. Small profiling runs are insufficient to select a universally optimal batch size.

## Design decisions and trade-offs

- **Why RRF?** BM25 scores and cosine similarities are on different scales. RRF combines rank positions without requiring score calibration.
- **Why exact cosine search?** It is simple to inspect and test. Exact matrix search scans the stored vectors; very large corpora may require an ANN index after workload-specific evaluation.
- **Why inject model functions?** Retrieval tests can run offline with deterministic functions, and model implementations can be replaced without rewriting ranking logic.
- **Why separate document and chunk evaluation?** Multiple chunks from one parent document can crowd other documents out. Document-level evaluation deduplicates to parent IDs; chunk-level evaluation measures chunk rankings.
- **Why keep reranking optional?** The recorded SciFact runs did not show a ranking gain, while CPU inference introduced significant additional latency.
- **Why immutable snapshots?** A new version can be built and validated before the active pointer changes. Failed builds should not expose incomplete snapshot contents as the active index.
- **Why preserve precomputed vectors?** Insert/update/delete should not re-embed unchanged documents, and re-normalizing already-validated rows can introduce unnecessary floating-point changes.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/DECISIONS.md`](docs/DECISIONS.md) for implementation details and engineering trade-offs.

## Current limitations

- The current document loader supports JSONL documents with `doc_id` and `text`, plus optional `source`, `title`, and `metadata`. A standalone TXT/PDF loader or upload workflow is not implemented.
- Chunking supports configurable word-window chunks and whole-document mode. Token-aware or character-bounded chunking has not been implemented. `max_text_chars` limits source-document input length; it does not impose a per-chunk character limit. The document schema has no typed timestamp fields; manifest `created_at_utc` records index-snapshot creation time.
- Failure-injection tests cover handled build/activation failures and orphan-staging isolation. They do not establish automatic process-crash recovery or orphan cleanup. All immutable versions are currently retained; automatic pruning and configurable retention are not implemented.
- Activation uses a documented single-writer assumption; cross-process locking is not provided.
- Use an explicit strategy list for controlled retrieval comparisons. The earlier eager-loading limitation was addressed in Phase 2; the recorded CPU reranking costs remain workload-specific.
- The Cross-Encoder has not demonstrated a ranking-quality improvement over Hybrid in the recorded SciFact experiments. Its CPU inference cost is substantial; treat it as an optional experiment.
- The hosted search API, authentication, tenant isolation, source-level ACL enforcement, monitoring, and complete interviewer-facing demo are not implemented.
- Grounded RAG quality acceptance remains incomplete: historical citation gold-match precision is 58.74% versus the 70% target; independent human faithfulness is unmeasured. Structural citation validity is not semantic entailment. Controlled injection tests do not establish universal live-model resistance.
- Exact dense retrieval scans the stored vectors. Large-corpus scalability, production concurrency, and service-level latency have not been validated.
- The SciFact benchmark uses English scientific text and is not representative of every enterprise retrieval domain.
- No `LICENSE` file was confirmed in the supplied project documentation. Verify the repository before public release; until a license is selected and added, do not assume the project grants permission to reuse or redistribute the code.

## Roadmap

The roadmap is ordered to finish and freeze the local retrieval/index lifecycle before adding product infrastructure.

### Phase 1 — Close persistent indexing

1. **Step 5.6: failure recovery and immutable-version safety — accepted.** Tests cover embedding/build failure, artifact-write failure, version-promotion failure, pointer-replacement failure, invalid staged snapshots, rollback from a corrupt active snapshot, and orphan-staging isolation. Immutable versions are retained; automatic pruning, automatic crash recovery, and orphan cleanup are not implemented.
2. **Step 5.7: complete lifecycle regression — accepted.** The integration test covers rebuild → insert → update → delete → fresh-process reload → search, including corpus integrity, vector-row alignment, affected-only embedding, unchanged-vector preservation, updated revisions, deleted-document exclusion, and immutable prior snapshots.
3. **Final Phase 1 freeze review — complete (11 November 2026).** DenseIndex/query-vector compatibility, lifecycle integration, tracked source state, README evidence, and workspace state were reviewed. The full project suite passed with 579 tests in 9.58s. The closure commit records the formal Phase 1 freeze.
4. **Ingestion backlog — disposition recorded.** Already implemented and tested: malformed JSONL and field validation, duplicate document-ID rejection, empty-corpus handling, and basic `source`/`title`/`metadata` propagation into revision identity. Deferred: standalone TXT/PDF loading or upload, typed document timestamp fields, and character-bounded or tokenizer-aware chunking. The manifest `created_at_utc` is an index-snapshot timestamp, not a document timestamp. Define the document timestamp contract before adding schema fields.

### Phase 2 — Retrieval refinement

- Verify Cross-Encoder default-OFF behavior and lazy model loading.
- Persist or expose pre-rerank and post-rerank result IDs for traceability.
- Compare candidate depths such as K=10, 20, and 50 on a suitable evaluation set.
- Verify deterministic tie-breaking, duplicate handling, and source provenance.
- Freeze model revisions and retrieval configuration with evidence-backed defaults.

### Phase 3 — Evaluation and benchmarking

- Investigate the top 10–20 retrieval failures.
- Report query-embedding, BM25, Dense, RRF, reranking, and total stage latency separately.
- Verify metric definitions and implementations, including MRR@K, MAP@K, and HitRate@K if those metrics are adopted.
- Record hardware/software provenance and ensure model loading is outside steady-state timing.
- Create an independent untouched evaluation set with 100+ diverse, human-reviewed domain queries.
- Preserve raw results, per-query traces, dataset fingerprints, and model/configuration revisions.

### Phase 4 — Grounded RAG

**Implemented and tested; controlled engineering acceptance passed. Overall quality acceptance remains open.**

- Provider-neutral LLM contracts and fake provider; Groq and Gemini adapters, failover and bounded transport recovery.
- Evidence-aware context selection, ordering, explicit token budgets, citation validation and typed abstention.
- Versioned prompts with `legacy-v1` as default; retrieved content is untrusted input.
- Resumable SciFact evaluation, provenance validation and blinded human-review workflow.

#### Phase 4 evaluation evidence

The historical SciFact development benchmark completed 300 of 300 claims. The frozen run used hybrid retrieval (K=10, candidate K=50), BGE-small-en-v1.5 embeddings, Groq `openai/gpt-oss-20b` and Gemini `gemini-3.5-flash-lite` failover. These metrics describe that recorded run, not a fresh full benchmark of the current implementation.

| Acceptance gate | Target | Observed | Status |
| --- | ---: | ---: | --- |
| Completion | 100% | 100% | PASS |
| Strict verdict accuracy | 70% | 81.67% (245/300) | PASS |
| Macro F1 | 60% | 80.83% | PASS |
| Citation gold-match precision | 70% | 58.74% (131/223) | FAIL |
| Abstention F1 | 65% | 81.17% | PASS |
| Structural citation validity | 100% | 100% | PASS |
| Repeat verdict agreement (current source) | 80% | 90% (9/10) | PASS |
| Independent human faithfulness | 90% | Not measured | UNMEASURED |

Six of eight gates pass; one fails and one is unmeasured. The human-review package contains 30 claims for each of two independent reviewers; no completed independent assessments have been documented. Citation gold-match precision is not a direct hallucination rate.

Two fresh 10-claim runs on the current source completed all 20 claim executions. Both used Groq with identical recorded model, prompt hashes and selected evidence; verdict and exact citation-set agreement were 90%. Historical verdict agreement was 60% for each fresh run. The small repeat sample and different historical provider mix do not establish full quality equivalence or deterministic generation.

Controlled acceptance covered six requirements with 45 passing cases across 22 test functions. Structural provenance validation passed on 320 records (300 historical and 20 fresh executions, not 320 unique claims). Experimental prompt and semantic-verifier candidates were not promoted. The historical source fingerprint is `fc12fcb8b31a2beac6a58e34000b868c8cb2ff4218767255374f0a1dfdcb6410`; the evaluated current source fingerprint is `e9857dfe42fe1d1819c989e90cc7d2e44910e5b35ae2f5872e71c0fefdb97781`.

Overall quality acceptance: **NOT ACCEPTED**. Deployment status: **NOT DEPLOYED**. This engineering checkpoint is intentionally not a strict Phase 4 closeout. Independent blinded review, larger repeatability evaluation, candidate qualification, and a fresh integrated 300-claim benchmark remain open. Raw results, scientific text, experimental weights and private review mappings remain local.

#### Evidence-model research and negative results (December 2026)

- On a consumed 23-claim development cohort, the direction-aware control reached 82.61% verdict accuracy but only 58.33% citation gold-match precision. Learned ranking reached 62.50% precision with lower recall (45.45%). The fixed-verdict ledger stopped after 4/17 new valid generations. The evidence-first ledger completed 23/23 but achieved 29.51% precision and failed seven of eight pilot gates.
- Nine hierarchical supervised policies evaluated on 137 consumed development claims yielded no eligible policy; the highest precision was 35.19% at 10.00% recall.
- A contextual SciBERT model was fine-tuned for two epochs on a cloud T4 GPU. Its 99-claim internal screen failed: 8.95% citation precision, 13.60% recall, 50.51% verdict accuracy and zero correct CONTRADICT verdicts. The raw-score audit attributed 67 of 108 missed gold citation tuples to incorrect or tied document argmax. This internal split was not independent.
- A subsequent balanced training-only sanity run completed 96 recorded optimizer steps on 24 known examples: 12/12 SUPPORT, 12/12 CONTRADICT, 33/33 annotated positive sentences and 282/282 weak annotation pair orderings. The sanity weights were discarded; no validation or reserve data were scored. This demonstrates learning on known training examples, not generalization or a qualified candidate.

The current RAG core does not use any of these rejected experimental models. The next research task is verified negative supervision and qualification on suitable held-out data. No acceptance threshold has been changed. Public checkpoint scope is the core implementation, its regression tests, configuration and documentation; local research scripts, raw datasets, private annotations, checkpoints and API credentials are excluded. Reported experimental outcomes are local records, not independently reproducible from this checkpoint alone.

### Phase 5 — FastAPI service

**Implemented; locked Windows regression and authenticated localhost GPU/RAG integration smoke passed. Not deployed.** Scientific Phase 4.15 remains open; the API does not promote an experimental evidence model or change any quality threshold.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Public process health |
| GET | `/ready` | Retrieval readiness; `rag_ready` is configuration-only |
| POST | `/v1/search` | BM25, dense or hybrid retrieval |
| POST | `/v1/compare` | Compare ranked hits for two or three modes |
| POST | `/v1/answer` | Grounded answer with citations or typed abstention |

Search/compare expose ranks, document/chunk IDs, source text, revision/content hashes and timings; they do not expose raw comparable relevance scores. API schemas reject unknown fields, blank queries and invalid top-k. Request IDs are server-generated. Structured access events omit request bodies, credentials and raw query strings; this is not system-wide log redaction. The service uses one retrieval lane and one answer lane per application instance, with no waiting backlog within each lane. Busy requests return 503. Retrieval/compare service deadlines are 15 seconds, answer 75 seconds and the configured Groq provider timeout 60 seconds. Timed-out workers retain their slot until actual completion; deadlines do not cancel native inference or guarantee bounded shutdown.

Optional single-key Bearer authentication protects all endpoints except health when required. Required mode fails on absent/invalid configured key. The default unauthenticated mode is for localhost development only. The request body is limited to 64 KiB with a 10-second read deadline; unsupported content encodings and invalid framing are rejected. The schema documents authentication and controlled errors. `Cache-Control: no-store` and `X-Request-ID` are provided on normal security-handled HTTP responses; the outer unexpected-error fallback can omit the cache header. There is no TLS, RBAC/OIDC, tenant isolation or distributed admission control in this checkpoint.

#### Recorded Phase 5 evidence (13 December 2026)

- Windows Python 3.12.10: `uv run --locked --extra api --extra dev pytest -q` — 1,396 passed, one Starlette/httpx deprecation warning, 35.44s. Tests are overlapping with earlier suites; counts are not additive across runs.
- Authenticated Windows BM25 localhost benchmark on the existing 5,183-chunk SciFact snapshot: 47 HTTP requests, 16 serial measured searches and two eight-client bursts. Serial core p50/p95 6.90/11.96 ms; service 317.53/494.33 ms; HTTP 320.48/497.49 ms. Each burst accepted one request and rejected seven with controlled 503; health and post-overload recovery worked. No neural inference or provider calls. The separately instrumented four-query profile spent 97.78% of cumulative search time in corpus-integrity checking. That guard is retained; no high-throughput or production SLO claim is made.
- Final cumulative authenticated Colab localhost smoke: 49 runtime/configuration files verified, 13 expected HTTP responses and unique request IDs; 30 retrieval-hit content hashes and five selected-evidence content hashes recomputed; search/compare hit parity for all three modes; one structurally valid citation and exact quote. Tesla T4, PyTorch 2.14.1+cu130, BGE-small-en-v1.5 pinned revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, six recorded CUDA encoder calls with normalized 384-dimensional vectors. One successful Groq `openai/gpt-oss-20b` completion, zero configured retries, 1,837 provider prompt tokens and 424 completion tokens. Single-query HTTP round trips: BM25 497.03 ms, dense 750.82 ms, hybrid 601.88 ms, compare 1,601.01 ms and answer 1,422.47 ms. These are not GPU latency percentiles or scientific quality measurements.

Private evidence report SHA-256 values (raw artifacts are retained outside the public repository; hashes identify the recorded files, not public reproducibility):

| Report | SHA-256 |
| --- | --- |
| Phase 5D live answer | `9990c907c5083e2bba0311c55afa57409759df836afdf0d0a61206097bb1288f` |
| Phase 5H Windows profile | `14539605df9d0eed9189a508247019c97ed5e25be0513ed7a8eb1a729746bf78` |
| Phase 5I integrated smoke | `82872f3770835c53ac56a638da96b241f43828f0116400a19bbe71c22adca464` |

#### Release dependency remediation

The pre-remediation local and Colab evidence above used the lockfile with `filelock==4.2.1`. A subsequent OSV-Scanner 2.7.1 audit reported 30 advisories affecting that dependency (5 medium, 25 low). A targeted lock update to `filelock==4.3.0` left the other locked packages unchanged; the reported follow-up audit of 95 locked packages returned no issues and exit code 0. This is a point-in-time known-vulnerability scan, not proof of exploitability or absence of all vulnerabilities. The updated lockfile must not be conflated with the earlier GPU/provider smoke environment. The API source is unchanged by this remediation; the optional API foundation test import order is corrected separately. No new live LLM or GPU benchmark is claimed for this dependency update.

#### Local API startup (Windows CMD; pre-existing verified snapshot and cached model required)

```cmd
set "EHS_INDEX_ROOT=C:\path\to\verified-index"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "EHS_API_AUTH_MODE=required"
uv run --locked --extra api --extra models uvicorn hs.api:create_app --factory --host 127.0.0.1 --port 8000 --no-access-log
```

Before running the last command, inject a strong 32–128 character URL-safe `EHS_API_KEY` into the server environment using your secret-management mechanism. Never commit the key or expose unauthenticated mode publicly. The example index path is a placeholder. The pinned embedding model must already be cached; readiness probes the real query path. Use the intended GPU environment for neural inference. For retrieval-only mode leave `EHS_RAG_PROVIDER` and `EHS_RAG_MODEL` unset. To enable live answers, also install the `groq` and `rag` extras, set `EHS_RAG_PROVIDER=groq` and `EHS_RAG_MODEL=openai/gpt-oss-20b`, and inject `GROQ_API_KEY` securely. The API supports this explicit provider profile, not automatic failover. The protected OpenAPI JSON is available to authenticated HTTP clients; browser Swagger UI authentication bootstrap is not implemented.

The above is a configuration example, not a clean-clone deployment test. Ongoing dependency vulnerability review, clean-clone validation, sustained mixed-load tests, production security and deployment remain future acceptance work.

### Phase 6 — Interviewer-facing demo

Build a browser demo where an interviewer can submit a query, compare BM25/Dense/Hybrid rankings, inspect source metadata and ranking changes, view grounded answers with citations, see abstention when evidence is insufficient, and inspect latency. Select UI technology only after the API contract is stable.

### Phases 7–8 — CI, deployment, and portfolio release

- Verify a clean clone and install on the supported Python versions.
- Add CI for tests, linting, and dependency/security checks.
- Add Docker and documented local startup.
- Deploy a public demo/API and run remote health, readiness, search, and answer smoke tests.
- Document logs, request limits, secrets, rollback, and operational constraints.
- Complete the architecture diagram, ADRs, `LEARN.md`, benchmark methodology, limitations, reproduction steps, and demo walkthrough.
- Publish a versioned release with durable benchmark artifacts.

### Phases 9–10 — Enterprise readiness and customer validation

These are separate from a public portfolio demo. Before serving confidential customer data, implement and validate authentication, authorization, tenant isolation, document-level ACLs, SSO/OIDC where required, encryption/key management, retention/deletion, audit logs, rate limits, monitoring, backup/restore, load testing, and a security assessment. A customer pilot then requires an agreed corpus, a human-judged relevance set, acceptance metrics, and a measured customer outcome.

## Repository documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- [`docs/DECISIONS.md`](docs/DECISIONS.md)
- [`docs/RERANKER_CANDIDATE_DEPTH_DIAGNOSTIC.md`](docs/RERANKER_CANDIDATE_DEPTH_DIAGNOSTIC.md)
- [`docs/index.html`](docs/index.html)
- [`docs/SOCIAL_POSTS.md`](docs/SOCIAL_POSTS.md)

## Reproducibility notes

The benchmark values in this README are transcribed from the recorded evaluation and latency artifacts described in the supplied project documentation. The `results/` directory was not confirmed as tracked or available to a fresh clone in the supplied repository context. Keep raw artifacts in a durable, versioned location before presenting the benchmark as independently reproducible.

When publishing a new benchmark, retain corpus and query fingerprints, model IDs and immutable revisions, cache configuration, chunking protocol, candidate depth, hardware/software environment, warm-up policy, trial count, and per-query traces. Do not mix document-level and chunk-level evaluation results or treat fake-model smoke tests as retrieval-quality evidence.

---

Feedback on retrieval methodology, evaluation design, fusion, and reranking is welcome.

<!-- phase6a-checkpoint:start -->
## Phase 6A — Frontend foundation (15 December 2026)

The `phase6-demo` branch extends the frozen Phase 5 API baseline
`03b794cb45bdcf59ae24ffccdb034086f96fe834`. The Next.js App Router
frontend scaffold is built and locally tested. The architecture uses a
server-side Backend for Frontend (BFF); API integration is not yet implemented.
See [ADR-006](frontend/ARCHITECTURE.md) and [frontend setup](frontend/README.md).

| Local validation (15 December 2026) | Result |
| --- | --- |
| Full npm dependency tree | Exit 0 |
| npm audit | 0 reported vulnerabilities |
| ESLint | Passed; ESLint 9.39.5 pinned |
| TypeScript | Passed |
| Next.js production build | Passed; 3/3 static pages generated |

Stack: Next.js 16.5.1, React/React DOM 19.3.1, TypeScript 5.9.3 (resolved),
Tailwind CSS and Tailwind Turbopack 4.3.3, eslint-config-next 16.5.1.
The committed lockfile is the dependency baseline. A fresh `npm ci` has
not yet been independently verified for this frontend.

Historical Phase 5 release evidence (15 December 2026): 1,396 backend tests
passed, one warning, 26.24 seconds. These are prior scoped test results,
not a new backend run or proof of scientific answer quality.

| Phase | Status / remaining scope |
| --- | --- |
| 1–2 | Frozen indexing and retrieval foundations |
| 3 | Scoped retrieval evaluation accepted; independent holdout and artifact audit remain |
| 4 | Grounded RAG engineering built; strict scientific acceptance (4.15) remains open |
| 5 | Scoped API release published; preserved as the frontend baseline |
| 6 | Architecture and scaffold validated; typed BFF, search, compare, evidence, answers, citations, diagnostics and E2E remain |
| 7 | Clean-clone reproducibility, CI, containers, security and deployment acceptance remain |
| 8 | Portfolio and final release acceptance remain |
| 9–10 | Enterprise controls and authorized customer pilot acceptance remain |

Next: derive typed API contracts from the existing OpenAPI baseline and
implement a local-only server-side BFF without exposing backend credentials.
Use query/mode/k controls and inspection of returned documents; server-side
document filtering is not part of the published API. No backend contract
change is authorized by this checkpoint.

Limitations: no live frontend-to-backend workflow, deployed frontend, public
BFF authorization, or production-readiness claim. Phase 4 scientific gates
and existing evaluation artifacts remain unchanged. The frontend validation
above is not an answer-quality benchmark.
<!-- phase6a-checkpoint:end -->

## Phase 6B — Typed BFF and live integration (15 December 2026)

This checkpoint supersedes the Phase 6A status above. The five allowlisted
Next.js BFF routes and typed browser API client are implemented. The Phase 5
backend remains unchanged. The presentation layer is still a scaffold.

| Recorded acceptance | Result |
| --- | --- |
| Contract / transport / BFF core / client checks (Windows) | 91 / 49 / 38 / 26 passed |
| Production-server HTTP fixture | 10 passed |
| Real Windows BM25 diagnostic integration | 11 passed |
| Build-time security checks | 3 passed; 66 browser assets inspected |
| Colab GPU and live answer integration | 14 checks passed |
| Hosted frontend CI | Workflow added; run result not yet recorded |

These are distinct suite counts, not independent inference experiments.
The reproducible local runner repeated 204 core checks without increasing the
count. The Colab run verified 87 bundle members, clean npm installation and
production build, live OpenAPI equality, all three ranked search results and
comparison parity, 45 returned hit hashes, and one live answer citation with
an exact source quote. Eight query encodes used CUDA on a Tesla T4. No document
re-embedding or reserve scoring was performed. The provider returned one
`openai/gpt-oss-20b` completion via Groq, with zero configured retries.

Single-query BFF HTTP round trips in that Colab run: BM25 496.71 ms, dense
583.82 ms, hybrid 573.69 ms, comparison 1925.94 ms, answer 2051.19 ms.
These are not latency percentiles or production service-level guarantees.

Private report SHA-256: `d21f6cc340101b05c72a59e4c90f5d8c476151d0e506784f8fd1ffcfaff8cd63`.
Input bundle SHA-256: `280c8c2761e52c27774972777b19bbf269a000ab4bda9dd51e916cf4b8ba4a54`.
Raw evidence is retained privately; these hashes identify the recorded
artifacts, not public reproducibility of the GPU run.

This is private loopback engineering acceptance, not browser E2E, cloud
service deployment, enterprise authorization, or scientific RAG qualification.
Phase 4.15 remains open. See [frontend setup](frontend/README.md).

## Phase 6B hosted CI record (18 December 2026)

The initial frontend CI run failed before build because the fresh checkout lacked
Next.js-generated route types. The targeted remediation commit
`fa88722249a9f79728d8548ea07cad593e4b1a22` added `next typegen` before standalone
TypeScript validation. GitHub Actions frontend CI run #2 showed success (42 s)
on that commit; individual hosted test totals were not separately recorded here.
Phase 6B scoped engineering acceptance is complete. The Phase 6B live GPU and
single-answer smoke did not establish scientific RAG qualification or deployment.

Phase 6C introduces the local Search UI. Its browser E2E and real-backend UI
acceptance are separate gates. No change to the frozen backend contract is intended.

## Phase 6C scoped checkpoint (18 December 2026)

Commit `9e1946aafac59f0884373de63afe5f166420a004` was pushed to
`phase6-demo`; local and remote SHAs matched. Frontend CI run #3 showed
success (51 seconds). Local evidence included 21 search-state tests,
204 API core checks, 10 fixture HTTP smoke checks, and 11 real BM25 HTTP
checks. Manual desktop browser checks showed ranked BM25 results (K=5
and K=10), document/chunk provenance, input validation, timing fields,
and recovery to BM25 after a Hybrid request failed in the BM25-only
diagnostic profile. That failure's exact backend exception was not
independently confirmed. Mobile form layout was inspected; mobile result
cards and an unfiltered console log were not independently verified.
Local engineering acceptance is scoped to this BM25 profile, not all
retrieval modes, production latency, scientific RAG quality or deployment.

Phase 6D adds a retrieval comparison workspace using the existing
typed compare contract. No backend or scientific acceptance gates change.

## Phase 6D scoped checkpoint (19 December 2026)

Commit `1ad82dfc8b4c6aabcff21c72034b8f2b73a272b8` was pushed to
`phase6-demo`; the local and remote SHAs matched. Frontend CI run #4
showed success (48 seconds). Local engineering checks included 204 API
core checks, 46 state tests and 10 fixture HTTP smoke checks. Desktop
rendering through a labelled replay of the previously captured real GPU
comparison showed three modes, five ranked hits per mode, nine unique
documents, two shared by all modes and five exclusive to one mode.
This was historical GPU response replay, not fresh neural inference.
Filter interaction, expanded provenance and mobile comparison results
were not independently verified. Fresh live GPU browser E2E remains open.
Both staged and final incremental Gitleaks scans reported no findings.

Phase 6E adds an answer workspace using the existing typed answer
contract. Scientific RAG quality acceptance and deployment do not change.

## Phase 6E scoped checkpoint and Python CI repair (19 December 2026)

Commit `fdd9a8b84e92f84c144fc2bcc904b8fc8b25bfc1` was pushed to
`phase6-demo` with matching remote SHA. Frontend CI run #5 succeeded
(49 seconds). Local checks: 204 API core checks, 72 state tests and 10
fixture HTTP checks, lint, TypeScript and production build. Desktop
browser rendering used a labelled replay of a prior real GPU/LLM result:
Groq, openai/gpt-oss-20b, five retrieved and selected evidence items,
citation E1, document 8538916. The 91 ms browser HTTP round trip was
replay transport only; reported backend and provider timings were
historical. No new inference or scientific qualification was claimed.
Both incremental Gitleaks scans reported no findings.

Python CI #31 failed two evaluation-runner tests because the dev-only
installation omitted openai-harmony; API tests were also skipped.
The dependency-only repair `84f96d9875b9e288215ffad794df150131e9648f`
installed dev, rag, api, groq and gemini extras in CI. A separate Windows
Python 3.11.16 environment passed 1,396 tests with no skips and 89%
statement coverage; GitHub Python CI #32 showed success (43 seconds).
Remote test count and coverage were not read from that successful job's
logs. The repair did not change backend code, tests or lockfile.
Lock-based CI and action-version maintenance remain deployment work.

Phase 6F adds returned-citation inspection; fresh browser inference,
scientific quality acceptance and deployment remain separate gates.
