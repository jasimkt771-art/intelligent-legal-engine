"""Stage 06: Compare dense embedding models on the same Constitution Articles."""

import csv
import hashlib
import json
import re
import statistics
import sys
import time
from pathlib import Path

from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer


TOP_K = 20
UPSERT_BATCH_SIZE = 100
EMBEDDING_BATCH_SIZE = 32


def load_experiment_config():
    """Resolve project paths, load existing modules, and define model settings."""
    implementation_dir = Path(__file__).resolve().parents[2]
    evaluation_dir = implementation_dir / "Evaluation"
    codebase_dir = implementation_dir / "Codebase"
    results_dir = Path(__file__).resolve().parent / "results"
    stage2_dir = evaluation_dir / "stage_02_retrieval_evaluation"
    stage2_evaluator_path = stage2_dir / "evaluate_retrieval.py"
    dataset_path = (
        evaluation_dir
        / "stage_01_golden_evaluation_dataset"
        / "golden_eval.jsonl"
    )
    pdf_path = implementation_dir / "Data" / "Final Constitution2.pdf"

    for required_path in (codebase_dir, stage2_evaluator_path, dataset_path, pdf_path):
        if not required_path.exists():
            raise FileNotFoundError(f"Required project path not found: {required_path}")

    sys.path.insert(0, str(codebase_dir))
    try:
        import config
        import ingestion
    except ImportError as exc:
        print(f"Could not import project modules (load_experiment_config[compare_embedding_models.py]):\n{exc}")
        raise

    # Pushes the first insertion down so that this insertion becomes first.
    sys.path.insert(0, str(stage2_dir))

    try:
        import evaluate_retrieval as stage2
    except ImportError as exc:
        print(
            f"Could not import Stage 2 evaluator "
            f"(load_experiment_config[compare_embedding_models.py]):\n{exc}"
        )
        raise

    models = [
        {
            "name": "all-MiniLM-L6-v2",
            "model_id": "sentence-transformers/all-MiniLM-L6-v2",
            "index_name": "legalengine-384",
            "namespace": "minilm",
            "dimension": 384,
            "query_prefix": "",
            "document_prefix": "",
            "baseline": True,
        },
        {
            "name": "bge-small-en-v1.5",
            "model_id": "BAAI/bge-small-en-v1.5",
            "index_name": "legalengine-384",
            "namespace": "bge-small",
            "dimension": 384,
            "query_prefix": (
                "Represent this sentence for searching relevant passages: "
            ),
            "document_prefix": "",
            "baseline": False,
        },
        {
            "name": "bge-base-en-v1.5",
            "model_id": "BAAI/bge-base-en-v1.5",
            "index_name": "legalengine-768",
            "namespace": "bge-base",
            "dimension": 768,
            "query_prefix": (
                "Represent this sentence for searching relevant passages: "
            ),
            "document_prefix": "",
            "baseline": False,
        },
        {
            "name": "e5-base-v2",
            "model_id": "intfloat/e5-base-v2",
            "index_name": "legalengine-768",
            "namespace": "e5-base",
            "dimension": 768,
            "query_prefix": "query: ",
            "document_prefix": "passage: ",
            "baseline": False,
        },
        {
            "name": "bge-large-en-v1.5",
            "model_id": "BAAI/bge-large-en-v1.5",
            "index_name": "legalengine-1024",
            "namespace": "bge-large",
            "dimension": 1024,
            "query_prefix": (
                "Represent this sentence for searching relevant passages: "
            ),
            "document_prefix": "",
            "baseline": False,
        },
        {
            "name": "e5-large-v2",
            "model_id": "intfloat/e5-large-v2",
            "index_name": "legalengine-1024",
            "namespace": "e5-large",
            "dimension": 1024,
            "query_prefix": "query: ",
            "document_prefix": "passage: ",
            "baseline": False,
        },
    ]

    return {
        "implementation_dir": implementation_dir,
        "codebase_dir": codebase_dir,
        "results_dir": results_dir,
        "dataset_path": dataset_path,
        "pdf_path": pdf_path,
        "stage2_results_dir": stage2_dir / "results",
        "pinecone_api_key": config.PINECONE_API_KEY,
        "baseline_index_name": "legalengine-384",
        "legacy_baseline_index_name": config.PINECONE_INDEX_NAME1,
        "ollama_model": config.OLLAMA_MODEL,
        "ingestion": ingestion,
        "stage2": stage2,
        "models": models,
    }


def initialize_pinecone(config):
    """Initialize three Pinecone indexes, one for each embedding dimension."""
    if not config["pinecone_api_key"]:
        raise ValueError("PINECONE_API_KEY is missing from Codebase/config.py.")

    try:
        client = Pinecone(api_key=config["pinecone_api_key"])

        legacy_description = client.describe_index(
            config["legacy_baseline_index_name"]
        )

        baseline_metric = legacy_description.metric
        serverless = getattr(legacy_description.spec, "serverless", None)

        if serverless is None:
            raise ValueError("The legacy baseline index must be serverless.")

        # Ensure all models sharing an index have the same dimension.
        index_dimensions = {}

        for model_config in config["models"]:
            index_name = model_config["index_name"]
            dimension = model_config["dimension"]

            if index_name in index_dimensions:
                if index_dimensions[index_name] != dimension:
                    raise ValueError(
                        f"Dimension conflict for index {index_name}."
                    )
            else:
                index_dimensions[index_name] = dimension

        # This is a safety check: the configuration must contain exactly
        # the three intended indexes.
        expected_indexes = {
            "legalengine-384": 384,
            "legalengine-768": 768,
            "legalengine-1024": 1024,
        }

        if index_dimensions != expected_indexes:
            raise ValueError(
                f"Unexpected index configuration: {index_dimensions}. "
                f"Expected: {expected_indexes}."
            )

        existing_names = set(client.list_indexes().names())
        indexes = {
            "__legacy_baseline__": client.Index(
                config["legacy_baseline_index_name"]
            )
        }

        for index_name, dimension in index_dimensions.items():

            if index_name not in existing_names:
                print(f"Creating Pinecone index: {index_name}")

                client.indexes.create(
                    name=index_name,
                    dimension=dimension,
                    metric=baseline_metric,
                    spec=ServerlessSpec(
                        cloud=serverless.cloud,
                        region=serverless.region,
                    ),
                )

                for _ in range(60):
                    description = client.describe_index(index_name)

                    if description.status.ready:
                        break

                    time.sleep(2)
                else:
                    raise TimeoutError(
                        f"Index did not become ready: {index_name}"
                    )

            else:
                description = client.describe_index(index_name)

                if description.dimension != dimension:
                    raise ValueError(
                        f"{index_name} has dimension "
                        f"{description.dimension}; expected {dimension}."
                    )

                if description.metric != baseline_metric:
                    raise ValueError(
                        f"{index_name} has a different similarity metric."
                    )

            indexes[index_name] = client.Index(index_name)

        print("\nInitialized Pinecone indexes:")
        for name, dimension in index_dimensions.items():
            print(f"  {name}: {dimension} dimensions")

        return indexes, baseline_metric

    except (ValueError, TimeoutError):
        raise
    except Exception as exc:
        print(
            f"Pinecone initialization failed "
            f"(initialize_pinecone[compare_embedding_models.py]):\n{exc}"
        )
        raise


def load_corpus_documents(config, baseline_index):
    """Extract whole Articles and verify their count against the baseline index."""
    try:
        full_text = config["ingestion"].extract_text_from_pdf(str(config["pdf_path"]))
        articles = config["ingestion"].extract_articles(full_text)
        if not articles:
            raise ValueError("No Articles were extracted from the Constitution PDF.")

        documents = []

        for chunk_index, article_text in enumerate(articles, start=1):
            match = re.search(r"(?m)^Article\s+(\d+[A-Z]*)", article_text)

            if not match:
                raise ValueError(
                    "An extracted document has no recognizable Article heading."
                )

            article_number = match.group(1)
            article_id = f"article-{article_number.lower()}-chunk-{chunk_index}"

            documents.append({
                "id": article_id,
                "article": f"Article {article_number}",
                "text": article_text.strip(),
            })

        stats = baseline_index.describe_index_stats()
        baseline_count = getattr(stats, "total_vector_count", None)
        if baseline_count is not None and baseline_count != len(documents):
            raise ValueError(
                f"Corpus mismatch: PDF produced {len(documents)} Articles, "
                f"but baseline index contains {baseline_count} vectors. "
                "Do not continue until the baseline source corpus is confirmed."
            )

        corpus_payload = "\n".join(
            f"{document['id']}\n{document['text']}" for document in documents
        )
        corpus_fingerprint = hashlib.sha256(
            corpus_payload.encode("utf-8")
        ).hexdigest()

        print(f"Loaded {len(documents)} whole Articles; corpus fingerprint: {corpus_fingerprint[:12]}")
        return documents, corpus_fingerprint

    except (FileNotFoundError, TypeError, ValueError):
        raise
    except Exception as exc:
        print(f"Corpus loading failed (load_corpus_documents[compare_embedding_models.py]):\n{exc}")
        raise



def wait_for_namespace_count(
    index,
    namespace,
    expected_count,
    timeout_seconds=180,
    poll_interval=2,
):
    """Wait until Pinecone reports the expected vector count in a namespace."""
    start_time = time.monotonic()

    while time.monotonic() - start_time < timeout_seconds:
        stats = index.describe_index_stats()

        # describe_index_stats() returns all namespaces.
        namespaces = getattr(stats, "namespaces", {}) or {}
        namespace_stats = namespaces.get(namespace)

        if namespace_stats is None:
            current_count = 0
        elif isinstance(namespace_stats, dict):
            current_count = namespace_stats.get("vector_count", 0)
        else:
            current_count = getattr(namespace_stats, "vector_count", 0)

        if current_count == expected_count:
            return current_count

        if current_count > expected_count:
            raise RuntimeError(
                f"Unexpected vector count in namespace '{namespace}': "
                f"expected {expected_count}, found {current_count}."
            )

        time.sleep(poll_interval)

    raise TimeoutError(
        f"Timed out waiting for namespace '{namespace}': "
        f"expected {expected_count} vectors."
    )


def prepare_model_indexes(
    config,
    indexes,
    documents,
    corpus_fingerprint,
    model_cache,
):
    """Generate and upsert document vectors into model-specific namespaces."""
    document_embedding_times = {}

    for model_config in config["models"]:
        model_name = model_config["name"]
        model_id = model_config["model_id"]
        index_name = model_config["index_name"]
        namespace = model_config["namespace"]

        index = indexes[index_name]

        # Get index statistics, then read this namespace's vector count.
        stats = index.describe_index_stats()
        namespace_stats = (getattr(stats, "namespaces", {}) or {}).get(namespace)

        current_count = (
            getattr(namespace_stats, "vector_count", 0)
            if namespace_stats is not None
            else 0
        )

        # Reuse only a complete namespace with matching model and corpus.
        if current_count == len(documents) and documents:
            fetched = index.fetch(
                ids=[documents[0]["id"]],
                namespace=namespace,
            )

            stored_vectors = getattr(fetched, "vectors", {}) or {}
            stored_vector = stored_vectors.get(documents[0]["id"])
            stored_metadata = getattr(stored_vector, "metadata", {}) or {}

            if (
                stored_metadata.get("embedding_model") == model_id
                and stored_metadata.get("corpus_fingerprint")
                == corpus_fingerprint
            ):
                print(
                    f"Reusing verified namespace: "
                    f"{index_name}/{namespace}"
                )
                document_embedding_times[model_name] = None
                continue

        # Clear only this model's namespace before rebuilding it.
        if current_count > 0:
            print(
                f"Clearing incomplete or mismatched namespace: "
                f"{index_name}/{namespace}"
            )

            index.delete(delete_all=True, namespace=namespace)

            # Do not upload until Pinecone confirms deletion.
            wait_for_namespace_count(
                index=index,
                namespace=namespace,
                expected_count=0,
            )

            print(f"Namespace cleared: {index_name}/{namespace}")

        print(f"\nGenerating document embeddings: {model_name}", flush=True)

        try:
            if model_id not in model_cache:
                print(f"Loading embedding model: {model_name}")
                model_cache[model_id] = SentenceTransformer(model_id)

            model = model_cache[model_id]

            document_inputs = [
                model_config["document_prefix"] + document["text"]
                for document in documents
            ]

            embedding_start = time.perf_counter()

            embeddings = model.encode(
                document_inputs,
                batch_size=EMBEDDING_BATCH_SIZE,
                show_progress_bar=True,
                convert_to_numpy=True,
            )

            embedding_seconds = time.perf_counter() - embedding_start

            for start in range(0, len(documents), UPSERT_BATCH_SIZE):
                batch_documents = documents[
                    start:start + UPSERT_BATCH_SIZE
                ]
                batch_embeddings = embeddings[
                    start:start + UPSERT_BATCH_SIZE
                ]

                vectors = []

                for document, embedding in zip(
                    batch_documents,
                    batch_embeddings,
                ):
                    vectors.append({
                        "id": document["id"],
                        "values": embedding.tolist(),
                        "metadata": {
                            "text": document["text"],
                            "article": document["article"],
                            "embedding_model": model_id,
                            "corpus_fingerprint": corpus_fingerprint,
                        },
                    })

                index.upsert(
                    vectors=vectors,
                    namespace=namespace,
                )

            # Verify this namespace independently.
            uploaded_count = wait_for_namespace_count(
                index=index,
                namespace=namespace,
                expected_count=len(documents),
            )

            print(
                f"Verified {uploaded_count} vectors in "
                f"{index_name}/{namespace}."
            )

            document_embedding_times[model_name] = embedding_seconds

            print(
                f"Uploaded {len(documents)} Articles to "
                f"{index_name}/{namespace} "
                f"(embedding time: {embedding_seconds:.2f}s)."
            )

            del embeddings

        except (ValueError, RuntimeError):
            raise
        except Exception as exc:
            print(
                f"Document embedding/upload failed for {model_name} "
                f"(prepare_model_indexes[compare_embedding_models.py]):\n"
                f"{exc}"
            )
            raise

    return document_embedding_times


def retrieve_ranked_chunks(query, model, index, model_config):
    """Generate a query embedding and search the model-specific namespace."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Evaluation query must be a non-empty string.")

    formatted_query = model_config["query_prefix"] + query.strip()

    total_start = time.perf_counter()
    embedding_start = time.perf_counter()

    query_vector = model.encode(
        formatted_query,
        convert_to_numpy=True,
    )

    embedding_seconds = time.perf_counter() - embedding_start

    try:
        response = index.query(
            vector=query_vector.tolist(),
            top_k=TOP_K,
            include_metadata=True,
            namespace=model_config["namespace"],
        )

        matches = response["matches"]
        total_seconds = time.perf_counter() - total_start

        return matches, embedding_seconds, total_seconds

    except Exception as exc:
        print(
            f"Pinecone dense search failed "
            f"(retrieve_ranked_chunks[compare_embedding_models.py]):\n"
            f"{exc}"
        )
        raise


def normalize_pinecone_match(match):
    """Convert a Pinecone result object into a dictionary."""

    if isinstance(match, dict):
        result = match.copy()

    elif hasattr(match, "model_dump"):
        result = match.model_dump()

    elif hasattr(match, "to_dict"):
        result = match.to_dict()

    else:
        result = {
            "id": getattr(match, "id", None),
            "score": getattr(match, "score", None),
            "metadata": getattr(match, "metadata", {}) or {},
        }

    # Prevent Pinecone IDs from affecting the shared judgment cache.
    result["id"] = None

    return result


def evaluate_models(config, indexes, document_embedding_times, model_cache):
    """Run the Stage 2 relevance judge and scoring method for all four models."""
    stage2 = config["stage2"]
    records = stage2.load_jsonl(config["dataset_path"])
    judge_model = stage2.validate_ollama_model()
    cache_path = config["stage2_results_dir"] / "relevance_cache.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    judgment_cache = stage2.load_judgment_cache(cache_path)

    query_rows = []
    summary_rows = []

    print(f"Loaded {len(records)} Golden Dataset queries and {len(judgment_cache)} cached judgments.")

    for model_config in config["models"]:
        print(f"\nEvaluating {model_config['name']}...", flush=True)
        model_id = model_config["model_id"]

        if model_id not in model_cache:
            print(f"Loading embedding model: {model_config['name']}")
            model_cache[model_id] = SentenceTransformer(model_id)

        model = model_cache[model_id]
        index = indexes[model_config["index_name"]]

        # Warm up model and Pinecone before collecting latency measurements.
        warmup_query = (
                model_config["query_prefix"]
                + records[0]["query"].strip()
        )

        warmup_vector = model.encode(
            warmup_query,
            convert_to_numpy=True,
        )

        index.query(
            vector=warmup_vector.tolist(),
            top_k=TOP_K,
            include_metadata=True,
            namespace=model_config["namespace"],
        )

        model_rows = []
        for completed, record in enumerate(records, start=1):
            matches, embedding_seconds, total_seconds = retrieve_ranked_chunks(
                record["query"], model, index, model_config
            )

            # Stage 2 cache keys include vector IDs. Normalize IDs for judging so
            # identical Article text shares judgments across the four model indexes.
            scoring_matches = [
                normalize_pinecone_match(match)
                for match in matches
            ]
            scores = stage2.score_ranked_results(
                record=record,
                ranked_matches=scoring_matches,
                judge_model=judge_model,
                judgment_cache=judgment_cache,
                cache_path=cache_path,
            )

            row = {
                "model": model_config["name"],
                "query_id": record["query_id"],
                "query": record["query"],
                "scored": scores["scored"],
                "evaluation_complete": scores["evaluation_complete"],
                "judgment_failures": scores["judgment_failures"],
                "skip_reason": scores["skip_reason"],
                "expected_provisions": "; ".join(scores["expected"]),
                "found_at_5": "; ".join(scores["found_at_5"]),
                "missing_at_5": "; ".join(scores["missing_at_5"]),
                "found_at_10": "; ".join(scores["found_at_10"]),
                "missing_at_10": "; ".join(scores["missing_at_10"]),
                "recall_at_5": None if scores["recall_at_5"] is None else round(scores["recall_at_5"] * 100, 2),
                "recall_at_10": None if scores["recall_at_10"] is None else round(scores["recall_at_10"] * 100, 2),
                "precision_at_5": None if scores["precision_at_5"] is None else round(scores["precision_at_5"] * 100, 2),
                "precision_at_10": None if scores["precision_at_10"] is None else round(scores["precision_at_10"] * 100, 2),
                "mrr_at_10": None if scores["mrr_at_10"] is None else round(scores["mrr_at_10"] * 100, 2),
                "retrieved_articles": "; ".join(
                    (match.get("metadata") or {}).get("article", match.get("id", ""))
                    for match in matches
                ),
                "query_embedding_time_seconds": round(embedding_seconds, 6),
                "total_retrieval_time_seconds": round(total_seconds, 6),
            }
            query_rows.append(row)
            model_rows.append(row)
            print(
                f"\n{'=' * 80}\n"
                f"MODEL: {model_config['name']} | "
                f"QUERY: {completed}/{len(records)}\n"
                f"{'=' * 80}\n"
                f"Query: {row['query']}\n"
                f"Scored: {row['scored']}\n"
                f"Evaluation complete: {row['evaluation_complete']}\n"
                f"Judgment failures: {row['judgment_failures']}\n"
                f"Skip reason: {row['skip_reason']}\n"
                f"Expected provisions: {row['expected_provisions']}\n"
                f"Found at 5: {row['found_at_5']}\n"
                f"Missing at 5: {row['missing_at_5']}\n"
                f"Found at 10: {row['found_at_10']}\n"
                f"Missing at 10: {row['missing_at_10']}\n"
                f"Recall@5: {row['recall_at_5']}\n"
                f"Recall@10: {row['recall_at_10']}\n"
                f"Precision@5: {row['precision_at_5']}\n"
                f"Precision@10: {row['precision_at_10']}\n"
                f"MRR@10: {row['mrr_at_10']}\n"
                f"Retrieved Articles: {row['retrieved_articles']}\n"
                f"Query embedding time: {row['query_embedding_time_seconds']}s\n"
                f"Total retrieval time: {row['total_retrieval_time_seconds']}s\n",
                flush=True,
            )

        scored_rows = [
            row for row in model_rows
            if row["scored"]
        ]

        incomplete_rows = [
            row for row in scored_rows
            if not row["evaluation_complete"]
        ]

        def mean_available(metric):
            """Average only the queries with a valid value for this metric."""

            values = [
                row[metric]
                for row in scored_rows
                if row[metric] is not None
            ]

            return statistics.mean(values) if values else None

        summary_rows.append({
            "model": model_config["name"],
            "index_name": model_config["index_name"],
            "namespace": model_config["namespace"],
            "queries_scored": len(scored_rows),
            "queries_with_complete_judgments": (
                    len(scored_rows) - len(incomplete_rows)
            ),
            "queries_with_incomplete_judgments": len(incomplete_rows),

            "mean_recall_at_5": mean_available("recall_at_5"),
            "mean_recall_at_10": mean_available("recall_at_10"),
            "mean_precision_at_5": mean_available("precision_at_5"),
            "mean_precision_at_10": mean_available("precision_at_10"),
            "mean_mrr_at_10": mean_available("mrr_at_10"),
            "document_embedding_time_seconds": document_embedding_times.get(
            model_config["name"]
            ),
            "average_query_embedding_time_seconds": statistics.mean(
                [r["query_embedding_time_seconds"] for r in model_rows]
            ),
            "average_total_retrieval_time_seconds": statistics.mean(
                [r["total_retrieval_time_seconds"] for r in model_rows]
            ),
        })

        print(f"\n{'=' * 80}")
        print(f"SUMMARY: {model_config['name']}")
        print(f"{'=' * 80}")

        for key, value in summary_rows[-1].items():
            print(f"{key}: {value}")

        print("=" * 80, flush=True)

    return summary_rows, query_rows, len(records), len(judgment_cache)


def save_results(config, summary_rows, query_rows, corpus_fingerprint, document_count, query_count, judgment_count):
    """Write the aggregate CSV, per-query CSV, and experiment metadata JSON."""
    results_dir = config["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    summary_path = results_dir / "embedding_model_summary.csv"
    query_path = results_dir / "embedding_model_query_results.csv"
    metadata_path = results_dir / "embedding_model_metadata.json"

    try:
        if summary_rows:
            with summary_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=list(summary_rows[0].keys()))
                writer.writeheader()
                writer.writerows(summary_rows)

        if query_rows:
            with query_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=list(query_rows[0].keys()))
                writer.writeheader()
                writer.writerows(query_rows)

        metadata = {
            "experiment": "Stage 06 - Embedding Model Comparison",
            "dataset_path": str(config["dataset_path"]),
            "query_count": query_count,
            "corpus_pdf": str(config["pdf_path"]),
            "corpus_document_count": document_count,
            "corpus_fingerprint": corpus_fingerprint,
            "top_k": TOP_K,
            "relevance_judge": config["ollama_model"],
            "relevance_cache_entries_after_run": judgment_count,
            "models": [
                {
                    "name": model["name"],
                    "model_id": model["model_id"],
                    "index_name": model["index_name"],
                    "namespace": model["namespace"],
                    "dimension": model["dimension"],
                }
                for model in config["models"]
            ],
            "performance_metrics": [
                "document_embedding_time_seconds",
                "average_query_embedding_time_seconds",
                "average_total_retrieval_time_seconds",
            ],
            "notes": [
                "Baseline document embedding time is unavailable because its index already existed.",
                "Document embedding time excludes model download/loading and Pinecone upload time.",
                "Total retrieval time includes query embedding and Pinecone search.",
                "Model warm-up runs are excluded from latency averages.",
                "Relevance judging and scoring reuse the Stage 2 evaluator.",
            ],
        }
        with metadata_path.open("w", encoding="utf-8") as file:
            json.dump(metadata, file, ensure_ascii=False, indent=2)

        print("\nResults saved:")
        print(f"  {summary_path}")
        print(f"  {query_path}")
        print(f"  {metadata_path}")

    except OSError as exc:
        print(f"Could not save evaluation results (save_results[compare_embedding_models.py]):\n{exc}")
        raise


def main():
    """Run corpus preparation, alternative indexing, retrieval, and evaluation."""
    try:
        config = load_experiment_config()
        print("\nConfigured model storage:")

        for model in config["models"]:
            print(
                f"{model['name']}: "
                f"{model['index_name']} / {model['namespace']} "
                f"({model['dimension']} dimensions)"
            )

        print(
            "\nUnique configured indexes:",
            sorted({model["index_name"] for model in config["models"]}),
        )

        indexes, _ = initialize_pinecone(config)

        # Use the old baseline index temporarily to validate the source corpus.
        documents, corpus_fingerprint = load_corpus_documents(
            config,
            indexes["__legacy_baseline__"],
        )
        model_cache = {}
        document_embedding_times = prepare_model_indexes(
            config, indexes, documents, corpus_fingerprint, model_cache
        )
        summary_rows, query_rows, query_count, judgment_count = evaluate_models(
            config, indexes, document_embedding_times, model_cache
        )
        save_results(
            config,
            summary_rows,
            query_rows,
            corpus_fingerprint,
            len(documents),
            query_count,
            judgment_count,
        )
        print("\n\n" + "=" * 100)
        print("FINAL EMBEDDING MODEL COMPARISON")
        print("=" * 100)

        for result in summary_rows:
            print(f"\nModel: {result['model']}")
            print(f"  Recall@5: {result['mean_recall_at_5']}")
            print(f"  Recall@10: {result['mean_recall_at_10']}")
            print(f"  Precision@5: {result['mean_precision_at_5']}")
            print(f"  Precision@10: {result['mean_precision_at_10']}")
            print(f"  MRR@10: {result['mean_mrr_at_10']}")
            print(
                f"  Average query embedding time: "
                f"{result['average_query_embedding_time_seconds']}"
            )
            print(
                f"  Average total retrieval time: "
                f"{result['average_total_retrieval_time_seconds']}"
            )

        print("\n" + "=" * 100, flush=True)
        print("\nEmbedding model comparison completed successfully.")

    except Exception as exc:
        print(f"Embedding model comparison failed (main[compare_embedding_models.py]):\n{exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()