"""
Stage 5 — Chunking Strategy Evaluation

Compares five chunking strategies using the same source PDF, evaluation set,
embedding model, hybrid retrieval settings, and Recall@5 calculation.

Expected project layout:
Implementation/
    Codebase/
        config.py
    Data/
        Final Constitution2.pdf
        golden_eval.jsonl
    Evaluations/
        stage_05_chunking_strategy_evaluation/
            evaluate_chunking.py
            results/

Required config.py values:
    PINECONE_API_KEY
    PINECONE_INDEX_NAME1

Dependencies:
    pip install pypdf sentence-transformers pinecone pinecone-text numpy

Important:
- Each strategy is uploaded to a separate Pinecone namespace.
- BM25 is fitted independently for each strategy.
- Recall@5 is measured on unique provision/Article identifiers, not raw chunks.
- Queries without ground truth are retained in the results but have blank Recall@5.
"""

import csv
import json
import re
import statistics
import sys
import time
import uuid
from pathlib import Path

from pinecone import Pinecone
from pinecone_text.sparse import BM25Encoder
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# ---------------------------------------------------------------------------
# Paths and experiment settings
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent

IMPLEMENTATION_DIR = SCRIPT_DIR.parents[1]
CODEBASE_DIR = IMPLEMENTATION_DIR / "Codebase"

DATA_DIR = IMPLEMENTATION_DIR / "Data"
EVALUATION_DIR = IMPLEMENTATION_DIR / "Evaluation" / "stage_01_golden_evaluation_dataset"
RESULTS_DIR = SCRIPT_DIR / "results"

PDF_PATH = DATA_DIR / "Final Constitution2.pdf"
EVALUATION_PATH = EVALUATION_DIR / "golden_eval.jsonl"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K = 5
TARGET_CHUNK_SIZE = 1000
OVERLAP_SIZE = 100
UPSERT_BATCH_SIZE = 100

# Existing Article-based baseline
EXISTING_ARTICLE_NAMESPACE = "stage05_A_article_based"

# Path to the BM25 model used when the original Article namespace was created
BM25_MODEL_PATH = CODEBASE_DIR / "bm25.json"

# Keep reranking disabled for every strategy. This isolates chunking effects.
CONFIGURATIONS = {
    "A_article_based": "Article-based",
    "B_fixed_1000": "Fixed-size 1000 characters, no overlap",
    "C_fixed_1000_overlap_100": "Fixed-size 1000 characters, 100 overlap",
    "D_recursive_1000_overlap_100": "Recursive character splitting",
    "E_paragraph_clause": "Paragraph/clause-based",
}

# Change this if the 60-query dataset is stored elsewhere.
# Example: EVALUATION_PATH = IMPLEMENTATION_DIR / "Evaluations" / "golden_eval.jsonl"


# ---------------------------------------------------------------------------
# 2. Fixed-size chunking without overlap
# ---------------------------------------------------------------------------

def chunk_fixed_size(text):
    """Split the full source text into non-overlapping character windows."""
    chunks = []

    for index, start in enumerate(range(0, len(text), TARGET_CHUNK_SIZE)):
        chunk_text = text[start:start + TARGET_CHUNK_SIZE].strip()
        if chunk_text:
            chunks.append({
                "text": chunk_text,
                "article_id": "",
                "chunk_index": index,
                "start_offset": start,
                "end_offset": start + len(chunk_text),
            })

    return chunks


# ---------------------------------------------------------------------------
# 3. Fixed-size chunking with overlap
# ---------------------------------------------------------------------------

def chunk_fixed_overlap(text):
    """Split into fixed windows while repeating the configured overlap."""
    chunks = []
    step_size = TARGET_CHUNK_SIZE - OVERLAP_SIZE

    for index, start in enumerate(range(0, len(text), step_size)):
        chunk_text = text[start:start + TARGET_CHUNK_SIZE].strip()
        if chunk_text:
            chunks.append({
                "text": chunk_text,
                "article_id": "",
                "chunk_index": index,
                "start_offset": start,
                "end_offset": min(start + TARGET_CHUNK_SIZE, len(text)),
            })
        if start + TARGET_CHUNK_SIZE >= len(text):
            break

    return chunks


# ---------------------------------------------------------------------------
# 4. Recursive character splitting
# ---------------------------------------------------------------------------

def chunk_recursive(text):
    """Prefer paragraph, line, sentence, then whitespace boundaries."""
    separators = ["\n\n", "\n", ". ", "; ", " ", ""]
    chunks = []
    start = 0
    chunk_index = 0

    while start < len(text):
        hard_end = min(start + TARGET_CHUNK_SIZE, len(text))
        if hard_end == len(text):
            end = hard_end
        else:
            end = -1
            window = text[start:hard_end]

            for separator in separators:
                if not separator:
                    candidate = hard_end
                else:
                    candidate = window.rfind(separator)
                    if candidate >= 0:
                        candidate += len(separator)
                        candidate += start

                if candidate > start:
                    end = candidate
                    break

            if end <= start:
                end = hard_end

        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append({
                "text": chunk_text,
                "article_id": "",
                "chunk_index": chunk_index,
                "start_offset": start,
                "end_offset": end,
            })
            chunk_index += 1

        if end >= len(text):
            break

        # Overlap is applied after selecting a natural boundary.
        next_start = max(start + 1, end - OVERLAP_SIZE)
        start = next_start

    return chunks


# ---------------------------------------------------------------------------
# 5. Paragraph/clause-based chunking
# ---------------------------------------------------------------------------

def chunk_paragraph_clause(text):
    """Group complete paragraphs/clauses without cutting them mid-unit."""
    units = [
        unit.strip()
        for unit in re.split(r"\n\s*\n", text)
        if unit.strip()
    ]

    chunks = []
    current_units = []
    current_length = 0
    chunk_index = 0
    current_start = None
    cursor = 0

    for unit in units:
        unit_start = text.find(unit, cursor)
        if unit_start < 0:
            unit_start = cursor
        unit_end = unit_start + len(unit)
        cursor = unit_end
        # Preserve an unusually long legal paragraph as one complete unit.
        if len(unit) > TARGET_CHUNK_SIZE:
            if current_units:
                chunks.append({
                    "text": "\n\n".join(current_units),
                    "article_id": "",
                    "chunk_index": chunk_index,
                    "start_offset": current_start,
                    "end_offset": unit_start,
                })
                chunk_index += 1
                current_units = []
                current_length = 0
                current_start = None

            chunks.append({
                "text": unit,
                "article_id": "",
                "chunk_index": chunk_index,
                "start_offset": unit_start,
                "end_offset": unit_end,
            })
            chunk_index += 1
            continue

        proposed_length = current_length + len(unit) + (2 if current_units else 0)
        if current_units and proposed_length > TARGET_CHUNK_SIZE:
            chunks.append({
                "text": "\n\n".join(current_units),
                "article_id": "",
                "chunk_index": chunk_index,
                "start_offset": current_start,
                "end_offset": unit_start,
            })
            chunk_index += 1
            current_units = [unit]
            current_length = len(unit)
            current_start = unit_start
        else:
            if not current_units:
                current_start = unit_start
            current_units.append(unit)
            current_length = proposed_length

    if current_units:
        chunks.append({
            "text": "\n\n".join(current_units),
            "article_id": "",
            "chunk_index": chunk_index,
            "start_offset": current_start,
            "end_offset": cursor,
        })

    return chunks


# ---------------------------------------------------------------------------
# 6. Load source text and evaluation queries
# ---------------------------------------------------------------------------

def load_data():
    """Read the Constitution PDF and JSONL evaluation dataset."""
    if not PDF_PATH.is_file():
        raise FileNotFoundError(f"Constitution PDF not found: {PDF_PATH}")
    if not EVALUATION_PATH.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found: {EVALUATION_PATH}")

    try:
        reader = PdfReader(str(PDF_PATH))
        source_text = "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )
    except Exception as exc:
        print(f"PDF extraction failed (load_data[evaluate_chunking.py]):\n{exc}")
        raise

    if not source_text.strip():
        raise ValueError("PDF extraction returned no usable text.")

    queries = []
    try:
        with EVALUATION_PATH.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON on line {line_number}: {exc}"
                    ) from exc

                query_text = item.get("query")
                if not isinstance(query_text, str) or not query_text.strip():
                    raise ValueError(
                        f"Missing or invalid query on line {line_number}."
                    )

                queries.append(item)
    except OSError as exc:
        print(f"Dataset loading failed (load_data[evaluate_chunking.py]):\n{exc}")
        raise

    if not queries:
        raise ValueError("Evaluation dataset contains no queries.")

    return source_text, queries


def clear_namespace_if_exists(pinecone_index, namespace):
    """Delete existing vectors from a namespace before a fresh upload."""

    try:
        index_stats = pinecone_index.describe_index_stats()
        existing_namespaces = index_stats.namespaces or {}

        if namespace in existing_namespaces:
            print(f"\nExisting namespace found: {namespace}")
            print(f"Deleting {existing_namespaces[namespace].vector_count} vectors...")

            pinecone_index.delete(
                delete_all=True,
                namespace=namespace
            )

            print(f"Namespace cleared: {namespace}")

        else:
            print(f"\nNamespace does not exist yet: {namespace}")

    except Exception as exc:
        print(
            f"Namespace cleanup failed "
            f"(clear_namespace_if_exists[evaluate_chunking.py]):\n{exc}"
        )
        raise


# ---------------------------------------------------------------------------
# 7. Generate vectors and upload one strategy
# ---------------------------------------------------------------------------

def generate_and_upload(chunks, configuration, model, pinecone_index):
    """Fit a strategy-specific BM25 model, embed chunks, and upsert records."""
    if not chunks:
        raise ValueError(f"No chunks generated for {configuration}.")

    namespace = f"stage05_{configuration}"
    clear_namespace_if_exists(
        pinecone_index=pinecone_index,
        namespace=namespace
    )
    texts = [chunk["text"] for chunk in chunks]
    bm25 = BM25Encoder()
    bm25.fit(texts)

    try:
        dense_vectors = model.encode(
            texts,
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True,
        )
    except Exception as exc:
        print(
            f"Embedding generation failed "
            f"(generate_and_upload[evaluate_chunking.py], {configuration}):\n{exc}"
        )
        raise

    records = []
    for index, chunk in enumerate(chunks):
        sparse_vector = bm25.encode_documents(chunk["text"])
        article_id = chunk.get("article_id", "")
        records.append({
            "id": str(uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"{configuration}:{index}:{chunk['text']}"
            )),
            "values": dense_vectors[index].tolist(),
            "sparse_values": sparse_vector,
            "metadata": {
                "text": chunk["text"],
                "article_id": article_id,
                "chunk_index": int(chunk.get("chunk_index", index)),
                "configuration": configuration,
            },
        })

    try:
        for batch_start in range(0, len(records), UPSERT_BATCH_SIZE):
            batch = records[batch_start:batch_start + UPSERT_BATCH_SIZE]

            pinecone_index.upsert(
                vectors=batch,
                namespace=namespace,
            )

        print(
            f"Successfully uploaded {len(records)} vectors "
            f"to namespace '{namespace}'."
        )

    except Exception as exc:
        print(
            f"Pinecone upload failed "
            f"(generate_and_upload[evaluate_chunking.py], {configuration}):\n{exc}"
        )
        raise

    return {
        "namespace": namespace,
        "bm25": bm25,
        "chunk_count": len(chunks),
    }


# ---------------------------------------------------------------------------
# 8. Retrieve and evaluate all strategies
# ---------------------------------------------------------------------------

def evaluate_retrieval(queries, strategy_data, model, pinecone_index):
    """Run hybrid top-5 retrieval and calculate provision-level Recall@5."""
    retrieval_results = []

    for query_number, query_item in enumerate(queries, start=1):
        query_id = str(query_item.get("query_id", query_number))
        query_text = query_item["query"].strip()

        # Accept common ground-truth shapes: list, comma-separated string,
        # or a dictionary containing provisions/articles/sources.
        ground_truth = query_item.get(
            "ground_truth",
            query_item.get("expected_provisions", query_item.get("expected_sources", [])),
        )
        if isinstance(ground_truth, dict):
            ground_truth = (
                ground_truth.get("provisions")
                or ground_truth.get("articles")
                or ground_truth.get("sources")
                or []
            )
        if isinstance(ground_truth, str):
            ground_truth = [
                value.strip()
                for value in re.split(r"[,;|]", ground_truth)
                if value.strip()
            ]
        if not isinstance(ground_truth, list):
            ground_truth = []

        expected = {
            str(value).strip().lower()
            for value in ground_truth
            if str(value).strip()
        }

        # Keep out-of-scope queries in the CSV, but do not mix them into
        # in-scope Recall@5.
        query_type = str(query_item.get("query_type", "")).lower()
        is_out_of_scope = (
            query_id.upper().startswith("C-")
            and query_id.upper() in {f"C-{number}" for number in range(51, 61)}
        ) or "out_of_scope" in query_type or "out-of-scope" in query_type

        query_vector = model.encode(
            query_text,
            convert_to_numpy=True,
        ).tolist()

        for configuration, data in strategy_data.items():
            started_at = time.perf_counter()
            sparse_query = data["bm25"].encode_queries(query_text)

            try:
                response = pinecone_index.query(
                    namespace=data["namespace"],
                    vector=query_vector,
                    sparse_vector=sparse_query,
                    top_k=TOP_K,
                    include_metadata=True,
                )
            except Exception as exc:
                print(
                    f"Retrieval failed "
                    f"(evaluate_retrieval[evaluate_chunking.py], "
                    f"{configuration}, query {query_id}):\n{exc}"
                )
                raise

            latency = time.perf_counter() - started_at
            matches = response.get("matches", [])

            retrieved_chunks = []
            retrieved_provisions = []
            seen_provisions = set()

            for match in matches:
                metadata = match.get("metadata") or {}
                article_id = str(metadata.get("article_id", "")).strip()
                text = str(metadata.get("text", ""))

                # For non-Article chunkers, derive Article labels from text.
                if not article_id:
                    article_match = re.search(
                        r"\bArticle\s+(\d+[A-Z]*)\b",
                        text,
                        flags=re.IGNORECASE,
                    )
                    if article_match:
                        article_id = f"Article {article_match.group(1)}"

                retrieved_chunks.append(text[:250])
                if article_id and article_id.lower() not in seen_provisions:
                    seen_provisions.add(article_id.lower())
                    retrieved_provisions.append(article_id)

            if expected and not is_out_of_scope:
                hits = len(expected.intersection(seen_provisions))
                recall = hits / len(expected)
            else:
                recall = ""

            retrieval_results.append({
                "query_id": query_id,
                "query_type": query_item.get("query_type", ""),
                "configuration": configuration,
                "query": query_text,
                "expected_provisions": "|".join(sorted(expected)),
                "retrieved_provisions": "|".join(retrieved_provisions),
                "retrieved_chunk_previews": " || ".join(retrieved_chunks),
                "recall_at_5": recall,
                "retrieval_latency_seconds": round(latency, 6),
                "is_out_of_scope": is_out_of_scope,
            })

    return retrieval_results


# ---------------------------------------------------------------------------
# 9. Calculate chunk statistics
# ---------------------------------------------------------------------------

def calculate_statistics(chunk_sets):
    """Calculate count and character-length statistics for each strategy."""
    statistics_rows = []

    for configuration, chunks in chunk_sets.items():
        sizes = [len(chunk["text"]) for chunk in chunks]
        statistics_rows.append({
            "configuration": configuration,
            "strategy": CONFIGURATIONS[configuration],
            "total_chunks": len(sizes),
            "average_chunk_size": round(statistics.mean(sizes), 2) if sizes else 0,
            "minimum_chunk_size": min(sizes) if sizes else 0,
            "maximum_chunk_size": max(sizes) if sizes else 0,
        })

    return statistics_rows


# ---------------------------------------------------------------------------
# 10. Save the two CSV deliverables
# ---------------------------------------------------------------------------

def save_results(statistics_rows, retrieval_rows):
    """Write chunk statistics and query-level retrieval results to CSV."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    statistics_path = RESULTS_DIR / "chunking_statistics.csv"
    retrieval_path = RESULTS_DIR / "chunking_retrieval_results.csv"

    try:
        with statistics_path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "configuration",
                    "strategy",
                    "total_chunks",
                    "average_chunk_size",
                    "minimum_chunk_size",
                    "maximum_chunk_size",
                ],
            )
            writer.writeheader()
            writer.writerows(statistics_rows)

        with retrieval_path.open("w", newline="", encoding="utf-8-sig") as file:
            fieldnames = [
                "query_id",
                "query_type",
                "configuration",
                "query",
                "expected_provisions",
                "retrieved_provisions",
                "retrieved_chunk_previews",
                "recall_at_5",
                "retrieval_latency_seconds",
                "is_out_of_scope",
            ]
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(retrieval_rows)
    except OSError as exc:
        print(f"CSV export failed (save_results[evaluate_chunking.py]):\n{exc}")
        raise

    print(f"\nSaved: {statistics_path}")
    print(f"Saved: {retrieval_path}")


def print_results(statistics_rows, retrieval_rows):
    """Print chunk statistics and retrieval evaluation results."""

    print("\n" + "=" * 80)
    print("CHUNKING STATISTICS")
    print("=" * 80)

    if statistics_rows:
        for row in statistics_rows:
            print("\n" + "-" * 60)
            for key, value in row.items():
                print(f"{key}: {value}")
    else:
        print("No chunk statistics available.")

    print("\n" + "=" * 80)
    print("RETRIEVAL EVALUATION RESULTS")
    print("=" * 80)

    if retrieval_rows:
        for row in retrieval_rows:
            print("\n" + "-" * 60)
            for key, value in row.items():
                print(f"{key}: {value}")
    else:
        print("No retrieval results available.")

    print("\n" + "=" * 80)
    print("MEAN RECALL@5 BY CONFIGURATION")
    print("=" * 80)

    for configuration in CONFIGURATIONS:
        values = [
            row["recall_at_5"]
            for row in retrieval_rows
            if row["configuration"] == configuration
            and row["recall_at_5"] != ""
        ]

        mean_recall = (
            statistics.mean(values)
            if values
            else float("nan")
        )

        print(f"{configuration}: {mean_recall:.4f}")


# ---------------------------------------------------------------------------
# 11. Orchestrate the experiment
# ---------------------------------------------------------------------------

def main():
    """Evaluate four new chunking strategies against the existing Article baseline."""

    try:
        if str(CODEBASE_DIR) not in sys.path:
            sys.path.insert(0, str(CODEBASE_DIR))

        try:
            from config import PINECONE_API_KEY, PINECONE_INDEX_NAME1
        except ImportError as exc:
            raise ImportError(
                "Could not import Pinecone credentials from config.py."
            ) from exc

        if not PINECONE_API_KEY or not PINECONE_INDEX_NAME1:
            raise ValueError("Pinecone API key or index name is empty.")

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

        # Load Constitution text and evaluation queries.
        source_text, queries = load_data()

        # Generate chunks for the four new configurations only.
        chunk_sets = {
            "B_fixed_1000": chunk_fixed_size(source_text),
            "C_fixed_1000_overlap_100": chunk_fixed_overlap(source_text),
            "D_recursive_1000_overlap_100": chunk_recursive(source_text),
            "E_paragraph_clause": chunk_paragraph_clause(source_text),
        }

        print("\nChunk counts:")
        for configuration, chunks in chunk_sets.items():
            print(f"  {configuration}: {len(chunks)}")

        # Load embedding model and connect to the existing Pinecone index.
        model = SentenceTransformer(EMBEDDING_MODEL_NAME)

        pinecone_client = Pinecone(api_key=PINECONE_API_KEY)
        pinecone_index = pinecone_client.Index(PINECONE_INDEX_NAME1)

        # Load the original BM25 model for the existing Article baseline.
        if not BM25_MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Existing BM25 model not found: {BM25_MODEL_PATH}"
            )

        try:
            article_bm25 = BM25Encoder().load(str(BM25_MODEL_PATH))
        except Exception as exc:
            print(
                f"BM25 model loading failed "
                f"(main[evaluate_chunking.py]):\n{exc}"
            )
            raise

        # Register the existing Article namespace without re-uploading it.
        strategy_data = {
            "A_article_based": {
                "namespace": EXISTING_ARTICLE_NAMESPACE,
                "bm25": article_bm25,
                "chunk_count": None,
            }
        }

        # Generate and upload only B, C, D and E.
        for configuration, chunks in chunk_sets.items():
            print(f"\nUploading {configuration}...")

            strategy_data[configuration] = generate_and_upload(
                chunks=chunks,
                configuration=configuration,
                model=model,
                pinecone_index=pinecone_index,
            )

        # Evaluate all five configurations, including the existing baseline.
        print("\nRunning retrieval evaluation...")

        retrieval_rows = evaluate_retrieval(
            queries=queries,
            strategy_data=strategy_data,
            model=model,
            pinecone_index=pinecone_index,
        )

        # Calculate statistics for the four newly generated configurations.
        statistics_rows = calculate_statistics(chunk_sets)

        # Print all results before attempting file export.
        print_results(statistics_rows, retrieval_rows)

        # Save results separately. Export failure should not hide terminal output.
        try:
            save_results(statistics_rows, retrieval_rows)
            print("\nResults successfully saved to CSV.")

        except PermissionError as exc:
            print(
                f"\nCSV export skipped because a file is locked or inaccessible. "
                f"Close the CSV in Excel and try exporting again. "
                f"(main[evaluate_chunking.py]):\n{exc}"
            )

        print("\nMean in-scope Recall@5:")

        for configuration in CONFIGURATIONS:
            values = [
                row["recall_at_5"]
                for row in retrieval_rows
                if row["configuration"] == configuration
                and row["recall_at_5"] != ""
            ]

            mean_recall = (
                statistics.mean(values)
                if values
                else float("nan")
            )

            print(f"  {configuration}: {mean_recall:.4f}")

        print("\nChunking evaluation completed.")

    except (FileNotFoundError, ImportError, TypeError, ValueError) as exc:
        print(
            f"Configuration/input error "
            f"(main[evaluate_chunking.py]):\n{exc}"
        )
        raise

    except Exception as exc:
        print(
            f"Chunking evaluation failed "
            f"(main[evaluate_chunking.py]):\n{exc}"
        )
        raise


if __name__ == "__main__":
    main()
