"""
Stage 2: Retrieval Evaluation and Hybrid-Search Ablation
Reports provision-level Recall@5, Recall@10, approximate MRR, latency,
and aggregate metrics for four retrieval configurations.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
import re
import statistics
import sys
import time
import threading
from pathlib import Path

import ollama
import httpx

IMPLEMENTATION_DIR = Path(__file__).resolve().parents[2]
CODEBASE_DIR = IMPLEMENTATION_DIR / "Codebase"
os.chdir(CODEBASE_DIR)

if not (CODEBASE_DIR / "retrieval.py").is_file():
    raise FileNotFoundError(
        f"Could not find retrieval.py at: {CODEBASE_DIR / 'retrieval.py'}"
    )

sys.path.insert(0, str(CODEBASE_DIR))

import retrieval
from config import OLLAMA_MODEL

# Four query workers provide parallel retrieval and up to four
# concurrent Ollama judgments without creating an excessive local load.
MAX_PARALLEL_WORKERS = 1

OLLAMA_TIMEOUT_SECONDS = 1200
OLLAMA_MAX_GENERATION_TOKENS = 256
OLLAMA_KEEP_ALIVE = "10m"

OLLAMA_CLIENT = ollama.Client(
    host="http://localhost:11434",
    timeout=httpx.Timeout(OLLAMA_TIMEOUT_SECONDS),
)

# Preserve Cohere's existing 7-second request spacing across threads.
COHERE_MIN_INTERVAL_SECONDS = 7.0
COHERE_REQUEST_LOCK = threading.Lock()
LAST_COHERE_REQUEST_TIME = 0.0

# Shared cache is accessed by multiple query workers.
CACHE_LOCK = threading.Lock()
CACHE_IN_FLIGHT = {}
CACHE_ERRORS = {}

EMPTY_JUDGMENT_RETRIES = 2
EMPTY_JUDGMENT_RETRY_DELAY_SECONDS = 1.0


class EmptyJudgmentError(ValueError):
    """Raised when Ollama repeatedly returns an empty judgment."""

class InvalidJudgmentError(ValueError):
    """Raised when an Ollama judgment has invalid JSON or an invalid schema."""

TOP_K = 20
RECALL_K = (5, 10)

JUDGE_TOP_K = 10
JUDGE_PROMPT_VERSION = "v3-ollama-filter-unexpected-provisions"

CONFIGURATIONS = (
    ("dense_only", "dense", False),
    ("sparse_only", "sparse", False),
    ("hybrid_only", "hybrid", False),
    ("hybrid_reranked", "hybrid", True),
)


def validate_ollama_model():
    """Validate the local Ollama model configuration."""

    if not isinstance(OLLAMA_MODEL, str) or not OLLAMA_MODEL.strip():
        raise ValueError(
            "OLLAMA_MODEL is missing or invalid in config.py."
        )

    return OLLAMA_MODEL



def load_judgment_cache(cache_path):
    """Load previously saved LLM judgments from a JSON file."""

    cache_path = Path(cache_path)

    if not cache_path.exists():
        return {}

    try:
        with cache_path.open("r", encoding="utf-8") as file:
            cache = json.load(file)

    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in relevance cache: {cache_path}"
        ) from exc

    if not isinstance(cache, dict):
        raise ValueError(
            f"Relevance cache must contain a JSON object: {cache_path}"
        )

    return cache


def generate_judgment_cache_key(query, expected_provisions, chunk):
    """Generate a unique key for a query, its expected provisions, and a chunk."""

    chunk_id = chunk.get("id")
    text = chunk_text(chunk)

    cache_data = {
        "query": query.strip(),
        "expected_provisions": sorted(
            normalize_provision(p) for p in expected_provisions
        ),
        "chunk_id": str(chunk_id) if chunk_id is not None else None,
        "chunk_text": text.strip(),
        "model": OLLAMA_MODEL,
        "prompt_version": JUDGE_PROMPT_VERSION,
    }

    # Converts this info into fixed length identifier
    serialized_data = json.dumps(
        cache_data,
        sort_keys=True,
        ensure_ascii=False,
    )

    return hashlib.sha256(
        serialized_data.encode("utf-8")
    ).hexdigest()



def judge_chunk_relevance(model, query, expected_provisions, chunk):
    """Use Ollama to judge chunk relevance with retries and strict validation."""

    text = chunk_text(chunk)

    system_prompt = """
You are an evaluator for a legal document retrieval system.

Your task is to judge whether a retrieved legal document chunk is
relevant to the user's query and supports any of the expected
legal provisions.

Rules:
1. Judge actual legal meaning, not just matching article numbers.
2. A chunk is relevant only if it provides useful information
   for answering the query and supports at least one expected provision.
3. Merely mentioning a provision is insufficient.
4. A chunk may support multiple expected provisions.
5. Select provisions only from the supplied expected provisions.
6. If no expected provision is supported:
   - is_relevant must be false.
   - supported_provisions must be an empty array.

Return ONLY valid JSON with exactly these fields:

{
    "is_relevant": true,
    "supported_provisions": ["Article 19(2)"],
    "reason": "Brief explanation of the supporting legal information."
}

Requirements:
- is_relevant must be a JSON boolean.
- supported_provisions must be an array of strings.
- reason must be a non-empty string.
- All three fields are mandatory.
"""

    user_prompt = json.dumps(
        {
            "query": query,
            "expected_provisions": expected_provisions,
            "retrieved_chunk": text,
        },
        ensure_ascii=False,
    )

    max_attempts = EMPTY_JUDGMENT_RETRIES + 1
    judgment = None
    last_validation_error = None
    previous_response = None

    for attempt in range(1, max_attempts + 1):
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        # Ask Ollama to correct its previous malformed response.
        if previous_response is not None:
            messages.extend([
                {
                    "role": "assistant",
                    "content": previous_response,
                },
                {
                    "role": "user",
                    "content": (
                        "Your previous response was invalid. "
                        "Return the complete corrected JSON object. "
                        "Do not omit any required fields. "
                        "The reason field must contain a non-empty string. "
                        "Return JSON only."
                    ),
                },
            ])

        try:
            print(
                f"OLLAMA REQUEST | attempt={attempt}/{max_attempts} "
                f"| model={model}",
                flush=True,
            )

            ollama_start = time.perf_counter()

            response = OLLAMA_CLIENT.chat(
                model=model,
                messages=messages,
                format="json",
                options={
                    "temperature": 0,
                    "num_predict": OLLAMA_MAX_GENERATION_TOKENS,
                },
                keep_alive=OLLAMA_KEEP_ALIVE,
            )

            ollama_seconds = time.perf_counter() - ollama_start

            response_message = response.get("message", {})
            response_text = response_message.get("content")

            if not isinstance(response_text, str) or not response_text.strip():
                raise EmptyJudgmentError(
                    "Ollama returned an empty relevance judgment."
                )

            previous_response = response_text

            try:
                parsed_judgment = json.loads(response_text)
            except json.JSONDecodeError as exc:
                raise InvalidJudgmentError(
                    "Ollama returned invalid JSON."
                ) from exc

            if not isinstance(parsed_judgment, dict):
                raise InvalidJudgmentError(
                    "Ollama judgment must be a JSON object."
                )

            required_fields = {
                "is_relevant",
                "supported_provisions",
                "reason",
            }

            missing_fields = required_fields - parsed_judgment.keys()

            if missing_fields:
                raise InvalidJudgmentError(
                    f"Ollama judgment is missing required fields: "
                    f"{missing_fields}"
                )

            is_relevant = parsed_judgment["is_relevant"]
            supported_provisions = parsed_judgment["supported_provisions"]
            reason = parsed_judgment["reason"]

            if not isinstance(is_relevant, bool):
                raise InvalidJudgmentError(
                    "'is_relevant' must be a boolean."
                )

            if not isinstance(supported_provisions, list):
                raise InvalidJudgmentError(
                    "'supported_provisions' must be a list."
                )

            if not all(
                isinstance(provision, str)
                for provision in supported_provisions
            ):
                raise InvalidJudgmentError(
                    "Every supported provision must be a string."
                )

            if not isinstance(reason, str) or not reason.strip():
                raise InvalidJudgmentError(
                    "'reason' must be a non-empty string."
                )

            judgment = parsed_judgment

            print(
                f"OLLAMA RESPONSE | duration={ollama_seconds:.2f}s "
                f"| validation=passed",
                flush=True,
            )

            break

        except (EmptyJudgmentError, InvalidJudgmentError) as exc:
            last_validation_error = exc

            print(
                f"Invalid Ollama judgment "
                f"(attempt {attempt}/{max_attempts}): {exc}",
                file=sys.stderr,
                flush=True,
            )

            if attempt == max_attempts:
                break

            time.sleep(
                EMPTY_JUDGMENT_RETRY_DELAY_SECONDS * attempt
            )

        except Exception as exc:
            print(
                f"Ollama request failed "
                f"(judge_chunk_relevance[evaluate_retrieval.py]):\n{exc}",
                file=sys.stderr,
                flush=True,
            )
            raise

    if judgment is None:
        if isinstance(last_validation_error, EmptyJudgmentError):
            raise last_validation_error

        raise InvalidJudgmentError(
            f"Failed to obtain a valid Ollama judgment after "
            f"{max_attempts} attempts. Last error: "
            f"{last_validation_error}"
        ) from last_validation_error

    is_relevant = judgment["is_relevant"]
    supported_provisions = judgment["supported_provisions"]
    reason = judgment["reason"]

    # Match returned provisions to the exact expected labels.
    expected_lookup = {
        normalize_provision(provision): provision
        for provision in expected_provisions
    }

    validated_provisions = []
    unexpected_provisions = []

    for provision in supported_provisions:
        normalized = normalize_provision(provision)

        if normalized not in expected_lookup:
            unexpected_provisions.append(provision)
            continue

        canonical_provision = expected_lookup[normalized]

        if canonical_provision not in validated_provisions:
            validated_provisions.append(canonical_provision)

    if unexpected_provisions:
        reason = (
            reason.strip()
            + " Ignored provision(s) not present in ground truth: "
            + ", ".join(unexpected_provisions)
            + "."
        )

    if is_relevant and not validated_provisions:
        is_relevant = False
        reason = (
            reason.strip()
            + " Treated as irrelevant for scoring because no expected "
            "ground-truth provision was identified."
        )

    if not is_relevant:
        validated_provisions = []

    return {
        "is_relevant": is_relevant,
        "supported_provisions": validated_provisions,
        "reason": reason.strip(),
    }


def get_cached_judgment(
    model,
    query,
    expected_provisions,
    chunk,
    judgment_cache,
    cache_path,
):
    """Return cached judgments and safely coordinate concurrent requests."""

    cache_key = generate_judgment_cache_key(
        query,
        expected_provisions,
        chunk,
    )

    # Check the cache and register exactly one owner for each missing key.
    with CACHE_LOCK:
        cached_judgment = judgment_cache.get(cache_key)

        if cached_judgment is not None:
            return cached_judgment, True, False

        pending_event = CACHE_IN_FLIGHT.get(cache_key)

        if pending_event is None:
            pending_event = threading.Event()
            CACHE_IN_FLIGHT[cache_key] = pending_event
            CACHE_ERRORS.pop(cache_key, None)
            is_owner = True
        else:
            is_owner = False

    # Another worker is already generating this exact judgment.
    if not is_owner:
        pending_event.wait()

        with CACHE_LOCK:
            cached_judgment = judgment_cache.get(cache_key)
            cached_error = CACHE_ERRORS.get(cache_key)

        if cached_judgment is not None:
            return cached_judgment, True, False

        if isinstance(
                cached_error,
                (EmptyJudgmentError, InvalidJudgmentError),
        ):
            return None, False, True

        if cached_error is not None:
            raise RuntimeError(
                f"Concurrent relevance judgment failed for cache key {cache_key}."
            ) from cached_error

        raise RuntimeError(
            f"Judgment completed without a cached result for {cache_key}."
        )

    # This worker owns the request.
    try:
        judgment = judge_chunk_relevance(
            model=model,
            query=query,
            expected_provisions=expected_provisions,
            chunk=chunk,
        )

        with CACHE_LOCK:
            judgment_cache[cache_key] = judgment

            save_judgment_cache(
                cache=judgment_cache,
                cache_path=cache_path,
            )

            CACHE_ERRORS.pop(cache_key, None)
            CACHE_IN_FLIGHT.pop(cache_key, None)
            pending_event.set()

        return judgment, False, False

    except (EmptyJudgmentError, InvalidJudgmentError) as exc:
        # Do not cache failed judgments.
        with CACHE_LOCK:
            CACHE_ERRORS[cache_key] = exc
            CACHE_IN_FLIGHT.pop(cache_key, None)
            pending_event.set()

        print(
            f"SKIPPING FAILED JUDGMENT | query={query[:60]!r} "
            f"| chunk_id={chunk.get('id')}",
            file=sys.stderr,
            flush=True,
        )

        return None, False, True

    except Exception as exc:
        # Release waiting workers, but do not hide unexpected errors.
        with CACHE_LOCK:
            CACHE_ERRORS[cache_key] = exc
            CACHE_IN_FLIGHT.pop(cache_key, None)
            pending_event.set()

        raise


def save_judgment_cache(cache, cache_path):
    """Save judgments safely so interrupted runs do not corrupt the cache."""

    cache_path = Path(cache_path)
    temporary_path = cache_path.with_suffix(".tmp")

    try:
        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(cache, file, ensure_ascii=False, indent=2)

        temporary_path.replace(cache_path)

    except OSError as exc:
        print(
            f"Failed to save relevance cache "
            f"(save_judgment_cache[evaluation.py]):\n{exc}",
            file=sys.stderr,
        )
        raise


def load_jsonl(dataset_path):
    records = []
    with Path(dataset_path).open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{dataset_path}, line {line_number}: invalid JSONL. "
                    "Each line must contain one complete JSON object."
                ) from exc
            missing = [key for key in ("query_id", "query", "ground_truth") if key not in record]
            if missing:
                raise ValueError(f"{dataset_path}, line {line_number}: missing fields {missing}")
            if not isinstance(record["query"], str) or not isinstance(record["ground_truth"], dict):
                raise ValueError(f"{dataset_path}, line {line_number}: invalid query/ground_truth types")
            records.append(record)
    if not records:
        raise ValueError(f"No evaluation records found in {dataset_path}")
    return records


def search_candidates(dense_vector, sparse_vector, mode):
    index = retrieval.connect_to_pinecone()
    if mode == "dense":
        response = index.query(vector=dense_vector, top_k=TOP_K, include_metadata=True)
    elif mode == "sparse":
        # A zero dense vector is used to neutralize dense scoring for this ablation.
        dummy_vector = [0.0] * len(dense_vector)
        response = index.query(
            vector=dummy_vector, sparse_vector=sparse_vector,
            top_k=TOP_K, include_metadata=True
        )
    elif mode == "hybrid":
        response = index.query(
            vector=dense_vector, sparse_vector=sparse_vector,
            top_k=TOP_K, include_metadata=True
        )
    else:
        raise ValueError(f"Unknown retrieval mode: {mode}")
    return response["matches"]


def chunk_text(match):
    text = (match.get("metadata") or {}).get("text")
    if not isinstance(text, str):
        raise ValueError("Retrieved match is missing string metadata['text'].")
    return text

def rerank_top_n(query, candidates, top_n=10):
    """
    Evaluation-only version of rerank_results().
    Uses the same Cohere model but lets the evaluator choose top_n.
    """
    if not isinstance(query, str):
        raise TypeError("Query must be a string.")

    if not isinstance(candidates, list):
        raise TypeError("Candidates must be a list.")

    if not candidates:
        return []

    co = retrieval.connect_to_cohere()

    documents = [chunk_text(match) for match in candidates]

    reranked = co.rerank(
        query=query,
        documents=documents,
        top_n=min(top_n, len(documents)),
        model="rerank-v3.5",
    )

    return [candidates[result.index] for result in reranked.results]

def retrieve_ranked_chunks(query, mode, rerank):
    """Return ranked matches and separate retrieval/reranking durations."""

    # Stage 1: Retrieve the initial candidates.
    retrieval_start = time.perf_counter()

    dense_vector, sparse_vector = retrieval.generate_query_vectors(query)
    candidates = search_candidates(dense_vector, sparse_vector, mode)

    retrieval_seconds = time.perf_counter() - retrieval_start

    # Dense-only, sparse-only, and hybrid-only retain their original rankings.
    if not rerank:
        return candidates, retrieval_seconds, 0.0

    # This evaluation only tests reranking on hybrid retrieval.
    if mode != "hybrid":
        raise ValueError("This experiment only reranks hybrid candidates.")

    # Stage 2: Rerank the candidates and retain the top 10.
    # Keep Cohere calls spaced across all worker threads. Sleeping inside
    # each worker independently would cause simultaneous bursts.
    global LAST_COHERE_REQUEST_TIME
    with COHERE_REQUEST_LOCK:
        elapsed = time.monotonic() - LAST_COHERE_REQUEST_TIME
        wait_seconds = max(0.0, COHERE_MIN_INTERVAL_SECONDS - elapsed)
        if wait_seconds:
            time.sleep(wait_seconds)

        # Exclude rate-limit waiting from the measured Cohere API latency,
        # matching the previous evaluation's latency definition.
        rerank_start = time.perf_counter()
        ranked_matches = rerank_top_n(
            query=query,
            candidates=candidates,
            top_n=max(RECALL_K),
        )
        LAST_COHERE_REQUEST_TIME = time.monotonic()

    rerank_seconds = time.perf_counter() - rerank_start

    return ranked_matches, retrieval_seconds, rerank_seconds


def normalize_provision(provision):
    value = provision.lower().strip().replace("article", "")
    return value.replace(" ", "").replace("—", "-").replace("–", "-").replace(".", "")


def normalize_provision(provision):
    """Normalize provision labels for comparison."""

    value = provision.lower().strip().replace("article", "")

    return (
        value.replace(" ", "")
        .replace("—", "-")
        .replace("–", "-")
        .replace(".", "")
    )


def query_scoring_status(record):
    query_types = record.get("query_type", [])
    provisions = record.get("ground_truth", {}).get("provisions", [])

    if "ambiguous" in query_types:
        return False, "Not scored (ambiguous query)"
    if not provisions:
        return False, "Not scored (no required provisions)"

    return True, ""


def score_ranked_results(
    record,
    ranked_matches,
    judge_model,
    judgment_cache,
    cache_path,
):
    """
    Calculate retrieval metrics while tracking incomplete relevance judgments.

    Failed judgments retain their original ranks and make affected metrics
    incomplete rather than being treated as irrelevant chunks.
    """

    provisions = record.get("ground_truth", {}).get("provisions", [])

    is_scored, skip_reason = query_scoring_status(record)

    if not is_scored:
        return {
            "scored": False,
            "evaluation_complete": False,
            "skip_reason": skip_reason,
            "expected": provisions,
            "found_at_5": [],
            "missing_at_5": [],
            "found_at_10": [],
            "missing_at_10": [],
            "recall_at_5": None,
            "recall_at_10": None,
            "precision_at_5": None,
            "precision_at_10": None,
            "mrr_at_10": None,
            "first_relevant_rank": None,
            "retrieval_label": skip_reason,
            "judgments": [],
            "cache_hits": 0,
            "cache_misses": 0,
            "judgment_failures": 0,
        }

    judgments = []
    cache_hits = 0
    cache_misses = 0
    judgment_failures = 0

    # Keep one judgment entry per retrieved chunk to preserve ranking.
    for match in ranked_matches[:JUDGE_TOP_K]:

        judgment, cache_hit, failed = get_cached_judgment(
            model=judge_model,
            query=record["query"],
            expected_provisions=provisions,
            chunk=match,
            judgment_cache=judgment_cache,
            cache_path=cache_path,
        )

        judgments.append(judgment)

        if failed:
            judgment_failures += 1
        elif cache_hit:
            cache_hits += 1
        else:
            cache_misses += 1

    found_by_k = {}
    missing_by_k = {}
    recall_by_k = {}
    precision_by_k = {}

    # Calculate metrics only when every judgment in the relevant
    # ranking range is available.
    for k in RECALL_K:
        top_k_judgments = judgments[:k]
        complete_at_k = all(
            judgment is not None for judgment in top_k_judgments
        )

        found = []

        for provision in provisions:
            provision_found = any(
                judgment is not None
                and judgment["is_relevant"]
                and provision in judgment["supported_provisions"]
                for judgment in top_k_judgments
            )

            if provision_found:
                found.append(provision)

        found_by_k[k] = found

        if complete_at_k:
            missing_by_k[k] = [
                provision
                for provision in provisions
                if provision not in found
            ]
            recall_by_k[k] = len(found) / len(provisions)
        else:
            # Missing provisions cannot be established from incomplete labels.
            missing_by_k[k] = []
            recall_by_k[k] = None

        precision_by_k[k] = (
            sum(judgment["is_relevant"] for judgment in top_k_judgments)
            / len(top_k_judgments)
            if complete_at_k and top_k_judgments
            else None
        )

    # MRR is incomplete if any of the top-10 judgments failed.
    top_10_complete = all(
        judgment is not None for judgment in judgments[:10]
    )

    first_relevant_rank = None

    if top_10_complete:
        first_relevant_rank = next(
            (
                rank
                for rank, judgment in enumerate(judgments[:10], start=1)
                if judgment["is_relevant"]
            ),
            None,
        )

    mrr_at_10 = (
        1.0 / first_relevant_rank
        if first_relevant_rank is not None
        else 0.0
        if top_10_complete
        else None
    )

    evaluation_complete = judgment_failures == 0

    if not evaluation_complete:
        label = "Incomplete (judgment failures)"
    else:
        found5 = found_by_k[5]

        label = (
            "Good"
            if len(found5) == len(provisions)
            else "Partial"
            if found5
            else "Poor"
        )

    return {
        "scored": True,
        "evaluation_complete": evaluation_complete,
        "skip_reason": "",
        "expected": provisions,
        "found_at_5": found_by_k[5],
        "missing_at_5": missing_by_k[5],
        "found_at_10": found_by_k[10],
        "missing_at_10": missing_by_k[10],
        "recall_at_5": recall_by_k[5],
        "recall_at_10": recall_by_k[10],
        "precision_at_5": precision_by_k[5],
        "precision_at_10": precision_by_k[10],
        "mrr_at_10": mrr_at_10,
        "first_relevant_rank": first_relevant_rank,
        "retrieval_label": label,
        "judgments": judgments,
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "judgment_failures": judgment_failures,
    }


def process_configuration(
    record, config, mode, rerank, judge_model, judgment_cache, cache_path
):
    """Evaluate one query under one retrieval configuration."""
    result_rows = []
    context_rows = []
    query_id, query = str(record["query_id"]), record["query"]
    print(f"\n[{query_id}] {config}", flush=True)
    print(f"  Running {config}...", flush=True)

    total_start = time.perf_counter()

    ranked_matches, retrieval_seconds, rerank_seconds = retrieve_ranked_chunks(
        query,
        mode,
        rerank,
    )

    total_seconds = time.perf_counter() - total_start

    scores = score_ranked_results(
        record=record,
        ranked_matches=ranked_matches,
        judge_model=judge_model,
        judgment_cache=judgment_cache,
        cache_path=cache_path,
    )
    expected = scores["expected"]

    row = {
        "query_id": query_id,
        "configuration": config,
        "scored": scores["scored"],
        "retrieved_count": len(ranked_matches),

        "expected_provisions": "; ".join(expected),
        "found_provisions_at_5": "; ".join(scores["found_at_5"]),
        "missing_provisions_at_5": "; ".join(scores["missing_at_5"]),
        "found_provisions_at_10": "; ".join(scores["found_at_10"]),
        "missing_provisions_at_10": "; ".join(scores["missing_at_10"]),

        "recall_at_5": (
            "" if scores["recall_at_5"] is None
            else round(scores["recall_at_5"] * 100, 2)
        ),
        "recall_at_10": (
            "" if scores["recall_at_10"] is None
            else round(scores["recall_at_10"] * 100, 2)
        ),
        "precision_at_5": (
            "" if scores["precision_at_5"] is None
            else round(scores["precision_at_5"] * 100, 2)
        ),
        "precision_at_10": (
            "" if scores["precision_at_10"] is None
            else round(scores["precision_at_10"] * 100, 2)
        ),
        "mrr_at_10": (
            "" if scores["mrr_at_10"] is None
            else round(scores["mrr_at_10"] * 100, 2)
        ),

        "first_relevant_rank": (
            "" if scores["first_relevant_rank"] is None
            else scores["first_relevant_rank"]
        ),

        "retrieval_label": scores["retrieval_label"],

        "cache_hits": scores["cache_hits"],
        "cache_misses": scores["cache_misses"],

        "retrieval_latency_seconds": round(retrieval_seconds, 6),
        "rerank_latency_seconds": round(rerank_seconds, 6),
        "total_latency_seconds": round(total_seconds, 6),
    }
    result_rows.append(row)

    formatted_contexts = []

    for idx, match in enumerate(ranked_matches):
        judgment = (
            scores["judgments"][idx]
            if idx < len(scores["judgments"])
            else None
        )

        formatted_contexts.append({
            "rank": idx + 1,
            "chunk_id": match.get("id"),
            "text": chunk_text(match).strip(),
            "is_relevant": (
                judgment["is_relevant"] if judgment else None
            ),
            "supported_provisions": (
                judgment["supported_provisions"] if judgment else []
            ),
            "relevance_reason": (
                judgment["reason"] if judgment else None
            ),
        })

    context_rows.append({
        "query_id": query_id,
        "configuration": config,
        "scored": scores["scored"],
        "skip_reason": scores["skip_reason"],
        "retrieval_label": scores["retrieval_label"],

        "recall_at_5": scores["recall_at_5"],
        "recall_at_10": scores["recall_at_10"],
        "precision_at_5": scores["precision_at_5"],
        "precision_at_10": scores["precision_at_10"],
        "mrr_at_10": scores["mrr_at_10"],
        "first_relevant_rank": scores["first_relevant_rank"],

        "cache_hits": scores["cache_hits"],
        "cache_misses": scores["cache_misses"],

        "retrieval_latency_seconds": retrieval_seconds,
        "rerank_latency_seconds": rerank_seconds,
        "total_latency_seconds": total_seconds,

        "query": query,

        "provisions_summary": {
            "expected": expected,
            "found_at_5": scores["found_at_5"],
            "missing_at_5": scores["missing_at_5"],
            "found_at_10": scores["found_at_10"],
            "missing_at_10": scores["missing_at_10"],
        },

        "retrieved_results": formatted_contexts,
    })

    r5 = (
        "N/A" if scores["recall_at_5"] is None
        else f"{scores['recall_at_5'] * 100:.2f}%"
    )

    r10 = (
        "N/A" if scores["recall_at_10"] is None
        else f"{scores['recall_at_10'] * 100:.2f}%"
    )

    p5 = (
        "N/A" if scores["precision_at_5"] is None
        else f"{scores['precision_at_5'] * 100:.2f}%"
    )

    p10 = (
        "N/A" if scores["precision_at_10"] is None
        else f"{scores['precision_at_10'] * 100:.2f}%"
    )

    mrr = (
        "N/A" if scores["mrr_at_10"] is None
        else f"{scores['mrr_at_10'] * 100:.2f}%"
    )

    print(
        f"    chunks={len(ranked_matches)}, "
        f"Recall@5={r5}, Recall@10={r10}, "
        f"Precision@5={p5}, Precision@10={p10}, "
        f"MRR@10={mrr}, "
        f"cache_hits={scores['cache_hits']}, "
        f"cache_misses={scores['cache_misses']}, "
        f"latency={total_seconds:.3f}s, "
        f"label={scores['retrieval_label']}"
    )
    return result_rows[0], context_rows[0]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_dataset = (
        IMPLEMENTATION_DIR / "Evaluation" / "stage_01_golden_evaluation_dataset" / "golden_eval.jsonl"
    )
    default_output_dir = (
        IMPLEMENTATION_DIR / "Evaluation" / "stage_02_retrieval_evaluation" / "results"
    )
    parser.add_argument("--dataset", default=str(default_dataset), help="Path to strict JSONL golden dataset.")
    parser.add_argument("--output-dir", default=str(default_output_dir), help="Directory for evaluation outputs.")
    args = parser.parse_args()

    records = load_jsonl(args.dataset)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cache_path = output_dir / "relevance_cache.json"

    judge_model = validate_ollama_model()
    judgment_cache = load_judgment_cache(cache_path)

    result_rows, context_rows = [], []

    print(f"Loaded {len(judgment_cache)} cached judgments.")

    # Warm up embedding generation and Pinecone before measuring latency.
    print("Warming up retrieval components...", flush=True)

    warmup_query = records[0]["query"]

    dense_vector, sparse_vector = retrieval.generate_query_vectors(
        warmup_query
    )

    search_candidates(
        dense_vector,
        sparse_vector,
        mode="dense",
    )

    print("Warm-up complete. Starting evaluation.\n", flush=True)

    # Run all query/configuration combinations through one bounded worker pool.
    jobs = [
        (record, config, mode, rerank)
        for record in records
        for config, mode, rerank in CONFIGURATIONS
    ]

    result_rows, context_rows = [], []
    print(
        f"Starting {len(records)} queries × {len(CONFIGURATIONS)} configurations "
        f"({len(jobs)} jobs) with {MAX_PARALLEL_WORKERS} parallel workers...",
        flush=True,
    )

    with ThreadPoolExecutor(max_workers=MAX_PARALLEL_WORKERS) as executor:
        futures = {
            executor.submit(
                process_configuration,
                record,
                config,
                mode,
                rerank,
                judge_model,
                judgment_cache,
                cache_path,
            ): (record, config)
            for record, config, mode, rerank in jobs
        }

        for completed_count, future in enumerate(as_completed(futures), start=1):
            record, config = futures[future]
            try:
                result_row, context_row = future.result()
            except Exception as exc:
                print(
                    f"Query {record.get('query_id')} / {config} failed: {exc}",
                    file=sys.stderr,
                )
                raise

            result_rows.append(result_row)
            context_rows.append(context_row)
            print(
                f"Completed {completed_count}/{len(jobs)} jobs "
                f"(query_id={record.get('query_id')}, configuration={config}).",
                flush=True,
            )

    result_rows.sort(key=lambda row: (str(row["query_id"]), row["configuration"]))
    context_rows.sort(key=lambda row: (str(row["query_id"]), row["configuration"]))

    csv_path = output_dir / "retrieval_results.csv"
    fields = [
        "query_id",
        "configuration",
        "scored",
        "retrieved_count",

        "expected_provisions",
        "found_provisions_at_5",
        "missing_provisions_at_5",
        "found_provisions_at_10",
        "missing_provisions_at_10",

        "recall_at_5",
        "recall_at_10",
        "precision_at_5",
        "precision_at_10",
        "mrr_at_10",
        "first_relevant_rank",

        "retrieval_label",
        "cache_hits",
        "cache_misses",

        "retrieval_latency_seconds",
        "rerank_latency_seconds",
        "total_latency_seconds",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result_rows)

    aggregate_rows = aggregate_by_configuration(result_rows)
    aggregate_path = output_dir / "retrieval_aggregate_results.csv"
    aggregate_fields = [
        "configuration",
        "queries_scored",

        "mean_recall_at_5",
        "mean_recall_at_10",
        "mean_precision_at_5",
        "mean_precision_at_10",
        "mean_mrr_at_10",

        "perfect_recall_at_5_queries",
        "perfect_recall_at_10_queries",

        "mean_retrieval_latency_seconds",
        "mean_rerank_latency_seconds",
        "mean_total_latency_seconds",
    ]

    with aggregate_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=aggregate_fields)
        writer.writeheader()

        for row in aggregate_rows:
            writer.writerow({
                key: round(value, 2) if isinstance(value, float) else value
                for key, value in row.items()
            })

    contexts_path = output_dir / "retrieved_contexts.jsonl"
    with contexts_path.open("w", encoding="utf-8") as file:
        for row in context_rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("\nEvaluation complete.")
    print(f"Per-query results CSV: {csv_path}")
    print(f"Aggregate results CSV: {aggregate_path}")
    print(f"Retrieved contexts JSONL: {contexts_path}")
    print(
        "\nMetric notes:\n"
        "- Recall@5 and Recall@10 measure the proportion of expected "
        "provisions supported by relevant retrieved chunks.\n"
        "- Precision@5 measures the proportion of relevant chunks "
        "among the first five retrieved chunks.\n"
        "- Precision@10 measures the proportion of relevant chunks "
        "among the first ten retrieved chunks.\n"
        "- MRR@10 measures the reciprocal rank of the first relevant "
        "chunk within the top 10.\n"
        "- Relevance judgments are generated locally by Ollama using the "
        "query and expected provisions.\n"
        "- Python calculates all evaluation metrics from the "
        "LLM judgments.\n"
        "- JSON caching avoids repeating judgments for the same "
        "query and chunk.\n"
        "- Retrieval latency includes query-vector generation and "
        "Pinecone search.\n"
        "- Reranking latency measures the reranking stage.\n"
        "- Total latency measures retrieval and reranking, "
        "excluding LLM evaluation overhead.\n"
    )
    print(f"Relevance judgment cache: {cache_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nEvaluation failed: {exc}", file=sys.stderr)
        raise
