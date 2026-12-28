"""
Run a JSONL golden evaluation dataset through Project 6's real RAG pipeline.

Run from the project root:
    python evaluation_runner.py --input golden_eval.jsonl --output golden_eval_with_runs.jsonl

The runner intentionally bypasses application caches and conversation memory so
each query is evaluated independently against fresh retrieval and generation.
"""

import argparse
import json
import logging
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import groq
import llm
from retrieval import get_context


# Primary Groq model followed by the two requested fallback models.
GROQ_MODELS = (
    llm.GROQ_MODEL,
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
)

DEFAULT_REQUEST_DELAY = 2.0
DEFAULT_RATE_LIMIT_DELAY = 8.0
MAX_OUTPUT_TOKENS = 4096

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("golden_eval_runner")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load and validate JSONL evaluation records."""
    records: list[dict[str, Any]] = []

    try:
        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON at {path}, line {line_number}: {exc}"
                    ) from exc

                if not isinstance(record, dict):
                    raise ValueError(
                        f"Record at line {line_number} must be a JSON object."
                    )

                query_id = record.get("query_id")
                query = record.get("query")

                if not isinstance(query_id, str) or not query_id.strip():
                    raise ValueError(
                        f"Missing or invalid query_id at line {line_number}."
                    )

                if not isinstance(query, str) or not query.strip():
                    raise ValueError(
                        f"Missing or invalid query at line {line_number}."
                    )

                if not isinstance(record.get("ground_truth"), dict):
                    raise ValueError(
                        f"Missing or invalid ground_truth for {query_id}."
                    )

                runs = record.setdefault("runs", [])
                if not isinstance(runs, list):
                    raise ValueError(f"'runs' must be a list for {query_id}.")

                records.append(record)

    except OSError as exc:
        logger.exception("Could not read input JSONL file %s", path)
        raise

    if not records:
        raise ValueError(f"No evaluation records found in {path}.")

    ids = [record["query_id"] for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate query_id values found in the input JSONL.")

    return records


def save_jsonl_atomic(records: list[dict[str, Any]], path: Path) -> None:
    """Write the complete dataset atomically to avoid partial output files."""
    temporary_path = path.with_suffix(path.suffix + ".tmp")

    try:
        path.parent.mkdir(parents=True, exist_ok=True)

        with temporary_path.open("w", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")

        temporary_path.replace(path)

    except OSError:
        logger.exception("Could not write output JSONL file %s", path)
        raise


def extract_article_labels(contexts: list[str]) -> list[str]:
    """Extract Article labels visible in retrieved text; this is not relevance scoring."""
    labels: list[str] = []
    pattern = re.compile(r"\bArticle\s+(\d+[A-Z]?)", re.IGNORECASE)

    for context in contexts:
        for match in pattern.finditer(context):
            label = f"Article {match.group(1)}"
            if label not in labels:
                labels.append(label)

    return labels


def get_retry_after_seconds(exc: Exception, default: float) -> float:
    """Read Retry-After when the Groq SDK exposes response headers."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", {}) or {}

    retry_after = headers.get("retry-after") or headers.get("Retry-After")
    if retry_after is None:
        return default

    try:
        return max(0.0, float(retry_after))
    except (TypeError, ValueError):
        return default


def is_retryable_provider_error(exc: Exception) -> bool:
    """Return whether another Groq model is worth trying."""
    if isinstance(
        exc,
        (
            groq.RateLimitError,
            groq.APIConnectionError,
            groq.APITimeoutError,
            groq.InternalServerError,
        ),
    ):
        return True

    if isinstance(exc, groq.APIStatusError):
        status_code = getattr(exc, "status_code", None)
        # 404 can mean a model is unavailable to this account; 408/409,
        # 429 and 5xx are also reasonable reasons to try the next model.
        return status_code in {404, 408, 409, 429} or (
            isinstance(status_code, int) and 500 <= status_code <= 599
        )

    return False


def generate_with_groq_fallback(
    prompt: str,
    request_delay: float,
    rate_limit_delay: float,
) -> tuple[dict[str, Any], str, int]:
    """
    Try the configured Groq model, then the two fallbacks.

    Each model is attempted once. Rate limits and transient provider errors
    trigger a delay and rotation; invalid model/account errors also rotate.
    Non-retryable authentication or request errors are raised immediately.
    """
    last_error: Exception | None = None
    total_attempts = 0

    for model_index, model_name in enumerate(GROQ_MODELS):
        if model_index > 0:
            time.sleep(request_delay)

        total_attempts += 1
        logger.info(
            "Groq attempt %s/%s using model %s",
            model_index + 1,
            len(GROQ_MODELS),
            model_name,
        )

        try:
            response = llm.groq_client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0,
                max_tokens=MAX_OUTPUT_TOKENS,
            )

            raw_response = response.choices[0].message.content
            if not isinstance(raw_response, str) or not raw_response.strip():
                raise ValueError(
                    f"Groq model {model_name} returned an empty response."
                )

            # Reuse the project's existing strict JSON response validator.
            parsed_response = llm.parse_llm_response(raw_response)
            return parsed_response, model_name, total_attempts

        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            # A malformed response from one model should not end the run;
            # try the next model, but do not hide the validation failure.
            last_error = exc
            logger.warning(
                "Model %s returned an invalid response: %s",
                model_name,
                exc,
            )

        except Exception as exc:
            if not is_retryable_provider_error(exc):
                logger.exception(
                    "Non-retryable Groq error using model %s",
                    model_name,
                )
                raise

            last_error = exc

            if isinstance(exc, groq.RateLimitError):
                wait_seconds = get_retry_after_seconds(
                    exc,
                    rate_limit_delay,
                )
                logger.warning(
                    "Rate limit for %s. Waiting %.1f seconds before fallback.",
                    model_name,
                    wait_seconds,
                )
                time.sleep(wait_seconds)
            else:
                logger.warning(
                    "Transient/unavailable model error for %s: %s",
                    model_name,
                    exc,
                )
                time.sleep(request_delay)

    raise RuntimeError(
        "All configured Groq models failed. "
        f"Models tried: {', '.join(GROQ_MODELS)}. "
        f"Last error: {last_error}"
    ) from last_error


def run_one_query(
    record: dict[str, Any],
    run_id: str,
    request_delay: float,
    rate_limit_delay: float,
) -> dict[str, Any]:
    """Retrieve context and generate one answer without cache/history effects."""
    query_id = record["query_id"]
    query = record["query"]
    started_at = datetime.now(timezone.utc).isoformat()
    start_time = time.perf_counter()

    try:
        # Use the project's real hybrid retrieval + Cohere reranking pipeline.
        contexts = get_context(query)

        if not isinstance(contexts, list):
            raise TypeError(
                f"get_context returned {type(contexts).__name__}, expected list."
            )

        contexts = [
            context for context in contexts
            if isinstance(context, str) and context.strip()
        ]

        # Empty history makes every golden query an independent fresh run.
        prompt = llm.build_prompt(query, contexts, history="")

        result, model_name, attempts = generate_with_groq_fallback(
            prompt=prompt,
            request_delay=request_delay,
            rate_limit_delay=rate_limit_delay,
        )

        elapsed_seconds = round(time.perf_counter() - start_time, 3)
        retrieved_articles = extract_article_labels(contexts)

        return {
            "run_id": f"{query_id}-{run_id}",
            "context": "Fresh independent evaluation run; application cache bypassed",
            "started_at": started_at,
            "observed_answer": result["answer"],
            "observed_retrieval": {
                "retrieved_articles": retrieved_articles,
                "context_count": len(contexts),
                "model": model_name,
                "groq_attempts": attempts,
                "latency_seconds": elapsed_seconds,
            },
            "evaluation": "pending_manual_review",
            "observation": (
                "Answer and retrieval were captured automatically. "
                "Correctness, completeness and grounding require evaluation."
            ),
            "generated_answer": result["answer"],
            "retrieved_context": "\n\n--- Retrieved chunk ---\n\n".join(contexts),
        }

    except Exception as exc:
        elapsed_seconds = round(time.perf_counter() - start_time, 3)
        logger.exception("Evaluation failed for query %s", query_id)

        return {
            "run_id": f"{query_id}-{run_id}",
            "context": "Fresh independent evaluation run; application cache bypassed",
            "started_at": started_at,
            "evaluation": "execution_failed",
            "observation": (
                f"{type(exc).__name__}: {exc}. "
                "No answer correctness judgment was made."
            ),
            "latency_seconds": elapsed_seconds,
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run golden queries through Project 6 RAG and append run data."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("golden_eval.jsonl"),
        help="Input JSONL containing query, query_type and ground_truth.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("golden_eval_with_runs.jsonl"),
        help="Output JSONL with captured run data.",
    )
    parser.add_argument(
        "--request-delay",
        type=float,
        default=DEFAULT_REQUEST_DELAY,
        help="Seconds to wait between model attempts and completed queries.",
    )
    parser.add_argument(
        "--rate-limit-delay",
        type=float,
        default=DEFAULT_RATE_LIMIT_DELAY,
        help="Default seconds to wait after a Groq rate-limit response.",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        help="Label for this evaluation batch.",
    )
    parser.add_argument(
        "--overwrite-runs",
        action="store_true",
        help="Replace existing runs instead of appending a new batch.",
    )

    args = parser.parse_args()

    if args.request_delay < 0 or args.rate_limit_delay < 0:
        parser.error("Delay values cannot be negative.")

    if not args.run_id.strip():
        parser.error("--run-id cannot be empty.")

    if not getattr(llm, "groq_client", None):
        parser.error(
            "llm.groq_client is not initialized. Check GROQ_API_KEY and llm.py."
        )

    records = load_jsonl(args.input)
    total = len(records)

    logger.info("Loaded %s queries from %s", total, args.input)
    logger.info("Groq model order: %s", " -> ".join(GROQ_MODELS))

    successful = 0
    failed = 0

    for index, record in enumerate(records, start=1):
        query_id = record["query_id"]
        logger.info("Running query %s/%s: %s", index, total, query_id)

        run_record = run_one_query(
            record=record,
            run_id=args.run_id,
            request_delay=args.request_delay,
            rate_limit_delay=args.rate_limit_delay,
        )

        if run_record.get("evaluation") == "execution_failed":
            failed += 1
        else:
            successful += 1

        if args.overwrite_runs:
            record["runs"] = [run_record]
        else:
            record.setdefault("runs", []).append(run_record)

        # Persist after every query. If the process stops, completed runs remain.
        save_jsonl_atomic(records, args.output)

        if index < total:
            time.sleep(args.request_delay)

    logger.info("Evaluation batch finished.")
    logger.info("Successful executions: %s", successful)
    logger.info("Failed executions: %s", failed)
    logger.info("Total queries: %s", total)
    logger.info("Output written to: %s", args.output.resolve())

    if failed:
        logger.warning(
            "%s queries failed during execution. Inspect their run records.",
            failed,
        )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, TypeError, OSError) as exc:
        logger.error("Invalid input or file operation: %s", exc)
        raise
    except Exception as exc:
        logger.exception("Golden evaluation runner terminated: %s", exc)
        raise
