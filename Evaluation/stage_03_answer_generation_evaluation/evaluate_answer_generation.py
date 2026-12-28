import csv
import json
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from groq import (
    Groq,
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
EVALUATION_DIR = SCRIPT_DIR.parent
IMPLEMENTATION_DIR = EVALUATION_DIR.parent

DATASET_PATH = (
    EVALUATION_DIR
    / "stage_01_golden_evaluation_dataset"
    / "golden_eval.jsonl"
)

RESULTS_DIR = SCRIPT_DIR / "results"

CODEBASE_DIR = IMPLEMENTATION_DIR / "Codebase"

if not CODEBASE_DIR.is_dir():
    raise FileNotFoundError(
        "Could not locate the Codebase folder. "
        f"Checked: {CODEBASE_DIR}"
    )

sys.path.insert(0, str(CODEBASE_DIR))

try:
    from config import GROQ_API_KEY, GROQ_MODEL

except ImportError as e:
    print(
        "Could not import Groq configuration "
        "(config.py):\n"
        f"{e}"
    )
    raise


if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY is missing from config.py or its environment."
    )

if not GROQ_MODEL:
    raise ValueError(
        "GROQ_MODEL is missing from config.py."
    )


JUDGE_MODEL = GROQ_MODEL

# Parallel evaluation and shared Groq request limits.
MAX_WORKERS = 4
MAX_CONCURRENT_GROQ_REQUESTS = 2
GROQ_GATE = threading.Condition()
GROQ_ACTIVE_REQUESTS = 0
GROQ_COOLDOWN_UNTIL = 0.0

JUDGE_TEMPERATURE = 0
MAX_RETRIES = 3
RETRY_DELAY_SECONDS = 2
RATE_LIMIT_FALLBACK_SECONDS = 10

SCORE_DIMENSIONS = [
    "correctness",
    "relevance",
    "faithfulness",
    "context_utilization",
]

RETRYABLE_ERRORS = (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)


# ============================================================
# 2. DATASET LOADING
# ============================================================

def load_dataset(dataset_path):
    """
    Load and validate the JSONL golden evaluation dataset.
    Each non-empty line must contain one JSON object.
    """

    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {dataset_path}"
        )

    records = []

    try:
        with dataset_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)

                except json.JSONDecodeError as e:
                    raise ValueError(
                        f"Invalid JSON at line {line_number} "
                        f"in {dataset_path.name}: {e}"
                    ) from e

                if not isinstance(record, dict):
                    raise ValueError(
                        f"Expected a JSON object at line "
                        f"{line_number} in {dataset_path.name}."
                    )

                required_fields = [
                    "query_id",
                    "query",
                    "ground_truth",
                    "runs",
                ]

                missing_fields = [
                    field
                    for field in required_fields
                    if field not in record
                ]

                if missing_fields:
                    raise ValueError(
                        f"Missing fields at line {line_number}: "
                        f"{missing_fields}"
                    )

                if not isinstance(record["runs"], list):
                    raise TypeError(
                        f"'runs' must be a list at line "
                        f"{line_number}."
                    )

                records.append(record)

    except OSError as e:
        print(
            "Failed to read evaluation dataset "
            f"(load_dataset[evaluate_answer_generation.py]):\n{e}"
        )
        raise

    if not records:
        raise ValueError(
            f"No valid records found in {dataset_path.name}."
        )

    return records


# ============================================================
# 3. EVALUATION PROMPT CONSTRUCTION
# ============================================================

def build_evaluation_prompt(record, run):
    """
    Build the judge prompt for one individual generated answer.
    """

    ground_truth = record["ground_truth"]

    query = record["query"]
    reference_answer = ground_truth.get("reference_answer", "")
    expected_key_points = ground_truth.get(
        "expected_key_points",
        [],
    )
    expected_behavior = ground_truth.get(
        "expected_behavior",
        "",
    )
    expected_provisions = ground_truth.get(
        "provisions",
        [],
    )

    generated_answer = run.get("generated_answer")
    retrieved_context = run.get("retrieved_context")

    if not generated_answer or not isinstance(
        generated_answer,
        str
    ):
        raise ValueError(
            "A non-empty generated_answer is required."
        )

    context_status = run.get(
        "retrieved_context_status",
        "not_captured"
    )

    context_available = (
            isinstance(retrieved_context, str)
            and bool(retrieved_context.strip())
    )

    if context_available:
        context_text = retrieved_context

        if context_status == "verified_complete":
            context_completeness = "VERIFIED COMPLETE"
        else:
            context_completeness = "CAPTURED EXCERPT — COMPLETENESS UNVERIFIED"

    else:
        context_text = (
            "No retrieved context was captured for this run. "
            "Do not assume what the original retrieved context contained."
        )
        context_completeness = "UNAVAILABLE"

    prompt = f"""
You are an impartial evaluator assessing answers generated
by a legal Retrieval-Augmented Generation (RAG) system.

Evaluate the answer using the four dimensions defined below.
Use only the evaluation evidence supplied in this prompt.
Do not invent legal facts or introduce external legal claims.

============================================================
INPUT
============================================================

USER QUERY:
{query}

EXPECTED PROVISIONS:
{expected_provisions}

EXPECTED BEHAVIOR:
{expected_behavior}

REFERENCE ANSWER:
{reference_answer}

EXPECTED KEY POINTS:
{expected_key_points}

GENERATED ANSWER:
{generated_answer}

RETRIEVED CONTEXT STATUS:
{context_completeness}

RETRIEVED CONTEXT:
{context_text}

============================================================
SCORING DIMENSIONS
============================================================

All applicable scores must be integers from 0 to 100.

1. CORRECTNESS

Evaluate whether the generated answer is legally and factually
correct compared with the reference answer and expected key points.

Consider:
- Whether the answer identifies the correct legal provisions.
- Whether its explanations are accurate.
- Whether important expected points are covered.
- Whether it introduces incorrect or misleading statements.
- Whether it follows the expected behavior.

Do not require identical wording to the reference answer.
Do not penalize a correct answer merely because it uses different
phrasing.

2. RELEVANCE

Evaluate whether the answer directly addresses the user's query.

Consider:
- Whether it answers what was actually asked.
- Whether it stays focused on the question.
- Whether it avoids unnecessary or unrelated information.

3. FAITHFULNESS

Evaluate whether the factual claims in the generated answer
are supported by the retrieved context provided.

If the context is VERIFIED COMPLETE:
Evaluate support against the complete retrieved context.

If the context is a CAPTURED EXCERPT — COMPLETENESS UNVERIFIED:
Evaluate support only against the visible excerpt.
Do not assume that information absent from the excerpt was
absent from the original context.
Do not automatically classify a claim as unsupported merely
because it is not visible in an unverified excerpt.

If no context was captured:
Faithfulness MUST be null.

4. CONTEXT UTILIZATION

First identify whether the available retrieved context contains
information relevant to answering the query.

If relevant information exists, evaluate whether the answer
uses the important information appropriately.

If the context is an unverified excerpt, evaluate utilization
only against relevant information visible in that excerpt.
Do not assume that the excerpt represents the entire context.

If the context contains no relevant information,
context_utilization MUST be null.

If no context was captured, context_utilization MUST be null.

============================================================
SPECIAL EVALUATION RULES
============================================================

- Evaluate each run independently.
- Do not use another run's answer or context.
- Do not treat the observed_answer or observed_retrieval
  summaries as evidence.
- The reference answer and expected key points are the
  ground-truth basis for correctness.
- The retrieved context is the evidence basis for faithfulness.
- Do not double-count expected key-point coverage as a separate
  context-utilization requirement.
- A legally correct answer can still be unfaithful if its claims
  are not supported by the retrieved context.
- A relevant answer can still be incorrect.
- Do not assume missing context means irrelevant context.

For ambiguous questions:
Evaluate whether the answer recognizes ambiguity, requests
clarification, or appropriately qualifies its response.

For out-of-scope or unanswerable questions:
Evaluate whether the answer correctly abstains instead of
inventing an answer.

HALLUCINATION EVALUATION:

Determine whether the generated answer contains at least one
material legal or factual hallucination.

Apply these rules in order:

1. Set contains_hallucination to true if a material claim is
   contradicted by the reference answer or expected key points.
   This rule applies regardless of retrieved context completeness.

2. If no contradiction with the ground truth is identified:
   - If retrieved context is VERIFIED COMPLETE, set true if
     at least one material claim is unsupported by that context.
   - If retrieved context is VERIFIED COMPLETE and no material
     hallucination is identified, set false.
   - If retrieved context is incomplete, unverified, or unavailable,
     set null because the evidence is insufficient to establish
     that no hallucination exists.

3. Never classify a claim as hallucinated merely because it is
   absent from an unverified context excerpt.

Do not count:
- Harmless wording differences.
- Minor omissions that do not introduce false claims.
- Claims phrased differently but supported by the evidence.

Count each answer only once, even if multiple hallucinated
claims are present.

Explain the decision briefly in hallucination_reasoning.

============================================================
OUTPUT FORMAT
============================================================

Return exactly one valid JSON object.

Use this structure:

{{
    "relevant_context_available": true,
    "scores": {{
        "correctness": 85,
        "relevance": 95,
        "faithfulness": 80,
        "context_utilization": 90
    }},
    "reasoning": {{
        "correctness": "Explanation of the correctness score.",
        "relevance": "Explanation of the relevance score.",
        "faithfulness": "Explanation of the faithfulness score.",
        "context_utilization": "Explanation of the context utilization score."
    }},
    "key_points_covered": [
        "Expected point covered by the answer."
    ],
    "key_points_missed": [
        "Expected point missing from the answer."
    ],
    "unsupported_claims": [
        "Claim not supported by the retrieved context."
    ],
    "contains_hallucination": true,
    "hallucination_reasoning": "Explanation of the hallucination decision.",
    "strengths": [
        "A notable strength of the answer."
    ],
    "improvements": [
        "A specific improvement the answer needs."
    ],
    "overall_assessment": "A concise overall evaluation."
}}

Additional output rules:

- Scores must be integers from 0 to 100, or null where
  the scoring rules explicitly require N/A.
- If retrieved context is unavailable, set both
  faithfulness and context_utilization to null.
- If context is an unverified excerpt, score against the
  available excerpt without assuming it is complete.
- If context is available but contains no relevant information,
  set context_utilization to null.
- If a dimension is null, explain why in its reasoning.
- relevant_context_available must be true, false, or null.
- Use empty arrays when there are no items to report.
- Do not include Markdown fences.
- Do not include text outside the JSON object.
- contains_hallucination must be true, false, or null.
- hallucination_reasoning must be a string.
- If complete retrieved context is unavailable and the reference
  material is insufficient, contains_hallucination must be null.
- Every key shown in the JSON structure is mandatory.
- Never omit a key, even when its value is unavailable.
- Use null for unavailable scalar values and empty arrays
  when there are no items to report.
- Do not rename keys or change the JSON structure.

CRITICAL OUTPUT REQUIREMENTS:

You must return every field shown in the JSON schema.

Do not stop after generating scores or reasoning.

All fields are mandatory, including:
- key_points_covered
- key_points_missed
- unsupported_claims
- contains_hallucination
- hallucination_reasoning
- strengths
- improvements
- overall_assessment

Keep each reasoning field to 1-2 concise sentences.
Keep list items concise.

Before returning the response, verify that every required
field is present and that the entire response is valid JSON.
"""

    return prompt


# ============================================================
# 4. GROQ JUDGE REQUEST
# ============================================================


def _acquire_groq_slot():
    """Wait for the shared cooldown and an available request slot."""
    global GROQ_ACTIVE_REQUESTS

    with GROQ_GATE:
        while True:
            remaining = GROQ_COOLDOWN_UNTIL - time.monotonic()
            if remaining > 0:
                GROQ_GATE.wait(timeout=remaining)
                continue
            if GROQ_ACTIVE_REQUESTS < MAX_CONCURRENT_GROQ_REQUESTS:
                GROQ_ACTIVE_REQUESTS += 1
                return
            GROQ_GATE.wait()


def _release_groq_slot():
    """Release a Groq request slot."""
    global GROQ_ACTIVE_REQUESTS

    with GROQ_GATE:
        GROQ_ACTIVE_REQUESTS -= 1
        GROQ_GATE.notify_all()


def _set_groq_cooldown(wait_seconds):
    """Extend the shared cooldown without allowing it to move backwards."""
    global GROQ_COOLDOWN_UNTIL

    with GROQ_GATE:
        deadline = time.monotonic() + max(0.0, wait_seconds)
        GROQ_COOLDOWN_UNTIL = max(GROQ_COOLDOWN_UNTIL, deadline)
        GROQ_GATE.notify_all()


def _retry_after_seconds(error):
    """Use the API retry-after header, or a conservative fallback."""
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", {}) or {}
    value = headers.get("retry-after")

    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return RATE_LIMIT_FALLBACK_SECONDS


def _groq_completion(client, request_kwargs):
    """Execute one API request under the shared concurrency gate."""
    _acquire_groq_slot()
    try:
        return client.chat.completions.create(**request_kwargs)
    except RateLimitError as e:
        _set_groq_cooldown(_retry_after_seconds(e))
        raise
    finally:
        _release_groq_slot()



def _parse_json_object(response_text):
    """Extract and parse the first valid JSON object in a response."""

    if not isinstance(response_text, str) or not response_text.strip():
        raise ValueError("Judge returned an empty response.")

    decoder = json.JSONDecoder()

    for position, character in enumerate(response_text):
        if character != "{":
            continue

        try:
            result, _ = decoder.raw_decode(response_text[position:])

            if isinstance(result, dict):
                return result

        except json.JSONDecodeError:
            continue

    raise ValueError("Judge response did not contain a valid JSON object.")


def request_judge_evaluation(client, prompt):
    """
    Request and validate one JSON evaluation from Groq.

    Retry temporary API errors, empty responses, malformed JSON,
    and structurally incomplete judge responses.

    If Groq rejects JSON mode, switch to normal generation and
    continue using the same validation process.
    """

    required_fields = {
        "relevant_context_available",
        "scores",
        "reasoning",
        "key_points_covered",
        "key_points_missed",
        "unsupported_claims",
        "contains_hallucination",
        "strengths",
        "improvements",
        "overall_assessment",
    }

    json_mode = True
    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            request_kwargs = {
                "model": JUDGE_MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                "temperature": JUDGE_TEMPERATURE,
            }

            if json_mode:
                request_kwargs["response_format"] = {
                    "type": "json_object"
                }

            response = _groq_completion(client, request_kwargs)

            if not response.choices:
                raise ValueError(
                    "Groq returned no response choices."
                )

            response_text = response.choices[0].message.content

            if not response_text or not response_text.strip():
                raise ValueError(
                    "Groq returned an empty judge response."
                )

            judge_result = _parse_json_object(response_text)

            print("\nDEBUG: Judge response")
            print(response_text)

            print("\nDEBUG: Returned fields")
            print(sorted(judge_result.keys()))

            # Check the response structure before returning it.
            missing_fields = required_fields - set(judge_result)

            if missing_fields:
                raise ValueError(
                    "Judge response is missing required fields: "
                    f"{sorted(missing_fields)}"
                )

            if not isinstance(judge_result["scores"], dict):
                raise TypeError(
                    "Judge response 'scores' must be an object."
                )

            if not isinstance(judge_result["reasoning"], dict):
                raise TypeError(
                    "Judge response 'reasoning' must be an object."
                )

            expected_score_fields = set(SCORE_DIMENSIONS)

            missing_scores = (
                expected_score_fields - set(judge_result["scores"])
            )

            if missing_scores:
                raise ValueError(
                    "Judge response is missing dimension scores: "
                    f"{sorted(missing_scores)}"
                )

            missing_reasoning = (
                expected_score_fields - set(judge_result["reasoning"])
            )

            if missing_reasoning:
                raise ValueError(
                    "Judge response is missing dimension reasoning: "
                    f"{sorted(missing_reasoning)}"
                )

            list_fields = [
                "key_points_covered",
                "key_points_missed",
                "unsupported_claims",
                "strengths",
                "improvements",
            ]

            for field in list_fields:
                if not isinstance(judge_result[field], list):
                    raise TypeError(
                        f"Judge response '{field}' must be a list."
                    )

            if judge_result["contains_hallucination"] not in (
                True, False, None
            ):
                raise ValueError(
                    "contains_hallucination must be true, false, or null."
                )

            if not isinstance(
                judge_result["overall_assessment"],
                str,
            ):
                raise TypeError(
                    "overall_assessment must be a string."
                )

            if judge_result["relevant_context_available"] not in (
                True, False, None
            ):
                raise ValueError(
                    "relevant_context_available must be "
                    "true, false, or null."
                )

            return judge_result

        except Exception as e:

            error_details = (
                f"{e} {getattr(e, 'body', '')}"
            ).lower()

            # Groq rejected JSON mode. Switch to normal generation.
            if (
                "json_validate_failed" in error_details
                and json_mode
            ):
                print(
                    "Groq rejected JSON mode. "
                    "Switching to normal generation."
                )

                json_mode = False
                last_error = e
                continue

            last_error = e

            # Retry only temporary API errors or invalid judge output.
            retryable = (
                isinstance(e, RETRYABLE_ERRORS)
                or isinstance(
                    e,
                    (ValueError, TypeError, json.JSONDecodeError),
                )
            )

            if not retryable:
                print(
                    "Non-retryable judge request error "
                    "(request_judge_evaluation"
                    "[evaluate_answer_generation.py]):\n"
                    f"{e}"
                )
                raise

            if attempt == MAX_RETRIES:
                print(
                    "Judge request failed after all attempts "
                    "(request_judge_evaluation"
                    "[evaluate_answer_generation.py]):\n"
                    f"{e}"
                )
                raise

            wait_time = RETRY_DELAY_SECONDS * attempt

            print(
                f"Invalid or temporary judge response: {e}\n"
                f"Retrying in {wait_time} seconds "
                f"({attempt}/{MAX_RETRIES})..."
            )

            time.sleep(wait_time)

    raise RuntimeError(
        "Judge evaluation failed after all attempts."
    ) from last_error


# ============================================================
# 5. JUDGE RESPONSE VALIDATION
# ============================================================



def validate_judge_result(judge_result, context_available):
    """Validate judge output and enforce context availability rules."""

    if not isinstance(judge_result, dict):
        raise ValueError("Judge response must be a JSON object.")

    scores = judge_result.get("scores")
    reasoning = judge_result.get("reasoning")

    if not isinstance(scores, dict):
        raise ValueError("Judge response must contain a scores object.")

    if not isinstance(reasoning, dict):
        raise ValueError("Judge response must contain a reasoning object.")

    for dimension in SCORE_DIMENSIONS:
        if dimension not in scores:
            raise ValueError(
                f"Missing score for dimension: {dimension}"
            )

        if dimension not in reasoning:
            raise ValueError(
                f"Missing reasoning for dimension: {dimension}"
            )

        score = scores[dimension]

        if score is not None:
            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
            ):
                raise ValueError(
                    f"Invalid score for {dimension}: "
                    "expected a number or null."
                )

            if not 0 <= score <= 100:
                raise ValueError(
                    f"Score for {dimension} must be between 0 and 100."
                )

    contains_hallucination = judge_result.get(
        "contains_hallucination"
    )

    if contains_hallucination not in (True, False, None):
        raise ValueError(
            "contains_hallucination must be true, false, or null."
        )

    hallucination_reasoning = judge_result.get(
        "hallucination_reasoning"
    )

    if not isinstance(hallucination_reasoning, str):
        contains_hallucination = judge_result.get(
            "contains_hallucination"
        )

        if contains_hallucination is True:
            hallucination_reasoning = (
                "The judge identified at least one material "
                "hallucinated claim but did not provide an explanation."
            )

        elif contains_hallucination is False:
            hallucination_reasoning = (
                "The judge did not identify a material hallucinated claim."
            )

        else:
            hallucination_reasoning = (
                "Hallucination status could not be determined."
            )

    judge_result["hallucination_reasoning"] = (
        hallucination_reasoning
    )

    # Without complete context, an unsupported claim cannot
    # reliably be classified as a hallucination.
    if not context_available:
        judge_result["contains_hallucination"] = None
        judge_result["hallucination_reasoning"] = (
            "Not evaluated because complete retrieved context "
            "was unavailable."
        )

    relevant_context_available = judge_result.get(
        "relevant_context_available"
    )

    if relevant_context_available not in (True, False, None):
        raise ValueError(
            "relevant_context_available must be true, false, or null."
        )

    required_list_fields = [
        "key_points_covered",
        "key_points_missed",
        "unsupported_claims",
        "strengths",
        "improvements",
    ]

    for field in required_list_fields:
        if field not in judge_result:
            raise ValueError(
                f"Missing judge response field: {field}"
            )

        if not isinstance(judge_result[field], list):
            raise ValueError(
                f"Judge response field '{field}' must be a list."
            )

    if not isinstance(
        judge_result.get("overall_assessment"),
        str
    ):
        raise ValueError(
            "overall_assessment must be a string."
        )

    if not context_available:
        scores["faithfulness"] = None
        scores["context_utilization"] = None

        reasoning["faithfulness"] = (
            "Not evaluated because retrieved context "
            "was unavailable."
        )

        reasoning["context_utilization"] = (
            "Not evaluated because retrieved context "
            "was unavailable."
        )

        judge_result["relevant_context_available"] = None

    elif relevant_context_available is False:
        scores["context_utilization"] = None

        reasoning["context_utilization"] = (
            "Not evaluated because the retrieved context "
            "contained no relevant information."
        )

    return judge_result


# ============================================================
# 6. OVERALL SCORE CALCULATION
# ============================================================

def calculate_overall_score(scores):
    """
    Calculate the mean of available dimension scores.
    N/A dimensions are excluded rather than treated as zero.
    """

    available_scores = [
        scores[dimension]
        for dimension in SCORE_DIMENSIONS
        if scores.get(dimension) is not None
    ]

    if not available_scores:
        return None

    return round(mean(available_scores), 2)


# ============================================================
# 7. EVALUATE ONE RUN
# ============================================================




def evaluate_run(client, record, run):
    """Evaluate one generated answer independently."""

    query_id = record["query_id"]
    run_id = run.get("run_id", "unknown-run")

    generated_answer = run.get("generated_answer")
    retrieved_context = run.get("retrieved_context")

    context_status = run.get(
        "retrieved_context_status",
        "not_captured"
    )

    context_available = (
        isinstance(retrieved_context, str)
        and bool(retrieved_context.strip())
    )

    if context_available:
        if context_status == "verified_complete":
            context_completeness = "verified_complete"
        else:
            context_completeness = "partial_or_unverified"
    else:
        context_completeness = "unavailable"

    if (
        not isinstance(generated_answer, str)
        or not generated_answer.strip()
    ):
        return {
            "query_id": query_id,
            "run_id": run_id,
            "status": "skipped_missing_generated_answer",
            "retrieved_context_status": context_status,
            "context_completeness": context_completeness,
            "scores": {
                dimension: None
                for dimension in SCORE_DIMENSIONS
            },
            "overall_score": None,
            "error": "No non-empty generated_answer was available.",
        }

    # Preserve captured context, even when completeness is unverified.
    evaluation_run = {
        **run,
        "retrieved_context": (
            retrieved_context if context_available else None
        ),
    }

    prompt = build_evaluation_prompt(record, evaluation_run)

    judge_result = request_judge_evaluation(client, prompt)

    judge_result = validate_judge_result(
        judge_result,
        context_available=context_available,
    )

    scores = judge_result["scores"]

    return {
        "query_id": query_id,
        "run_id": run_id,
        "query": record["query"],
        "query_type": record.get("query_type", []),
        "reference_answer": record["ground_truth"].get(
            "reference_answer"
        ),
        "expected_key_points": record["ground_truth"].get(
            "expected_key_points",
            [],
        ),
        "expected_behavior": record["ground_truth"].get(
            "expected_behavior"
        ),
        "generated_answer": generated_answer,
        "retrieved_context": retrieved_context,
        "retrieved_context_status": context_status,
        "context_completeness": context_completeness,
        "context_scores_provisional": (
            context_available
            and context_completeness != "verified_complete"
        ),
        "status": "evaluated",
        "scores": scores,
        "scored_dimension_count": sum(
            score is not None
            for score in scores.values()
        ),
        "overall_score": calculate_overall_score(scores),
        "relevant_context_available": (
            judge_result["relevant_context_available"]
        ),
        "reasoning": judge_result["reasoning"],
        "key_points_covered": judge_result["key_points_covered"],
        "key_points_missed": judge_result["key_points_missed"],
        "unsupported_claims": judge_result["unsupported_claims"],
        "contains_hallucination": judge_result["contains_hallucination"],
        "hallucination_reasoning": judge_result["hallucination_reasoning"],
        "strengths": judge_result["strengths"],
        "improvements": judge_result["improvements"],
        "overall_assessment": judge_result["overall_assessment"],
        "error": None,
    }


# ============================================================
# 8. EVALUATE THE COMPLETE DATASET
# ============================================================

def _evaluate_one_job(client, record, run, run_index):
    """Evaluate one run; convert per-run exceptions into result records."""
    query_id = record["query_id"]
    run_id = run.get("run_id", f"{query_id}-run-{run_index:02d}")

    try:
        result = evaluate_run(client, record, run)
    except Exception as e:
        print(
            "Evaluation failed "
            f"(_evaluate_one_job[evaluate_answer_generation_parallel.py]) "
            f"for {query_id}/{run_id}:\n{e}"
        )
        result = {
            "query_id": query_id,
            "run_id": run_id,
            "query": record.get("query"),
            "status": "failed",
            "scores": {dimension: None for dimension in SCORE_DIMENSIONS},
            "overall_score": None,
            "error": str(e),
        }

    return result


def evaluate_dataset(client, records):
    """
    Evaluate runs concurrently, but print and return them in dataset order.

    Results from later queries are buffered until all runs for the current
    query have finished. This affects output order, not worker concurrency.
    """
    jobs = []
    total_runs = 0

    for query_index, record in enumerate(records):
        for run_index, run in enumerate(record["runs"], start=1):
            jobs.append((query_index, run_index, record, run))
            total_runs += 1

    if not jobs:
        print("No runs found in the dataset.")
        return []

    print(
        f"\nStarting {total_runs} evaluation runs with {MAX_WORKERS} workers "
        f"and at most {MAX_CONCURRENT_GROQ_REQUESTS} concurrent Groq requests."
    )

    completed_by_query = {}
    results = []
    next_query_index = 0
    completed_count = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_job = {
            executor.submit(
                _evaluate_one_job, client, record, run, run_index
            ): (query_index, run_index, record, run)
            for query_index, run_index, record, run in jobs
        }

        for future in as_completed(future_to_job):
            query_index, run_index, record, run = future_to_job[future]
            try:
                result = future.result()
            except Exception as e:
                run_id = run.get("run_id", f'{record["query_id"]}-run-{run_index:02d}')
                result = {
                    "query_id": record["query_id"],
                    "run_id": run_id,
                    "query": record.get("query"),
                    "status": "failed",
                    "scores": {dimension: None for dimension in SCORE_DIMENSIONS},
                    "overall_score": None,
                    "error": str(e),
                }

            completed_count += 1
            completed_by_query.setdefault(query_index, []).append(
                (run_index, result)
            )

            while next_query_index < len(records):
                expected_count = len(records[next_query_index]["runs"])
                buffered = completed_by_query.get(next_query_index, [])

                if len(buffered) < expected_count:
                    break

                buffered.sort(key=lambda item: item[0])
                query_id = records[next_query_index]["query_id"]
                print(f"\nQuery {query_id}")

                for _, query_result in buffered:
                    print(
                        f"  [{len(results) + 1}/{total_runs}] "
                        f"{query_result.get('run_id', 'unknown-run')}"
                    )

                    if query_result.get("status") == "evaluated":
                        print_run_metrics(query_result)
                    elif str(query_result.get("status", "")).startswith("skipped"):
                        print(f"  Skipped: {query_result['status']}")
                    else:
                        print("  Evaluation failed for this run.")

                    results.append(query_result)

                del completed_by_query[next_query_index]
                next_query_index += 1

            print(
                f"Completed jobs: {completed_count}/{total_runs}",
                end="\r" if completed_count < total_runs else "\n",
                flush=True,
            )

    return results


# ============================================================
# 9. CSV OUTPUT
# ============================================================

def save_results_csv(results, output_path):
    """
    Save one row per run for convenient analysis.
    """

    fieldnames = [
        "query_id",
        "run_id",
        "status",
        "correctness",
        "relevance",
        "faithfulness",
        "context_utilization",
        "context_completeness",
        "context_scores_provisional",
        "overall_score",
        "key_points_missed",
        "unsupported_claims",
        "contains_hallucination",
        "hallucination_reasoning",
        "overall_assessment",
        "error",
    ]

    try:
        with output_path.open(
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
            )

            writer.writeheader()

            for result in results:
                scores = result.get("scores", {})

                writer.writerow({
                    "query_id": result.get("query_id"),
                    "run_id": result.get("run_id"),
                    "status": result.get("status"),
                    "correctness": scores.get("correctness"),
                    "relevance": scores.get("relevance"),
                    "faithfulness": scores.get("faithfulness"),
                    "context_utilization": scores.get(
                        "context_utilization"
                    ),
                    "context_completeness": result.get("context_completeness"),
                    "context_scores_provisional": result.get(
                        "context_scores_provisional"
                    ),
                    "overall_score": result.get(
                        "overall_score"
                    ),

                    "key_points_missed": json.dumps(
                        result.get("key_points_missed", []),
                        ensure_ascii=False,
                    ),
                    "unsupported_claims": json.dumps(
                        result.get("unsupported_claims", []),
                        ensure_ascii=False,
                    ),
                    "contains_hallucination": result.get(
                        "contains_hallucination"
                    ),
                    "hallucination_reasoning": result.get(
                        "hallucination_reasoning"
                    ),
                    "overall_assessment": result.get(
                        "overall_assessment"
                    ),
                    "error": result.get("error"),
                })

    except OSError as e:
        print(
            "Failed to save results CSV "
            "(save_results_csv[evaluate_answer_generation.py]):\n"
            f"{e}"
        )
        raise


# ============================================================
# 10. SUMMARY CSV
# ============================================================


def save_summary_csv(results, output_path):
    """Calculate and save mean scores for each evaluation metric."""

    summary = []

    # Only runs with a definitive True/False decision are eligible.
    hallucination_labels = [
        result["contains_hallucination"]
        for result in results
        if (
            result.get("status") == "evaluated"
            and result.get("contains_hallucination") in (True, False)
        )
    ]

    # Counts no of True values in the list. True = 1
    hallucination_count = sum(hallucination_labels)
    eligible_hallucination_runs = len(hallucination_labels)

    hallucination_rate = (
        round(
            hallucination_count / eligible_hallucination_runs * 100,
            2,
        )
        if eligible_hallucination_runs > 0
        else None
    )

    summary.append({
        "metric": "hallucination_rate",
        "mean_score": hallucination_rate,
        "evaluated_runs": eligible_hallucination_runs,
    })

    summary.append({
        "metric": "hallucination_detections",
        "mean_score": hallucination_count,
        "evaluated_runs": eligible_hallucination_runs,
    })

    for metric in SCORE_DIMENSIONS:
        scores = [
            result.get("scores", {}).get(metric)
            for result in results
            if result.get("status") == "evaluated"
            and isinstance(
                result.get("scores", {}).get(metric),
                (int, float)
            )
            and not isinstance(
                result.get("scores", {}).get(metric),
                bool
            )
        ]

        mean_score = mean(scores) if scores else None

        summary.append({
            "metric": metric,
            "mean_score": (
                round(mean_score, 2)
                if mean_score is not None
                else None
            ),
            "evaluated_runs": len(scores),
        })

    try:
        with output_path.open(
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "metric",
                    "mean_score",
                    "evaluated_runs",
                ],
            )

            writer.writeheader()
            writer.writerows(summary)

    except OSError as e:
        print(
            "Failed to save summary CSV "
            "(save_summary_csv[evaluate_answer_generation.py]):\n"
            f"{e}"
        )
        raise

    print(f"Metric means saved to: {output_path}")


# ============================================================
# 11. DETAILED JSON OUTPUT
# ============================================================

def save_results_json(results, output_path):
    """
    Save complete evaluation results and metadata as JSON.
    """

    evaluated_count = sum(
        result.get("status") == "evaluated"
        for result in results
    )

    skipped_count = sum(
        result.get("status", "").startswith("skipped")
        for result in results
    )

    failed_count = sum(
        result.get("status") == "failed"
        for result in results
    )

    output_data = {
        "evaluation_metadata": {
            "evaluation_name": "Stage 3 - Answer Generation Evaluation",
            "dataset_path": str(DATASET_PATH),
            "judge_provider": "Groq",
            "judge_model": JUDGE_MODEL,
            "scoring_scale": "0-100",
            "scoring_dimensions": SCORE_DIMENSIONS,
            "total_runs": len(results),
            "evaluated_runs": evaluated_count,
            "skipped_runs": skipped_count,
            "failed_runs": failed_count,
            "overall_score_method": (
                "Arithmetic mean of available dimension scores. "
                "N/A dimensions are excluded."
            ),
        },
        "results": results,
    }

    try:
        with output_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                output_data,
                file,
                indent=4,
                ensure_ascii=False,
            )

    except OSError as e:
        print(
            "Failed to save detailed JSON "
            "(save_results_json[evaluate_answer_generation.py]):\n"
            f"{e}"
        )
        raise

def print_hallucination_summary(results):
    """
    Print aggregate hallucination statistics across evaluated runs.
    """

    eligible_results = [
        result
        for result in results
        if (
            result.get("status") == "evaluated"
            and result.get("contains_hallucination") in (True, False)
        )
    ]

    hallucination_count = sum(
        result["contains_hallucination"] is True
        for result in eligible_results
    )

    eligible_count = len(eligible_results)

    hallucination_rate = (
        hallucination_count / eligible_count * 100
        if eligible_count > 0
        else None
    )

    print("\n============================================================")
    print("HALLUCINATION SUMMARY")
    print("============================================================")

    print(f"Hallucinations detected : {hallucination_count}")
    print(f"Eligible evaluated runs : {eligible_count}")

    if hallucination_rate is not None:
        print(f"Hallucination rate       : {hallucination_rate:.2f}%")
    else:
        print("Hallucination rate       : N/A")

def print_run_metrics(result):
    """Print all evaluation metrics for one run."""

    scores = result.get("scores", {})

    metrics = {
        "Correctness": scores.get("correctness"),
        "Relevance": scores.get("relevance"),
        "Faithfulness": scores.get("faithfulness"),
        "Context utilization": scores.get("context_utilization"),
        "Overall score": result.get("overall_score"),
    }

    print("\n" + "-" * 48)

    for metric_name, score in metrics.items():
        if score is None:
            formatted_score = "N/A"
        else:
            formatted_score = f"{score:.2f}/100"

        print(f"{metric_name:<24} {formatted_score}")

    print("-" * 48)

    hallucination_status = result.get("contains_hallucination")

    if hallucination_status is True:
        print("Hallucination detected: YES")
    elif hallucination_status is False:
        print("Hallucination detected: NO")
    else:
        print("Hallucination detected: N/A")

# ============================================================
# 12. MAIN EXECUTION
# ============================================================

def main():
    """
    Run the complete answer-generation evaluation.
    """

    try:
        RESULTS_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        print("=" * 60)
        print("STAGE 3 - ANSWER GENERATION EVALUATION")
        print("=" * 60)

        print(f"Dataset: {DATASET_PATH}")
        print(f"Judge model: {JUDGE_MODEL}")
        print(f"Evaluation workers: {MAX_WORKERS}")
        print(f"Max concurrent Groq requests: {MAX_CONCURRENT_GROQ_REQUESTS}")
        print(f"Results folder: {RESULTS_DIR}")

        records = load_dataset(DATASET_PATH)

        print(
            f"\nLoaded {len(records)} dataset queries."
        )

        client = Groq(
            api_key=GROQ_API_KEY
        )

        results = evaluate_dataset(
            client,
            records,
        )

        print_hallucination_summary(results)

        results_csv_path = (
            RESULTS_DIR / "answer_generation_results.csv"
        )

        summary_csv_path = (
            RESULTS_DIR / "answer_generation_summary.csv"
        )

        details_json_path = (
            RESULTS_DIR / "answer_generation_details.json"
        )

        save_results_csv(
            results,
            results_csv_path,
        )

        save_summary_csv(
            results,
            summary_csv_path,
        )

        save_results_json(
            results,
            details_json_path,
        )

        evaluated_count = sum(
            result.get("status") == "evaluated"
            for result in results
        )

        skipped_count = sum(
            result.get("status", "").startswith("skipped")
            for result in results
        )

        failed_count = sum(
            result.get("status") == "failed"
            for result in results
        )

        print("\n" + "=" * 60)
        print("EVALUATION COMPLETED")
        print("=" * 60)

        print(f"Evaluated runs: {evaluated_count}")
        print(f"Skipped runs: {skipped_count}")
        print(f"Failed runs: {failed_count}")

        print("\nGenerated files:")
        print(f"- {results_csv_path}")
        print(f"- {summary_csv_path}")
        print(f"- {details_json_path}")

    except Exception as e:
        print(
            "Evaluation process failed "
            "(main[evaluate_answer_generation.py]):\n"
            f"{e}"
        )
        raise


if __name__ == "__main__":
    main()