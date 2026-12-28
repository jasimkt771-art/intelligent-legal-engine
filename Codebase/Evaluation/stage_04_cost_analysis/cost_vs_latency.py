
import csv
import json
import math
import statistics
import sys
import time
import uuid
from collections import defaultdict
from functools import wraps
from pathlib import Path
import os


# ------------------------------------------------------------
# 1. Paths and application imports
# ------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
IMPLEMENTATION_DIR = SCRIPT_DIR.parent.parent
CODEBASE_DIR = IMPLEMENTATION_DIR / "Codebase"
RESULTS_DIR = SCRIPT_DIR / "results"

if not CODEBASE_DIR.is_dir():
    raise FileNotFoundError(
        f"Codebase directory not found: {CODEBASE_DIR}"
    )

sys.path.insert(0, str(CODEBASE_DIR))
os.chdir(CODEBASE_DIR)

import app
import cache
import config
import llm
import memory
import retrieval

# ------------------------------------------------------------
# 2. Benchmark configuration
# ------------------------------------------------------------

SCENARIOS = (
    "original_query",
    "follow_up_query",
    "exact_cache_hit",
    "semantic_cache_hit",
)

RESULT_FILES = (
    "per_round_results.csv",
    "average_scenario_results.csv",
    "average_component_results.csv",
    "overall_summary.csv",
)

# These are fixed estimated allocations, not live provider billing.
COSTS = {
    "original_miss": {
        "Redis": 0.001000,
        "Pinecone": 0.006000,
        "Cohere": 0.002000,
        "Supabase": 0.002500,
        "Groq": 0.000750,
    },
    "follow_up_miss": {
        "Redis": 0.000500,
        "Pinecone": 0.004000,
        "Cohere": 0.002000,
        "Supabase": 0.002500,
        "Groq": 0.000750,
    },
    "exact_hit": {
        "Redis": 0.000500,
        "Pinecone": 0.000000,
        "Cohere": 0.000000,
        "Supabase": 0.002500,
        "Groq": 0.000000,
    },
    "semantic_hit": {
        "Redis": 0.000500,
        "Pinecone": 0.002000,
        "Cohere": 0.000000,
        "Supabase": 0.002500,
        "Groq": 0.000000,
    },
}

ACTIVE_METRICS = None
ACTIVE_META = None
ACTIVE_OPERATION = None

# Preserve the original Groq function and configured model.
ORIGINAL_GROQ_FUNCTION = llm.generate_groq_response
ORIGINAL_GROQ_MODEL = llm.GROQ_MODEL

# ------------------------------------------------------------
# Groq model fallback and request pacing
# ------------------------------------------------------------

GROQ_MODELS = (
    llm.GROQ_MODEL,
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
)

REQUEST_DELAY_SECONDS = 5
RATE_LIMIT_RETRY_SECONDS = 60

ACTIVE_GROQ_MODEL_INDEX = 0

# ------------------------------------------------------------
# 3. Evaluation dataset: 60 original/follow-up pairs
# ------------------------------------------------------------

DATASET = [
    {
        "id": "C-01",
        "category": "Direct / keyword-based",
        "original": "What does Article 14 say about equality before the law and equal protection of the laws?",
        "follow_up": "Does this protection apply equally to citizens and non-citizens?",
    },
    {
        "id": "C-02",
        "category": "Direct / keyword-based",
        "original": "What are the six freedoms guaranteed under Article 19(1)?",
        "follow_up": "Are all these freedoms available to every person living in India, or only to citizens?",
    },
    {
        "id": "C-03",
        "category": "Direct / keyword-based",
        "original": "What protections are provided under Article 20 against retrospective criminal laws, double jeopardy and self-incrimination?",
        "follow_up": "Do these protections apply even when a person is accused but has not yet been convicted?",
    },
    {
        "id": "C-04",
        "category": "Direct / keyword-based",
        "original": "What does Article 21 provide regarding the right to life and personal liberty?",
        "follow_up": "Can a person's personal liberty be taken away without following a procedure established by law?",
    },
    {
        "id": "C-05",
        "category": "Direct / keyword-based",
        "original": "What are the constitutional safeguards against arrest and detention under Article 22?",
        "follow_up": "Are these safeguards applicable to people detained under preventive detention laws as well?",
    },
    {
        "id": "C-06",
        "category": "Direct / keyword-based",
        "original": "What does Article 23 prohibit regarding human trafficking, begar and forced labour?",
        "follow_up": "Does this prohibition apply when a private individual, rather than the government, forces someone to work?",
    },
    {
        "id": "C-07",
        "category": "Direct / keyword-based",
        "original": "What does Article 24 say about the employment of children in factories, mines and hazardous occupations?",
        "follow_up": "Does the Constitution provide any broader protection for children's education and development?",
    },
    {
        "id": "C-08",
        "category": "Direct / keyword-based",
        "original": "What rights are guaranteed under Article 25 concerning freedom of religion?",
        "follow_up": "Can the State regulate religious practices in the interest of public order, morality or health?",
    },
    {
        "id": "C-09",
        "category": "Direct / keyword-based",
        "original": "What provisions does Article 32 make for the enforcement of Fundamental Rights?",
        "follow_up": "What kinds of writs can the Supreme Court issue when someone approaches it under this Article?",
    },
    {
        "id": "C-10",
        "category": "Direct / keyword-based",
        "original": "What does Article 51A prescribe as the Fundamental Duties of Indian citizens?",
        "follow_up": "Are citizens legally required to perform every Fundamental Duty, and what happens if they fail to do so?",
    },
    {
        "id": "C-11",
        "category": "Semantic / paraphrased",
        "original": "Can the government treat two people differently without a valid constitutional reason?",
        "follow_up": "What if the two people belong to different social or economic groups?",
    },
    {
        "id": "C-12",
        "category": "Semantic / paraphrased",
        "original": "Can Indian citizens peacefully gather in public places to express their opinions?",
        "follow_up": "Can the authorities impose restrictions on such gatherings even when they are peaceful?",
    },
    {
        "id": "C-13",
        "category": "Semantic / paraphrased",
        "original": "Can someone be punished under a law that was introduced after the act was committed?",
        "follow_up": "Would the position be different if the later law imposed a lighter punishment?",
    },
    {
        "id": "C-14",
        "category": "Semantic / paraphrased",
        "original": "Does the Constitution protect a person from being forced to give evidence against themselves in a criminal case?",
        "follow_up": "Does this protection also cover statements made voluntarily by the accused?",
    },
    {
        "id": "C-15",
        "category": "Semantic / paraphrased",
        "original": "Can the government restrict where a person chooses to live within India?",
        "follow_up": "Are there constitutional exceptions that allow restrictions on movement or residence in certain areas?",
    },
    {
        "id": "C-16",
        "category": "Semantic / paraphrased",
        "original": "Is a person allowed to follow and practise a religion of their choice in India?",
        "follow_up": "Does this freedom also allow a person to convert another individual to their religion?",
    },
    {
        "id": "C-17",
        "category": "Semantic / paraphrased",
        "original": "Can a linguistic or religious minority establish and manage its own educational institution?",
        "follow_up": "Does the minority have complete freedom to decide who can be admitted to that institution?",
    },
    {
        "id": "C-18",
        "category": "Semantic / paraphrased",
        "original": "Does the Constitution protect people from being denied access to public places because of their caste?",
        "follow_up": "Does this protection extend to privately owned shops and places of public use?",
    },
    {
        "id": "C-19",
        "category": "Semantic / paraphrased",
        "original": "Can the government make special arrangements to improve educational opportunities for disadvantaged communities?",
        "follow_up": "Can similar special provisions be made for admission to educational institutions?",
    },
    {
        "id": "C-20",
        "category": "Semantic / paraphrased",
        "original": "Is there a constitutional provision that allows citizens to approach the courts when their Fundamental Rights are violated?",
        "follow_up": "Can a person approach a High Court directly instead of going to the Supreme Court?",
    },
    {
        "id": "C-21",
        "category": "Vague / ambiguous",
        "original": "What rights does a person have when the government interferes with their freedom?",
        "follow_up": "What if the government claims that the restriction is necessary for national security?",
    },
    {
        "id": "C-22",
        "category": "Vague / ambiguous",
        "original": "What constitutional provisions deal with equality and discrimination?",
        "follow_up": "Do these provisions also address discrimination in public employment?",
    },
    {
        "id": "C-23",
        "category": "Vague / ambiguous",
        "original": "Can the government limit people's freedom for the sake of public safety?",
        "follow_up": "Who determines whether a restriction is reasonable and necessary?",
    },
    {
        "id": "C-24",
        "category": "Vague / ambiguous",
        "original": "What protection does someone have if they are treated unfairly by a public authority?",
        "follow_up": "Can the person challenge the authority's decision before a constitutional court?",
    },
    {
        "id": "C-25",
        "category": "Vague / ambiguous",
        "original": "Which Articles deal with religious freedom and minority rights?",
        "follow_up": "Do these rights also protect minority institutions from government interference?",
    },
    {
        "id": "C-26",
        "category": "Vague / ambiguous",
        "original": "What happens if a law conflicts with the rights guaranteed by the Constitution?",
        "follow_up": "Does the entire law become invalid, or only the part that conflicts with those rights?",
    },
    {
        "id": "C-27",
        "category": "Vague / ambiguous",
        "original": "Can the State make exceptions to equality when helping disadvantaged groups?",
        "follow_up": "Are there constitutional limits on how far the State can go when creating such exceptions?",
    },
    {
        "id": "C-28",
        "category": "Vague / ambiguous",
        "original": "What constitutional provisions concern the powers and independence of the judiciary?",
        "follow_up": "How does the Constitution protect judges from arbitrary removal from office?",
    },
    {
        "id": "C-29",
        "category": "Vague / ambiguous",
        "original": "Under what circumstances can the government restrict individual freedoms?",
        "follow_up": "Are restrictions on freedom of speech governed by the same grounds as restrictions on freedom of movement?",
    },
    {
        "id": "C-30",
        "category": "Vague / ambiguous",
        "original": "What protections exist for people who are unable to defend their rights against the State?",
        "follow_up": "Can someone else approach the court on behalf of a person who cannot do so themselves?",
    },
    {
        "id": "C-31",
        "category": "Multi-Article",
        "original": "Compare Articles 14, 15 and 16 regarding equality and protection against discrimination.",
        "follow_up": "How do these Articles differ in their treatment of reservations and affirmative action?",
    },
    {
        "id": "C-32",
        "category": "Multi-Article",
        "original": "Which constitutional provisions protect freedom of speech, peaceful assembly and the formation of associations?",
        "follow_up": "Can the government restrict all three freedoms on grounds of public order?",
    },
    {
        "id": "C-33",
        "category": "Multi-Article",
        "original": "Explain how Articles 20, 21 and 22 protect individuals involved in criminal proceedings or taken into custody.",
        "follow_up": "Which of these protections apply before a person is formally charged with an offence?",
    },
    {
        "id": "C-34",
        "category": "Multi-Article",
        "original": "Which provisions protect children from exploitation and support their access to education?",
        "follow_up": "Do these provisions place any specific responsibility on the State to provide free and compulsory education?",
    },
    {
        "id": "C-35",
        "category": "Multi-Article",
        "original": "Compare Articles 25, 26, 27 and 28 concerning freedom of religion.",
        "follow_up": "Which of these Articles specifically deals with religious instruction in educational institutions?",
    },
    {
        "id": "C-36",
        "category": "Multi-Article",
        "original": "How does the Constitution protect the cultural identity and educational interests of minority communities?",
        "follow_up": "Can minority communities preserve their language and script through educational institutions?",
    },
    {
        "id": "C-37",
        "category": "Multi-Article",
        "original": "Explain the relationship between Articles 32 and 226 in enforcing constitutional rights.",
        "follow_up": "Can High Courts issue writs for purposes beyond the enforcement of Fundamental Rights?",
    },
    {
        "id": "C-38",
        "category": "Multi-Article",
        "original": "Which constitutional provisions establish the relationship between the Union and State governments in legislative matters?",
        "follow_up": "What happens when both Parliament and a State Legislature make conflicting laws on a subject in the Concurrent List?",
    },
    {
        "id": "C-39",
        "category": "Multi-Article",
        "original": "What do Articles 352, 356 and 360 provide regarding the different types of constitutional emergencies?",
        "follow_up": "Do all three types of emergencies have the same effect on the distribution of powers between the Union and States?",
    },
    {
        "id": "C-40",
        "category": "Multi-Article",
        "original": "Which provisions establish the constitutional framework for the President, Prime Minister, Council of Ministers and Parliament?",
        "follow_up": "What constitutional role does the Council of Ministers play in advising the President?",
    },
    {
        "id": "C-41",
        "category": "Conversational follow-up",
        "original": "What does Article 19 guarantee regarding freedom of speech and expression?",
        "follow_up": "Can this freedom be restricted by the government? If so, on what grounds?",
    },
    {
        "id": "C-42",
        "category": "Conversational follow-up",
        "original": "What constitutional safeguards are available to a person who has been arrested?",
        "follow_up": "Within how much time must that person be produced before a magistrate?",
    },
    {
        "id": "C-43",
        "category": "Conversational follow-up",
        "original": "What protections does the Constitution provide against discrimination based on caste?",
        "follow_up": "Does it also allow the government to provide reservations for disadvantaged communities?",
    },
    {
        "id": "C-44",
        "category": "Conversational follow-up",
        "original": "What rights do religious and linguistic minorities have regarding education?",
        "follow_up": "Can the government acquire the property of an educational institution established and administered by a minority?",
    },
    {
        "id": "C-45",
        "category": "Conversational follow-up",
        "original": "What powers does the President have under the Constitution when a national emergency is declared?",
        "follow_up": "Does declaring an emergency affect the enforcement of Fundamental Rights?",
    },
    {
        "id": "C-46",
        "category": "Conversational follow-up",
        "original": "What does Article 21 say about the right to life and personal liberty?",
        "follow_up": "Does the right to privacy form part of this constitutional protection?",
    },
    {
        "id": "C-47",
        "category": "Conversational follow-up",
        "original": "What does Article 17 provide regarding the abolition of untouchability?",
        "follow_up": "Does this prohibition apply to discriminatory practices carried out by private individuals as well as the State?",
    },
    {
        "id": "C-48",
        "category": "Conversational follow-up",
        "original": "What protection does Article 29 provide for the cultural and educational interests of minorities?",
        "follow_up": "Can a citizen be denied admission to a State-maintained or State-aided educational institution solely on the grounds mentioned in Article 29(2)?",
    },
    {
        "id": "C-49",
        "category": "Conversational follow-up",
        "original": "What does Article 32 allow a person to do when their Fundamental Rights are violated?",
        "follow_up": "Can the Supreme Court issue directions or orders other than the five traditional writs under this Article?",
    },
    {
        "id": "C-50",
        "category": "Conversational follow-up",
        "original": "What is the constitutional process for amending the Constitution under Article 368?",
        "follow_up": "Can Parliament use its amendment power to alter any part of the Constitution without constitutional limits?",
    },
    {
        "id": "C-51",
        "category": "Out-of-scope",
        "original": "What exact prison sentence must a person receive for committing theft in India?",
        "follow_up": "Does the Constitution specify different prison sentences depending on the value of the stolen property?",
    },
    {
        "id": "C-52",
        "category": "Out-of-scope",
        "original": "What is the exact procedure for filing an FIR at a police station under Indian criminal procedure law?",
        "follow_up": "What is the exact time limit within which the police must register an FIR after receiving information about a cognisable offence?",
    },
    {
        "id": "C-53",
        "category": "Out-of-scope",
        "original": "How much compensation must a victim receive after being injured in a road accident?",
        "follow_up": "What formula is used to calculate compensation based on the victim's age and income?",
    },
    {
        "id": "C-54",
        "category": "Out-of-scope",
        "original": "What is the exact income-tax rate applicable to an individual earning ₹10 lakh annually?",
        "follow_up": "Are there different tax rates depending on which income-tax regime the individual chooses?",
    },
    {
        "id": "C-55",
        "category": "Out-of-scope",
        "original": "What is the complete procedure for obtaining anticipatory bail in India?",
        "follow_up": "Which court should an individual approach first when applying for anticipatory bail?",
    },
    {
        "id": "C-56",
        "category": "Out-of-scope",
        "original": "What documents must a person submit when applying for a passport?",
        "follow_up": "How long does the passport office usually take to issue a passport after receiving a complete application?",
    },
    {
        "id": "C-57",
        "category": "Out-of-scope",
        "original": "What is the exact punishment for committing murder under Indian criminal law?",
        "follow_up": "Are there circumstances in which a murder conviction can result in a sentence other than life imprisonment or the death penalty?",
    },
    {
        "id": "C-58",
        "category": "Out-of-scope",
        "original": "What is the prescribed limitation period for filing a civil suit for recovery of money?",
        "follow_up": "From which date does the limitation period begin when the debt becomes payable?",
    },
    {
        "id": "C-59",
        "category": "Out-of-scope",
        "original": "Which government department should a person contact to obtain a driving licence, and what documents are required?",
        "follow_up": "What is the minimum age required to obtain a driving licence for a private motor vehicle?",
    },
    {
        "id": "C-60",
        "category": "Out-of-scope",
        "original": "What is the exact procedure for calculating the monthly maintenance amount payable to a divorced spouse?",
        "follow_up": "What percentage of the paying spouse's monthly income must legally be provided as maintenance?",
    },
]


def is_rate_limit_error(error):
    """Return True only for Groq rate-limit responses."""
    status_code = getattr(error, "status_code", None)
    error_message = str(error).lower()

    return (
        status_code == 429
        or "rate_limit_exceeded" in error_message
        or "rate limit" in error_message
    )


def is_daily_rate_limit(error):
    """Identify daily quota exhaustion, which waiting cannot fix."""
    error_message = str(error).lower()

    daily_indicators = (
        "per day",
        "daily limit",
        "tokens per day",
        "requests per day",
        "tpd",
        "rpd",
    )

    return any(indicator in error_message for indicator in daily_indicators)


def generate_groq_with_fallback(prompt):
    """Try the configured Groq model, then rotate on rate limits."""
    global ACTIVE_GROQ_MODEL_INDEX

    while ACTIVE_GROQ_MODEL_INDEX < len(GROQ_MODELS):
        model = GROQ_MODELS[ACTIVE_GROQ_MODEL_INDEX]
        llm.GROQ_MODEL = model

        for attempt in range(2):
            try:
                response = ORIGINAL_GROQ_FUNCTION(prompt)
                print(f"Groq response generated using: {model}")
                return response

            except Exception as error:
                if not is_rate_limit_error(error):
                    print(
                        f"Groq request failed for {model} "
                        f"(generate_groq_with_fallback[cost_vs_latency.py]):\n"
                        f"{error}"
                    )
                    raise

                if is_daily_rate_limit(error):
                    print(f"Daily quota exhausted for {model}. Switching model.")
                    break

                if attempt == 0:
                    print(
                        f"Minute-based rate limit reached for {model}. "
                        f"Retrying in {RATE_LIMIT_RETRY_SECONDS} seconds."
                    )
                    time.sleep(RATE_LIMIT_RETRY_SECONDS)
                else:
                    print(f"Rate limit persists for {model}. Switching model.")

        ACTIVE_GROQ_MODEL_INDEX += 1

    raise RuntimeError(
        "All configured Groq models exhausted their available rate limits."
    )

# ------------------------------------------------------------
# 4. Function 1: setup
# ------------------------------------------------------------

def setup():
    try:
        if len(DATASET) != 60:
            raise ValueError(
                f"Expected 60 test cases, found {len(DATASET)}."
            )

        if len({item["id"] for item in DATASET}) != 60:
            raise ValueError("Dataset contains duplicate IDs.")

        for item in DATASET:
            if not item["original"].strip() or not item["follow_up"].strip():
                raise ValueError(f"Empty query found in {item['id']}.")

        if config.LLM_PROVIDER != config.GROQ:
            raise RuntimeError(
                "This benchmark expects GROQ as the configured primary provider. "
                f"Current provider: {config.LLM_PROVIDER}"
            )

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)

        # Start each run with fresh CSV files.
        for filename in RESULT_FILES:
            file_path = RESULTS_DIR / filename
            if file_path.exists():
                file_path.unlink()

        redis_client, cache_index = cache.connect_to_cache()

        if redis_client is None:
            raise ConnectionError("Redis connection is unavailable.")

        if cache_index is None:
            raise ConnectionError("Semantic cache connection is unavailable.")

        return redis_client, cache_index

    except (ValueError, RuntimeError, ConnectionError, FileNotFoundError) as e:
        print(f"Setup failed(setup[cost_vs_latency.py]):\n{e}")
        raise

    except Exception as e:
        print(f"Unexpected setup error(setup[cost_vs_latency.py]):\n{e}")
        raise


# ------------------------------------------------------------
# 5. Function 2: instrument_functions
# ------------------------------------------------------------

def instrument_functions():
    """
    Wrap existing functions to record their execution time.
    The original application functions are still executed unchanged.
    """
    original_functions = []

    def wrap_function(module, function_name, metric_name,
                      before=None, after=None):
        original = getattr(module, function_name)

        @wraps(original)
        def timed_function(*args, **kwargs):
            global ACTIVE_OPERATION

            previous_operation = ACTIVE_OPERATION

            if before:
                before()

            start_time = time.perf_counter()

            try:
                result = original(*args, **kwargs)

                if after:
                    after(result)

                return result

            finally:
                elapsed_ms = (time.perf_counter() - start_time) * 1000

                if ACTIVE_METRICS is not None:
                    ACTIVE_METRICS[metric_name].append(elapsed_ms)

                ACTIVE_OPERATION = previous_operation

        setattr(module, function_name, timed_function)
        original_functions.append((module, function_name, original))

    def set_operation(operation):
        def callback():
            global ACTIVE_OPERATION
            ACTIVE_OPERATION = operation
        return callback

    def record_exact_hit(result):
        if ACTIVE_META is not None:
            ACTIVE_META["exact_cache_hit"] = bool(result)

    def record_semantic_hit(result):
        if ACTIVE_META is not None:
            ACTIVE_META["semantic_cache_hit"] = bool(result)

    def record_matches(result):
        if ACTIVE_META is not None:
            ACTIVE_META["legal_match_count"] = len(result)

    def record_generation(result):
        if ACTIVE_META is not None:
            llm_result, attempts = result
            ACTIVE_META["llm_attempts"] = attempts
            ACTIVE_META["is_follow_up"] = llm_result["is_follow_up"]

    # Supabase operations.
    wrap_function(memory, "fetch_history", "supabase_fetch_history_ms")
    wrap_function(app, "save_turn", "supabase_save_turn_ms")

    # Redis exact-cache operations.
    wrap_function(
        cache,
        "check_exact_cache",
        "redis_exact_lookup_ms",
        after=record_exact_hit,
    )
    wrap_function(cache, "save_exact_cache", "redis_exact_save_ms")

    # Semantic-cache operations.
    wrap_function(
        cache,
        "check_semantic_cache",
        "semantic_cache_check_total_ms",
        before=set_operation("semantic_lookup"),
        after=record_semantic_hit,
    )
    wrap_function(
        cache,
        "save_semantic_cache",
        "semantic_cache_save_total_ms",
        before=set_operation("semantic_save"),
    )

    def record_embedding(result):
        if ACTIVE_METRICS is None:
            return

        metric = (
            "semantic_lookup_embedding_ms"
            if ACTIVE_OPERATION == "semantic_lookup"
            else "semantic_save_embedding_ms"
        )

        # The embedding wrapper records the duration directly.
        return

    original_embed = cache.embed_query

    @wraps(original_embed)
    def timed_embed(*args, **kwargs):
        start_time = time.perf_counter()

        try:
            return original_embed(*args, **kwargs)

        finally:
            elapsed_ms = (time.perf_counter() - start_time) * 1000

            if ACTIVE_METRICS is not None:
                metric = (
                    "semantic_lookup_embedding_ms"
                    if ACTIVE_OPERATION == "semantic_lookup"
                    else "semantic_save_embedding_ms"
                )
                ACTIVE_METRICS[metric].append(elapsed_ms)

    cache.embed_query = timed_embed
    original_functions.append((cache, "embed_query", original_embed))

    # Legal retrieval operations.
    wrap_function(
        retrieval,
        "generate_query_vectors",
        "legal_query_vector_generation_ms",
    )
    wrap_function(
        retrieval,
        "hybrid_search",
        "legal_pinecone_search_ms",
        after=record_matches,
    )
    wrap_function(
        retrieval,
        "rerank_results",
        "cohere_reranking_ms",
    )

    # LLM provider calls: each actual Groq attempt is timed separately.
    wrap_function(llm, "generate_groq_response", "groq_attempt_ms")
    wrap_function(llm, "generate_gemini_response", "gemini_fallback_ms")

    # Total generation includes the provider calls and response validation.
    wrap_function(
        app,
        "generate_response",
        "total_generation_ms",
        after=record_generation,
    )

    return original_functions


# ------------------------------------------------------------
# 6. Function 3: run_scenario
# ------------------------------------------------------------

def run_scenario(
    test_case,
    scenario,
    query,
    session_id,
    redis_client,
    cache_index,
):
    global ACTIVE_METRICS, ACTIVE_META, ACTIVE_OPERATION

    ACTIVE_METRICS = defaultdict(list)
    ACTIVE_META = {
        "exact_cache_hit": False,
        "semantic_cache_hit": False,
        "legal_match_count": None,
        "llm_attempts": 0,
        "is_follow_up": None,
    }
    ACTIVE_OPERATION = None

    print("\n" + "-" * 70)
    print(f"{test_case['id']} — {scenario.upper()}")
    print(f"Query: {query}")

    time.sleep(REQUEST_DELAY_SECONDS)

    start_time = time.perf_counter()
    status = "success"
    response = ""
    error_message = ""

    try:
        response = app.process_query(
            query,
            session_id,
            redis_client,
            cache_index,
        )

        if not isinstance(response, str) or not response.strip():
            raise ValueError("Application returned an empty response.")

    except Exception as e:
        status = "failed"
        error_message = str(e)
        print(f"Request failed: {e}")

    overall_latency_ms = (time.perf_counter() - start_time) * 1000

    exact_hit = ACTIVE_META["exact_cache_hit"]
    semantic_hit = ACTIVE_META["semantic_cache_hit"]

    if exact_hit:
        actual_path = "exact_hit"
    elif semantic_hit:
        actual_path = "semantic_hit"
    else:
        actual_path = "miss"

    # Select the allocation based on what actually happened.
    if actual_path == "exact_hit":
        cost_type = "exact_hit"
    elif actual_path == "semantic_hit":
        cost_type = "semantic_hit"
    elif scenario == "follow_up_query":
        cost_type = "follow_up_miss"
    else:
        cost_type = "original_miss"

    component_costs = COSTS[cost_type]
    allocated_cost = sum(component_costs.values())

    # Derive non-overlapping semantic query/upsert estimates.
    lookup_total = sum(ACTIVE_METRICS["semantic_cache_check_total_ms"])
    lookup_embedding = sum(ACTIVE_METRICS["semantic_lookup_embedding_ms"])

    save_total = sum(ACTIVE_METRICS["semantic_cache_save_total_ms"])
    save_embedding = sum(ACTIVE_METRICS["semantic_save_embedding_ms"])

    semantic_query_ms = max(0.0, lookup_total - lookup_embedding)
    semantic_upsert_ms = max(0.0, save_total - save_embedding)

    groq_attempts = ACTIVE_METRICS["groq_attempt_ms"]

    row = {
        "test_id": test_case["id"],
        "category": test_case["category"],
        "scenario": scenario,
        "query": query,
        "session_id": session_id,
        "status": status,
        "error": error_message,
        "overall_latency_ms": overall_latency_ms,
        "cache_outcome": actual_path,
        "exact_cache_hit": exact_hit,
        "semantic_cache_hit": semantic_hit,
        "is_follow_up": ACTIVE_META["is_follow_up"],
        "llm_attempts": ACTIVE_META["llm_attempts"],
        "groq_attempt_1_ms": groq_attempts[0] if len(groq_attempts) > 0 else None,
        "groq_attempt_2_ms": groq_attempts[1] if len(groq_attempts) > 1 else None,
        "groq_attempt_3_ms": groq_attempts[2] if len(groq_attempts) > 2 else None,
        "average_groq_attempt_ms": (
            statistics.mean(groq_attempts) if groq_attempts else None
        ),
        "total_generation_ms": sum(ACTIVE_METRICS["total_generation_ms"])
        or None,
        "supabase_fetch_history_ms": sum(
            ACTIVE_METRICS["supabase_fetch_history_ms"]
        ) or None,
        "supabase_save_turn_ms": sum(
            ACTIVE_METRICS["supabase_save_turn_ms"]
        ) or None,
        "redis_exact_lookup_ms": sum(
            ACTIVE_METRICS["redis_exact_lookup_ms"]
        ) or None,
        "redis_exact_save_ms": sum(
            ACTIVE_METRICS["redis_exact_save_ms"]
        ) or None,
        "semantic_embedding_lookup_ms": lookup_embedding or None,
        "semantic_query_ms": semantic_query_ms or None,
        "semantic_embedding_save_ms": save_embedding or None,
        "semantic_upsert_ms": semantic_upsert_ms or None,
        "legal_query_vector_generation_ms": sum(
            ACTIVE_METRICS["legal_query_vector_generation_ms"]
        ) or None,
        "legal_pinecone_search_ms": sum(
            ACTIVE_METRICS["legal_pinecone_search_ms"]
        ) or None,
        "legal_match_count": ACTIVE_META["legal_match_count"],
        "cohere_reranking_ms": sum(
            ACTIVE_METRICS["cohere_reranking_ms"]
        ) or None,
        "gemini_fallback_ms": sum(
            ACTIVE_METRICS["gemini_fallback_ms"]
        ) or None,
        "cost_type": cost_type,
        "redis_cost": component_costs["Redis"],
        "pinecone_cost": component_costs["Pinecone"],
        "cohere_cost": component_costs["Cohere"],
        "supabase_cost": component_costs["Supabase"],
        "groq_cost": component_costs["Groq"],
        "allocated_cost": allocated_cost,
        "response": response,
    }

    # Print component timings for this request.
    print(f"Status: {status}")
    print(f"Overall latency: {overall_latency_ms:.2f} ms")
    print(f"Cache outcome: {actual_path}")
    print(f"Allocated cost: ${allocated_cost:.6f}")

    timing_fields = [
        ("Supabase fetch history", "supabase_fetch_history_ms"),
        ("Supabase save turn", "supabase_save_turn_ms"),
        ("Redis exact lookup", "redis_exact_lookup_ms"),
        ("Redis exact save", "redis_exact_save_ms"),
        ("Semantic embedding (lookup)", "semantic_embedding_lookup_ms"),
        ("Semantic cache query", "semantic_query_ms"),
        ("Semantic embedding (save)", "semantic_embedding_save_ms"),
        ("Semantic cache upsert", "semantic_upsert_ms"),
        ("Legal query vector generation", "legal_query_vector_generation_ms"),
        ("Legal Pinecone search", "legal_pinecone_search_ms"),
        ("Cohere reranking", "cohere_reranking_ms"),
        ("Groq attempt 1", "groq_attempt_1_ms"),
        ("Groq attempt 2", "groq_attempt_2_ms"),
        ("Groq attempt 3", "groq_attempt_3_ms"),
        ("Total generation", "total_generation_ms"),
    ]

    for label, field in timing_fields:
        value = row[field]
        display = f"{value:.2f} ms" if value is not None else "Not executed"
        print(f"{label}: {display}")

    print(f"Legal match count: {row['legal_match_count']}")
    print(f"LLM attempts: {row['llm_attempts']}")

    return row


# ------------------------------------------------------------
# 7. Function 4: run_round
# ------------------------------------------------------------

def run_round(
    round_number,
    test_case,
    redis_client,
    cache_index,
):
    print("\n" + "=" * 70)
    print(f"ROUND {round_number} / {len(DATASET)} — {test_case['id']}")
    print("=" * 70)

    # Clear the caches once before the four scenarios.
    cache.clear_cache(redis_client, cache_index)

    # Original and follow-up share this session.
    conversation_session = str(uuid.uuid4())

    # Cache replays use separate sessions to avoid prior conversation context.
    exact_session = str(uuid.uuid4())
    semantic_session = str(uuid.uuid4())

    rows = []

    # Scenario 1: original query should normally be a cache miss.
    rows.append(
        run_scenario(
            test_case,
            "original_query",
            test_case["original"],
            conversation_session,
            redis_client,
            cache_index,
        )
    )

    # Scenario 2: follow-up runs immediately in the same session.
    rows.append(
        run_scenario(
            test_case,
            "follow_up_query",
            test_case["follow_up"],
            conversation_session,
            redis_client,
            cache_index,
        )
    )

    # Scenario 3: replay the exact original query in a fresh session.
    rows.append(
        run_scenario(
            test_case,
            "exact_cache_hit",
            test_case["original"],
            exact_session,
            redis_client,
            cache_index,
        )
    )

    # Scenario 4: add whitespace to avoid an exact Redis key match.
    semantic_query = test_case["original"] + " "

    rows.append(
        run_scenario(
            test_case,
            "semantic_cache_hit",
            semantic_query,
            semantic_session,
            redis_client,
            cache_index,
        )
    )

    return rows


# ------------------------------------------------------------
# 8. Function 5: calculate_results
# ------------------------------------------------------------

def calculate_results(rows):
    def percentile(values, percentile_value):
        values = sorted(values)

        if not values:
            return None

        if len(values) == 1:
            return values[0]

        # Linear interpolation between adjacent sorted observations.
        position = (len(values) - 1) * percentile_value
        lower_index = math.floor(position)
        upper_index = math.ceil(position)

        if lower_index == upper_index:
            return values[lower_index]

        fraction = position - lower_index

        return (
            values[lower_index] * (1 - fraction)
            + values[upper_index] * fraction
        )

    def latency_statistics(values):
        values = [value for value in values if value is not None]

        if not values:
            return {
                "average_ms": None,
                "median_ms": None,
                "p95_ms": None,
                "minimum_ms": None,
                "maximum_ms": None,
            }

        return {
            "average_ms": statistics.mean(values),
            "median_ms": statistics.median(values),
            "p95_ms": percentile(values, 0.95),
            "minimum_ms": min(values),
            "maximum_ms": max(values),
        }

    scenario_rows = []
    component_rows = []

    latency_fields = {
        "overall_request": "overall_latency_ms",
        "Supabase fetch history": "supabase_fetch_history_ms",
        "Supabase save turn": "supabase_save_turn_ms",
        "Redis exact lookup": "redis_exact_lookup_ms",
        "Redis exact save": "redis_exact_save_ms",
        "Semantic embedding lookup": "semantic_embedding_lookup_ms",
        "Semantic cache query": "semantic_query_ms",
        "Semantic embedding save": "semantic_embedding_save_ms",
        "Semantic cache upsert": "semantic_upsert_ms",
        "Legal query vector generation": "legal_query_vector_generation_ms",
        "Legal Pinecone search": "legal_pinecone_search_ms",
        "Cohere reranking": "cohere_reranking_ms",
        "Groq attempt 1": "groq_attempt_1_ms",
        "Groq attempt 2": "groq_attempt_2_ms",
        "Groq attempt 3": "groq_attempt_3_ms",
        "Total generation": "total_generation_ms",
    }

    for scenario in SCENARIOS:
        selected = [row for row in rows if row["scenario"] == scenario]
        successful = [row for row in selected if row["status"] == "success"]

        stats = latency_statistics(
            [row["overall_latency_ms"] for row in successful]
        )

        scenario_rows.append(
            {
                "scenario": scenario,
                "request_count": len(selected),
                "successful_requests": len(successful),
                "failed_requests": len(selected) - len(successful),
                **stats,
                "average_allocated_cost": (
                    statistics.mean(row["allocated_cost"] for row in selected)
                    if selected else None
                ),
                "total_allocated_cost": sum(
                    row["allocated_cost"] for row in selected
                ),
            }
        )

        for component, field in latency_fields.items():
            values = [row[field] for row in selected if row[field] is not None]

            component_rows.append(
                {
                    "scenario": scenario,
                    "component": component,
                    "executed_count": len(values),
                    **latency_statistics(values),
                }
            )

    # Component allocations by scenario.
    cost_fields = {
        "Redis": "redis_cost",
        "Pinecone": "pinecone_cost",
        "Cohere": "cohere_cost",
        "Supabase": "supabase_cost",
        "Groq": "groq_cost",
    }

    component_cost_rows = []

    for scenario in SCENARIOS:
        selected = [row for row in rows if row["scenario"] == scenario]

        for component, field in cost_fields.items():
            component_cost_rows.append(
                {
                    "scenario": scenario,
                    "component": component,
                    "total_allocated_cost": sum(
                        row[field] for row in selected
                    ),
                    "average_allocated_cost_per_request": (
                        statistics.mean(row[field] for row in selected)
                        if selected else None
                    ),
                }
            )

    successful_rows = [row for row in rows if row["status"] == "success"]

    exact_hits = sum(row["exact_cache_hit"] for row in rows)
    semantic_hits = sum(row["semantic_cache_hit"] for row in rows)

    follow_up_rows = [
        row for row in rows if row["scenario"] == "follow_up_query"
    ]

    classified_follow_ups = sum(
        row["is_follow_up"] is True for row in follow_up_rows
    )

    unclassified_follow_ups = sum(
        row["is_follow_up"] is None for row in follow_up_rows
    )

    unexpected_cache_hits = sum(
        row["cache_outcome"] != "miss"
        for row in rows
        if row["scenario"] in ("original_query", "follow_up_query")
    )

    unexpected_cache_misses = sum(
        row["cache_outcome"] != "exact_hit"
        for row in rows
        if row["scenario"] == "exact_cache_hit"
    ) + sum(
        row["cache_outcome"] != "semantic_hit"
        for row in rows
        if row["scenario"] == "semantic_cache_hit"
    )

    overall_stats = latency_statistics(
        [row["overall_latency_ms"] for row in successful_rows]
    )

    overall_summary = [
        {"metric": key, "value": value}
        for key, value in overall_stats.items()
    ]

    validation_metrics = {
        "total_requests": len(rows),
        "successful_requests": len(successful_rows),
        "failed_requests": len(rows) - len(successful_rows),
        "verified_exact_cache_hits": exact_hits,
        "verified_semantic_cache_hits": semantic_hits,
        "follow_ups_classified_true": classified_follow_ups,
        "follow_ups_not_classified": unclassified_follow_ups,
        "unexpected_cache_hits_on_original_or_follow_up": unexpected_cache_hits,
        "unexpected_cache_misses_on_replay": unexpected_cache_misses,
    }

    for metric, value in validation_metrics.items():
        overall_summary.append({"metric": metric, "value": value})

    return scenario_rows, component_rows, component_cost_rows, overall_summary


# ------------------------------------------------------------
# 9. Function 6: save_results
# ------------------------------------------------------------

def save_results(rows):
    scenario_rows, component_rows, component_cost_rows, overall_summary = (
        calculate_results(rows)
    )

    def write_csv(filename, data):
        if not data:
            return

        file_path = RESULTS_DIR / filename

        with file_path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(data[0].keys()),
            )
            writer.writeheader()
            writer.writerows(data)

    # Keep one row per measured request.
    per_round_rows = []

    for row in rows:
        clean_row = dict(row)
        clean_row["response"] = (
            clean_row["response"].replace("\n", " ")
            if clean_row["response"] else ""
        )
        per_round_rows.append(clean_row)

    write_csv("per_round_results.csv", per_round_rows)
    write_csv("average_scenario_results.csv", scenario_rows)

    # Include both component latency and component cost summaries.
    write_csv("average_component_results.csv", component_rows)
    write_csv(
        "overall_summary.csv",
        overall_summary,
    )

    # Store component costs in the scenario CSV as separate rows is avoided;
    # they are printed in the terminal report below.
    print(f"\nResults saved to: {RESULTS_DIR}")


# ------------------------------------------------------------
# 10. Function 7: main
# ------------------------------------------------------------

def main():
    rows = []
    original_functions = []

    try:
        redis_client, cache_index = setup()

        if not hasattr(llm, "generate_groq_response"):
            raise AttributeError(
                "llm.generate_groq_response was not found."
            )

        # Preserve the original function and model for restoration.
        ORIGINAL_GROQ_FUNCTION = llm.generate_groq_response
        ORIGINAL_GROQ_MODEL = llm.GROQ_MODEL

        # Route all benchmark Groq calls through the fallback wrapper.
        llm.generate_groq_response = generate_groq_with_fallback

        # One unmeasured call to warm up the configured Groq model.
        print("\nRunning one unmeasured Groq warm-up request...")

        llm.generate_groq_response(
            'Return exactly this JSON: '
            '{"answer":"warm-up complete","is_follow_up":false}'
        )

        print("Groq warm-up completed. It will not be included in results.")

        original_functions = instrument_functions()

        for round_number, test_case in enumerate(DATASET, start=1):
            round_rows = run_round(
                round_number,
                test_case,
                redis_client,
                cache_index,
            )

            rows.extend(round_rows)

            # Save after every pair so completed results survive interruption.
            save_results(rows)

        scenario_rows, component_rows, component_cost_rows, overall_summary = (
            calculate_results(rows)
        )

        print("\n" + "=" * 70)
        print("FINAL COST AND LATENCY REPORT")
        print("=" * 70)

        successful_rows = [row for row in rows if row["status"] == "success"]

        print("\nOVERALL LATENCY")
        print("-" * 70)

        for item in overall_summary:
            if item["metric"].endswith("_ms"):
                print(f"{item['metric']}: {item['value']}")

        print("\nSCENARIO-BASED LATENCY AND COST")
        print("-" * 70)

        for item in scenario_rows:
            print(f"\n{item['scenario']}")
            print(f"Requests: {item['request_count']}")
            print(f"Successful: {item['successful_requests']}")
            print(f"Failed: {item['failed_requests']}")
            print(f"Average latency: {item['average_ms']}")
            print(f"Median latency: {item['median_ms']}")
            print(f"P95 latency: {item['p95_ms']}")
            print(f"Minimum latency: {item['minimum_ms']}")
            print(f"Maximum latency: {item['maximum_ms']}")
            print(f"Average allocated cost/request: {item['average_allocated_cost']}")
            print(f"Total allocated cost: {item['total_allocated_cost']}")

        print("\nCOMPONENT LATENCY BY SCENARIO")
        print("-" * 70)

        for item in component_rows:
            if item["executed_count"] == 0:
                continue

            print(
                f"{item['scenario']} | {item['component']} | "
                f"Average: {item['average_ms']:.2f} ms | "
                f"Median: {item['median_ms']:.2f} ms | "
                f"P95: {item['p95_ms']:.2f} ms | "
                f"Min: {item['minimum_ms']:.2f} ms | "
                f"Max: {item['maximum_ms']:.2f} ms"
            )

        print("\nCOMPONENT COST BY SCENARIO")
        print("-" * 70)

        for item in component_cost_rows:
            print(
                f"{item['scenario']} | {item['component']} | "
                f"Average/request: ${item['average_allocated_cost_per_request']:.6f} | "
                f"Total: ${item['total_allocated_cost']:.6f}"
            )

        print("\nVALIDATION")
        print("-" * 70)

        for item in overall_summary:
            if not item["metric"].endswith("_ms"):
                print(f"{item['metric']}: {item['value']}")

        print("\nBenchmark completed.")
        print(f"Successful requests: {len(successful_rows)} / {len(rows)}")
        print(f"CSV files: {RESULTS_DIR}")

    except KeyboardInterrupt:
        print("\nBenchmark interrupted by user.")
        if rows:
            save_results(rows)

    except Exception as e:
        print(f"Benchmark failed(main[cost_vs_latency.py]):\n{e}")
        if rows:
            save_results(rows)
        raise

    finally:
        # Restore the original functions so instrumentation cannot leak
        # if main() is invoked again in the same Python process.
        for module, function_name, original in reversed(original_functions):
            setattr(module, function_name, original)

        # Restore the original Groq function and configured model.
        llm.generate_groq_response = ORIGINAL_GROQ_FUNCTION
        llm.GROQ_MODEL = ORIGINAL_GROQ_MODEL


if __name__ == "__main__":
    main()
