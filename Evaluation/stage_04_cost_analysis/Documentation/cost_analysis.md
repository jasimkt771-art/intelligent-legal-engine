# Stage 4 — Cost Evaluation

**Status:** Cost estimation completed  
**Project:** Project 6 — Legal RAG Assistant  
**Evaluation type:** Hypothetical paid-cost analysis

## 1. Results at a Glance

### 1.1 Overall Estimated Cost

**Average estimated cost per query: $0.0075**

This is the average of the four evaluated scenarios: exact cache hit, semantic cache hit, non-follow-up cache miss, and follow-up cache miss. The average gives all four scenarios equal weight. It is not a measured average based on actual user traffic.

**Important:** All development, implementation, testing, and evaluation activities were performed using free provider access and free usage tiers. No actual expenditure was incurred for these evaluations. This stage estimates what the system would cost if the components were being used under the assumed base paid plans.

### 1.3 Average Cost and Component Contribution Across All Scenarios

The four scenario costs are equally weighted in this calculation.

| Scenario | Cost per query |
|---|---:|
| Exact cache hit | $0.003000 |
| Semantic cache hit | $0.005000 |
| Non-follow-up cache miss | $0.012250 |
| Follow-up cache miss | $0.009750 |
| **Average cost per query** | **$0.007500** |

| Component | Average allocated cost | Contribution to average total |
|---|---:|---:|
| Redis Cloud | $0.000625 | 8.33% |
| Pinecone | $0.003000 | 40.00% |
| Cohere | $0.001000 | 13.33% |
| Supabase | $0.002500 | 33.33% |
| Groq | $0.000375 | 5.00% |
| **Average total** | **$0.007500** | **100.00%** |

Pinecone has the largest average allocated cost, followed by Supabase. This is expected under the assumed operation allocations because Pinecone is involved in semantic-cache checks and legal retrieval.

---


### 1.2 Scenario-Level Cost Results and Component Contributions

Percentages show each component's share of that scenario's total estimated cost. They are calculated as `(component cost / scenario total) × 100`.

#### Scenario 1 — Exact Cache Hit

**Total estimated cost: $0.003000 per query**

| Component | Cost | Contribution to scenario total |
|---|---:|---:|
| Redis Cloud | $0.000500 | 16.67% |
| Pinecone | $0 | 0.00% |
| Cohere | $0 | 0.00% |
| Supabase | $0.002500 | 83.33% |
| Groq | $0 | 0.00% |
| **Total** | **$0.003000** | **100.00%** |

#### Scenario 2 — Semantic Cache Hit

**Total estimated cost: $0.005000 per query**

| Component | Cost | Contribution to scenario total |
|---|---:|---:|
| Redis Cloud | $0.000500 | 10.00% |
| Pinecone | $0.002000 | 40.00% |
| Cohere | $0 | 0.00% |
| Supabase | $0.002500 | 50.00% |
| Groq | $0 | 0.00% |
| **Total** | **$0.005000** | **100.00%** |

#### Scenario 3 — Cache Miss (Non-Follow-Up Query)

**Total estimated cost: $0.012250 per query**

| Component | Cost | Contribution to scenario total |
|---|---:|---:|
| Redis Cloud | $0.001000 | 8.16% |
| Pinecone | $0.006000 | 48.98% |
| Cohere | $0.002000 | 16.33% |
| Supabase | $0.002500 | 20.41% |
| Groq | $0.000750 | 6.12% |
| **Total** | **$0.012250** | **100.00%** |

#### Scenario 4 — Cache Miss (Follow-Up Query)

**Total estimated cost: $0.009750 per query**

| Component | Cost | Contribution to scenario total |
|---|---:|---:|
| Redis Cloud | $0.000500 | 5.13% |
| Pinecone | $0.004000 | 41.03% |
| Cohere | $0.002000 | 20.51% |
| Supabase | $0.002500 | 25.64% |
| Groq | $0.000750 | 7.69% |
| **Total** | **$0.009750** | **100.00%** |


## 2. Objective and Scope

The objective was to estimate the operational cost of processing a user query through the Legal RAG Assistant.

The evaluation covered five components:

1. Groq — LLM answer generation.
2. Pinecone — legal document retrieval and semantic caching.
3. Cohere — result reranking.
4. Supabase — conversation memory and database operations.
5. Redis Cloud — exact query caching.

Document ingestion and other one-time setup costs were excluded.

Gemini was also excluded because it is used only as a fallback when Groq fails.

## 3. Methodology and Assumptions

The cost estimates were calculated using assumed entry-level paid pricing and a hypothetical workload of 10,000 user queries.

The following assumptions were used:

| Component | Assumed pricing or allocation |
|---|---:|
| Groq input tokens | $0.075 per million tokens |
| Groq output tokens | $0.30 per million tokens |
| Pinecone | $20 monthly allocation |
| Redis Cloud | $5 monthly allocation |
| Cohere | $0.002 per reranking request |
| Supabase | $25 monthly allocation |

For Pinecone and Redis, the monthly allocations were divided across an assumed 10,000 operations. For Supabase, the monthly allocation was divided across 10,000 user queries.

These are cost-allocation assumptions, not published per-operation charges. The provider's actual bill depends on the selected plan, included allowances, and resource consumption.

## 4. Groq — LLM Generation Cost

The generation prompt includes:

- Legal assistant instructions and grounding rules.
- The current user question.
- Previous conversation history, up to three previous question-answer pairs.
- Retrieved legal context.

To allow for longer prompts and answers, the following conservative planning estimates were used for each generation attempt:

| Token type | Tokens per attempt |
|---|---:|
| Input | 3,000 |
| Output | 500 |

### Cost per generation attempt

Input cost:

3,000 tokens × $0.075 per million tokens = **$0.000225**

Output cost:

500 tokens × $0.30 per million tokens = **$0.000150**

Total cost per attempt:

$0.000225 + $0.000150 = **$0.000375**

### Retry cost calculation

The generation process can make up to three attempts. We assumed that one, two, and three attempts are equally likely.

| Attempts | Input tokens | Output tokens | Cost |
|---:|---:|---:|---:|
| 1 | 3,000 | 500 | $0.000375 |
| 2 | 6,000 | 1,000 | $0.000750 |
| 3 | 9,000 | 1,500 | $0.001125 |
| **Average** | **6,000** | **1,000** | **$0.000750** |

Therefore, the estimated average Groq cost is **$0.000750 per generated answer**.

This assumes equal probabilities for the three retry outcomes and identical token usage on each attempt.

## 5. Supabase — Database and Conversation Memory Cost

Supabase is used to maintain conversation history and retrieve previous messages.

The relevant database operations include:

| Operation | Purpose |
|---|---|
| `fetch_history()` | Retrieves previous conversation messages. |
| `save_turn()` | Saves the user's query and the generated response. |
| `get_recent_sessions()` | Retrieves the user's recent conversations. |
| `fetch_session_messages()` | Retrieves messages belonging to a selected conversation. |

The first two operations are part of the normal query-processing flow. The other two are associated with loading and displaying conversation sessions and may not execute once for every user query.

### Cost calculation

Assumed monthly Supabase cost: **$25**

Assumed monthly workload: **10,000 user queries**

$25 divided by 10,000 queries gives:

**$0.0025 per user query.**

For a simple illustrative breakdown, if this allocation is divided equally across the four database operations:

| Database operation | Illustrative allocated cost |
|---|---:|
| Fetch conversation history | $0.000625 |
| Save conversation turn | $0.000625 |
| Retrieve recent sessions | $0.000625 |
| Fetch session messages | $0.000625 |
| **Total allocation per user query** | **$0.002500** |

This equal split is only a way to explain the allocation. Supabase does not charge this fixed amount for each individual database operation. Actual database costs depend on the plan and resource usage.

The total Supabase allocation used in the scenario calculations is **$0.0025 per user query**, not $0.0025 per database operation.

## 6. Other Component Cost Calculations

### Redis Cloud

Redis performs exact-cache lookups and stores generated answers.

Assumed monthly allocation: $5  
Assumed workload: 10,000 Redis operations

$5 divided by 10,000 operations = **$0.0005 per operation**.

### Pinecone

Two separate indexes are used:

- `legal-engine` — retrieves relevant legal documents.
- `semantic-cache` — searches for previously generated answers and stores new cached answers.

Assumed monthly allocation: $20  
Assumed workload: 10,000 Pinecone operations

$20 divided by 10,000 operations = **$0.002 per operation**.

### Cohere

Cohere reranks the retrieved legal documents before they are passed to Groq.

Assumed cost per reranking request: **$0.002**.

These Redis, Pinecone, and Cohere figures are illustrative allocations used for this evaluation.

## 7. Scenario-Based Cost Evaluation

Four scenarios were considered based on the application's query-processing flow.

### Scenario 1 — Exact Cache Hit

Redis finds an exact match for the user's query.

Operations:

- Redis: 1 GET.
- Pinecone: No operation.
- Cohere: No operation.
- Groq: No generation.
- Supabase: Conversation history retrieval and saving the response, with the assumed database allocation.

| Component | Cost |
|---|---:|
| Redis | $0.000500 |
| Pinecone | $0 |
| Cohere | $0 |
| Supabase | $0.002500 |
| Groq | $0 |
| **Total** | **$0.003000** |

### Scenario 2 — Semantic Cache Hit

Redis does not find an exact match, but Pinecone finds a sufficiently similar cached answer.

Operations:

- Redis: 1 GET.
- Pinecone: 1 semantic-cache query.
- Cohere: No operation.
- Groq: No generation.
- Supabase: Conversation history retrieval and saving the response, with the assumed database allocation.

| Component | Cost |
|---|---:|
| Redis | $0.000500 |
| Pinecone | $0.002000 |
| Cohere | $0 |
| Supabase | $0.002500 |
| Groq | $0 |
| **Total** | **$0.005000** |

### Scenario 3 — Cache Miss (Non-Follow-Up Query)

Neither cache finds a suitable answer, so the system performs normal legal document retrieval and answer generation.

Operations:

- Redis: 1 GET and 1 SET.
- Pinecone: 1 semantic-cache query, 1 legal document retrieval query, and 1 semantic-cache upsert.
- Cohere: 1 reranking request.
- Groq: Answer generation, using the average retry cost.
- Supabase: Conversation history retrieval and saving the response, with the assumed database allocation.

| Component | Cost |
|---|---:|
| Redis | $0.001000 |
| Pinecone | $0.006000 |
| Cohere | $0.002000 |
| Supabase | $0.002500 |
| Groq | $0.000750 |
| **Total** | **$0.012250** |

### Scenario 4 — Cache Miss (Follow-Up Query)

Neither cache provides a suitable answer, so the system retrieves legal context and generates a response. Follow-up queries are not saved to the caches.

Operations:

- Redis: 1 GET.
- Pinecone: 1 semantic-cache query and 1 legal document retrieval query.
- Cohere: 1 reranking request.
- Groq: Answer generation, using the average retry cost.
- Supabase: Conversation history retrieval and saving the response, with the assumed database allocation.

| Component | Cost |
|---|---:|
| Redis | $0.000500 |
| Pinecone | $0.004000 |
| Cohere | $0.002000 |
| Supabase | $0.002500 |
| Groq | $0.000750 |
| **Total** | **$0.009750** |

## 8. Average Cost Across All Scenarios

The four scenario costs are:

| Scenario | Cost per query |
|---|---:|
| Exact cache hit | $0.003000 |
| Semantic cache hit | $0.005000 |
| Non-follow-up cache miss | $0.012250 |
| Follow-up cache miss | $0.009750 |

Adding the four costs gives $0.030000.

Dividing that total by four scenarios gives:

**Average cost per query = $0.007500**

### Average cost contribution by component

| Component | Average allocated cost |
|---|---:|
| Redis Cloud | $0.000625 |
| Pinecone | $0.003000 |
| Cohere | $0.001000 |
| Supabase | $0.002500 |
| Groq | $0.000375 |
| **Average total** | **$0.007500** |

Pinecone has the largest average allocated cost, followed by Supabase. This is expected under the assumed operation allocations because Pinecone is involved in semantic-cache checks and legal retrieval.

## 9. Limitations and Unresolved Issues

- All provider usage during implementation and evaluation was free. The costs here are hypothetical estimates.
- The monthly plan prices and usage allocations are assumptions for this exercise, not verified invoices or measured expenditures.
- The 10,000-query workload is an assumed reference workload.
- Groq token counts are conservative estimates, not actual tokenizer measurements.
- The retry distribution assumes equal likelihood of one, two, or three attempts.
- The four scenarios are equally weighted for the overall average. Actual traffic may have a different distribution.
- Supabase's four-operation breakdown is illustrative. UI-related database calls do not necessarily happen once per user query.
- Actual provider bills may differ depending on usage allowances, resource consumption, and plan limits.
- Gemini fallback costs are excluded.

## 10. Final Conclusion

The cost evaluation established a hypothetical average operating cost of **$0.0075 per query** across the four cache and generation scenarios.

The analysis shows that caching reduces the estimated cost of processing a query because cache hits avoid legal retrieval, reranking, and LLM generation.

All development and evaluation work was completed using free provider access. The calculated amounts represent what the system might cost under the assumed paid-provider pricing and workload, not money actually spent.

## 11. Follow-Up Actions

For a more accurate future cost evaluation:

1. Record actual Groq input and output token usage for each generation attempt.
2. Measure the actual frequency of one, two, and three generation attempts.
3. Record the real distribution of exact cache hits, semantic cache hits, and cache misses.
4. Verify the selected paid-plan pricing and included usage allowances for each provider.
5. Recalculate the average using actual scenario frequencies rather than equal weighting.

## 12. References and Artifacts

- Project 6 source code and provider integrations.
- Stage 4 cost assumptions and calculations.
- Supplied legal query and answer evaluation examples.
- Uploaded conversation logs and prompt previews.
