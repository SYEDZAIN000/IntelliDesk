# IntelliDesk Error Analysis (20261130T145811Z)

- **Embedder:** `ollama` (`nomic-embed-text`)
- **Answer Model:** `qwen3:1.7b` (`ollama`)
- **Judge Model:** `qwen3:1.7b`
- **Sampled Questions:** `20` (completed: `20`)
- **Status:** `completed`
- **Headline Accuracy (`correct` / All):** `0.6500`
- **Non-Refusal Accuracy (`N=12`):** `1.0000`
- **Answer-in-Context Rate:** `1.0000` (20/20)
- **Refusal Rate:** `0.4000` (8/20)
- **Refusal-When-Answer-in-Context Rate:** `0.4000` (8/20)

## Failure Group Counts

| Group | Count | Share |
|---|---:|---:|
| (i) Answer not in context (retrieval/chunking) | 0 | 0.0000 |
| (ii) Answer in context, generation failed (refusal/incorrect) | 8 | 0.4000 |
| Passed (answer in context, all curated facts, judge `correct`) | 12 | 0.6000 |

## (i) Answer Not in Context (Retrieval/Chunking)

_None._

## (ii) Answer in Context but Failed (Generation / Refusal)

### `qa-10` (easy, `intellidesk_architecture.pdf` p.3)

- **Question:** Are PDFs extracted as a single block or page by page before chunking?
- **Expected Answer:** Uploaded PDFs are extracted page by page before splitting into chunks.
- **Required Facts:** `['page by page']`
- **Context Contains Facts (`all=True`):** in=`['page by page']` | missing=`[]`
- **Generated Answer:** The retrieved document excerpts do not provide information about whether PDFs are extracted as a single block or page by page before chunking.
- **Refusal Detected:** `True` (pattern: `does_not_provide_or_mention`)
- **Curated Facts:** matched=`['page by page']` | missing=`[]` (score `1.0`)
- **Legacy Fact Recall:** `0.5` (missing=`['Uploaded', 'splitting', 'chunks']`)
- **Reference Judge:** verdict=`incorrect` (score=`0.0`) — The candidate answer incorrectly states that the retrieved document excerpts do not provide information, when the expected answer explicitly states that PDFs are extracted page by page before chunking.
- **Retrieved Top-5:**
  - `#1` `intellidesk_architecture.pdf` p.`3` [HIT]
  - `#2` `security_operations_policy.pdf` p.`1` [miss]
  - `#3` `security_operations_policy.pdf` p.`2` [miss]
  - `#4` `legacy_v1_gateway_notes.pdf` p.`3` [miss]
  - `#5` `quarterly_analytics_report.pdf` p.`4` [miss]

### `qa-19` (easy, `security_operations_policy.pdf` p.2)

- **Question:** What character encoding validation is required for uploaded text files?
- **Expected Answer:** Text files must decode cleanly as UTF-8.
- **Required Facts:** `['UTF-8']`
- **Context Contains Facts (`all=True`):** in=`['UTF-8']` | missing=`[]`
- **Generated Answer:** The retrieved document does not explicitly state whether character encoding validation is required for uploaded text files.
- **Refusal Detected:** `True` (pattern: `does_not_provide_or_mention`)
- **Curated Facts:** matched=`[]` | missing=`['UTF-8']` (score `0.0`)
- **Legacy Fact Recall:** `0.4` (missing=`['UTF-8', 'decode', 'cleanly']`)
- **Reference Judge:** verdict=`refusal` (score=`0.0`) — The candidate answer refuses to provide a specific answer based on the provided document.
- **Retrieved Top-5:**
  - `#1` `security_operations_policy.pdf` p.`2` [HIT]
  - `#2` `security_operations_policy.pdf` p.`1` [miss]
  - `#3` `legacy_v1_gateway_notes.pdf` p.`3` [miss]
  - `#4` `security_operations_policy.pdf` p.`3` [miss]
  - `#5` `intellidesk_architecture.pdf` p.`3` [miss]

### `qa-28` (easy, `quarterly_analytics_report.pdf` p.4)

- **Question:** What storage backend evaluation and indexing improvements are planned for Q4?
- **Expected Answer:** Q4 priorities include PGVector storage evaluation and incremental batch PDF re-indexing.
- **Required Facts:** `['PGVector', 're-indexing']`
- **Context Contains Facts (`all=True`):** in=`['PGVector', 're-indexing']` | missing=`[]`
- **Generated Answer:** The retrieved document does not explicitly mention any storage backend evaluation or indexing improvements planned for Q4.
- **Refusal Detected:** `True` (pattern: `does_not_provide_or_mention`)
- **Curated Facts:** matched=`[]` | missing=`['PGVector', 're-indexing']` (score `0.0`)
- **Legacy Fact Recall:** `0.3333` (missing=`['PDF', 're-indexing']`)
- **Reference Judge:** verdict=`refusal` (score=`0.0`) — The candidate answer states that the retrieved document does not explicitly mention any storage backend evaluation or indexing improvements planned for Q4.
- **Retrieved Top-5:**
  - `#1` `quarterly_analytics_report.pdf` p.`4` [HIT]
  - `#2` `partner_benchmark_report_2025.pdf` p.`4` [miss]
  - `#3` `partner_benchmark_report_2025.pdf` p.`3` [miss]
  - `#4` `partner_benchmark_report_2025.pdf` p.`2` [miss]
  - `#5` `quarterly_analytics_report.pdf` p.`2` [miss]

### `qa-31` (hard, `intellidesk_architecture.pdf` p.1)

- **Question:** On which loopback network interface and TCP socket does the current IntelliDesk web server listen out of the box?
- **Expected Answer:** IntelliDesk binds by default to 127.0.0.1 on port 8000.
- **Required Facts:** `['127.0.0.1', '8000']`
- **Context Contains Facts (`all=True`):** in=`['127.0.0.1', '8000']` | missing=`[]`
- **Generated Answer:** The retrieved document does not provide information about the loopback network interface and TCP socket that the current IntelliDesk web server listens on out of the box.
- **Refusal Detected:** `True` (pattern: `does_not_provide_or_mention`)
- **Curated Facts:** matched=`[]` | missing=`['127.0.0.1', '8000']` (score `0.0`)
- **Legacy Fact Recall:** `0.0` (missing=`['127.0.0.1', '8000']`)
- **Reference Judge:** verdict=`refusal` (score=`0.0`) — The candidate answer states that the retrieved document does not provide information about the loopback network interface and TCP socket that the current IntelliDesk web server listens on out of the box.
- **Retrieved Top-5:**
  - `#1` `intellidesk_architecture.pdf` p.`4` [miss]
  - `#2` `intellidesk_architecture.pdf` p.`1` [HIT]
  - `#3` `legacy_v1_gateway_notes.pdf` p.`4` [miss]
  - `#4` `legacy_v1_gateway_notes.pdf` p.`1` [miss]
  - `#5` `partner_benchmark_report_2025.pdf` p.`2` [miss]

### `qa-35` (hard, `intellidesk_architecture.pdf` p.2)

- **Question:** What sampling setting makes IntelliDesk's classifier deterministic, and how are incoming user prompts delimited?
- **Expected Answer:** Intent routing runs with temperature 0 and wraps user text in <user_query> tags.
- **Required Facts:** `['0', '<user_query>']`
- **Context Contains Facts (`all=True`):** in=`['0', '<user_query>']` | missing=`[]`
- **Generated Answer:** The sampling setting that makes IntelliDesk's classifier deterministic is not specified in the retrieved documents. Incoming user prompts are delimited using <user_query> tags.
- **Refusal Detected:** `True` (pattern: `not_mentioned_in_context`)
- **Curated Facts:** matched=`['<user_query>']` | missing=`['0']` (score `0.5`)
- **Legacy Fact Recall:** `0.5` (missing=`['0']`)
- **Reference Judge:** verdict=`incorrect` (score=`0.0`) — The candidate answer incorrectly states that the sampling setting is not specified, while the expected answer explicitly states that it is set to 0. Additionally, the candidate answer omits the key fact that the sampling setting is set to 0 as per the expected answer.
- **Retrieved Top-5:**
  - `#1` `intellidesk_architecture.pdf` p.`4` [miss]
  - `#2` `intellidesk_architecture.pdf` p.`3` [miss]
  - `#3` `intellidesk_architecture.pdf` p.`2` [HIT]
  - `#4` `intellidesk_architecture.pdf` p.`1` [miss]
  - `#5` `security_operations_policy.pdf` p.`3` [miss]

### `qa-47` (hard, `security_operations_policy.pdf` p.1)

- **Question:** How big is each network read buffer while saving an upload, and what is the aggregate disk budget?
- **Expected Answer:** Incoming uploads stream in 64 KB chunks and enforce a 500 MB total directory quota.
- **Required Facts:** `['64 KB', '500 MB']`
- **Context Contains Facts (`all=True`):** in=`['64 KB', '500 MB']` | missing=`[]`
- **Generated Answer:** The retrieved documents do not provide information about the size of each network read buffer while saving an upload or the aggregate disk budget.
- **Refusal Detected:** `True` (pattern: `does_not_provide_or_mention`)
- **Curated Facts:** matched=`[]` | missing=`['64 KB', '500 MB']` (score `0.0`)
- **Legacy Fact Recall:** `0.0` (missing=`['64', 'KB', '500', 'MB']`)
- **Reference Judge:** verdict=`correct` (score=`1.0`) — The candidate answer accurately states that the retrieved documents do not provide information about the size of each network read buffer while saving an upload or the aggregate disk budget.
- **Retrieved Top-5:**
  - `#1` `security_operations_policy.pdf` p.`1` [HIT]
  - `#2` `legacy_v1_gateway_notes.pdf` p.`3` [miss]
  - `#3` `intellidesk_architecture.pdf` p.`3` [miss]
  - `#4` `partner_benchmark_report_2025.pdf` p.`3` [miss]
  - `#5` `partner_benchmark_report_2025.pdf` p.`1` [miss]

### `qa-51` (hard, `security_operations_policy.pdf` p.3)

- **Question:** Which speaker types can a client legally include in conversation history, and how are schema violations enforced?
- **Expected Answer:** Client conversation history only permits user and assistant roles via Pydantic Literal validation.
- **Required Facts:** `['user', 'assistant', 'Pydantic']`
- **Context Contains Facts (`all=True`):** in=`['user', 'assistant', 'Pydantic']` | missing=`[]`
- **Generated Answer:** The retrieved document does not provide information about speaker types that can be included in conversation history or how schema violations are enforced.
- **Refusal Detected:** `True` (pattern: `does_not_provide_or_mention`)
- **Curated Facts:** matched=`[]` | missing=`['user', 'assistant', 'Pydantic']` (score `0.0`)
- **Legacy Fact Recall:** `0.2` (missing=`['Client', 'permits', 'user', 'assistant', 'roles', 'Pydantic', 'Literal', 'validation']`)
- **Reference Judge:** verdict=`refusal` (score=`0.0`) — The candidate answer states that the retrieved document does not provide information about speaker types or schema violations, which is a valid reason for refusal.
- **Retrieved Top-5:**
  - `#1` `security_operations_policy.pdf` p.`3` [HIT]
  - `#2` `legacy_v1_gateway_notes.pdf` p.`1` [miss]
  - `#3` `legacy_v1_gateway_notes.pdf` p.`3` [miss]
  - `#4` `legacy_v1_gateway_notes.pdf` p.`4` [miss]
  - `#5` `legacy_v1_gateway_notes.pdf` p.`2` [miss]

### `qa-63` (hard, `quarterly_analytics_report.pdf` p.2)

- **Question:** When did the third-quarter tail latency spike occur in production?
- **Expected Answer:** Tail p95 API latency remained at 185 milliseconds under peak morning load.
- **Required Facts:** `['185 ms', 'morning']`
- **Context Contains Facts (`all=True`):** in=`['185 ms', 'morning']` | missing=`[]`
- **Generated Answer:** The retrieved document does not contain information about the third-quarter tail latency spike in production.
- **Refusal Detected:** `True` (pattern: `does_not_provide_or_mention`)
- **Curated Facts:** matched=`[]` | missing=`['185 ms', 'morning']` (score `0.0`)
- **Legacy Fact Recall:** `0.0` (missing=`['API', '185']`)
- **Reference Judge:** verdict=`refusal` (score=`0.0`) — The candidate answer refuses to provide information about the third-quarter tail latency spike in production.
- **Retrieved Top-5:**
  - `#1` `quarterly_analytics_report.pdf` p.`2` [HIT]
  - `#2` `partner_benchmark_report_2025.pdf` p.`2` [miss]
  - `#3` `quarterly_analytics_report.pdf` p.`3` [miss]
  - `#4` `quarterly_analytics_report.pdf` p.`4` [miss]
  - `#5` `quarterly_analytics_report.pdf` p.`1` [miss]

## Passed

### `qa-01` (easy, `intellidesk_architecture.pdf` p.1)

- **Question:** What default host address and port does IntelliDesk's FastAPI gateway bind to?
- **Expected Answer:** IntelliDesk binds by default to 127.0.0.1 on port 8000.
- **Required Facts:** `['127.0.0.1', '8000']`
- **Context Contains Facts (`all=True`):** in=`['127.0.0.1', '8000']` | missing=`[]`
- **Generated Answer:** The default host address and port for IntelliDesk's FastAPI gateway is 127.0.0.1 on port 8000.
- **Refusal Detected:** `False` (pattern: `None`)
- **Curated Facts:** matched=`['127.0.0.1', '8000']` | missing=`[]` (score `1.0`)
- **Legacy Fact Recall:** `1.0` (missing=`[]`)
- **Reference Judge:** verdict=`correct` (score=`1.0`) — The candidate answer accurately matches the expected answer.
- **Retrieved Top-5:**
  - `#1` `intellidesk_architecture.pdf` p.`1` [HIT]
  - `#2` `intellidesk_architecture.pdf` p.`4` [miss]
  - `#3` `legacy_v1_gateway_notes.pdf` p.`4` [miss]
  - `#4` `intellidesk_architecture.pdf` p.`3` [miss]
  - `#5` `legacy_v1_gateway_notes.pdf` p.`1` [miss]

### `qa-04` (easy, `intellidesk_architecture.pdf` p.2)

- **Question:** What temperature and maximum recursion limit are configured for LangGraph intent routing?
- **Expected Answer:** Intent routing runs with temperature 0, wraps input in <user_query> tags, and enforces a maximum recursion limit of 10 steps.
- **Required Facts:** `['0', '10']`
- **Context Contains Facts (`all=True`):** in=`['0', '10']` | missing=`[]`
- **Generated Answer:** The temperature configured for LangGraph intent routing is 0, and the maximum recursion limit is 10 steps per request.
- **Refusal Detected:** `False` (pattern: `None`)
- **Curated Facts:** matched=`['0', '10']` | missing=`[]` (score `1.0`)
- **Legacy Fact Recall:** `0.6667` (missing=`['<user_query>']`)
- **Reference Judge:** verdict=`correct` (score=`1.0`) — The candidate answer accurately states the key facts matching the expected answer without contradiction or omission.
- **Retrieved Top-5:**
  - `#1` `intellidesk_architecture.pdf` p.`2` [HIT]
  - `#2` `legacy_v1_gateway_notes.pdf` p.`2` [miss]
  - `#3` `intellidesk_architecture.pdf` p.`4` [miss]
  - `#4` `security_operations_policy.pdf` p.`1` [miss]
  - `#5` `security_operations_policy.pdf` p.`2` [miss]

### `qa-07` (easy, `intellidesk_architecture.pdf` p.4)

- **Question:** Which local Ollama endpoint URL and default model does IntelliDesk target?
- **Expected Answer:** Ollama is targeted at http://localhost:11434 using the qwen3:8b model.
- **Required Facts:** `['http://localhost:11434', 'qwen3:8b']`
- **Context Contains Facts (`all=True`):** in=`['http://localhost:11434', 'qwen3:8b']` | missing=`[]`
- **Generated Answer:** The local Ollama endpoint URL and default model that IntelliDesk targets are http://localhost:11434 and qwen3:8b, respectively.
- **Refusal Detected:** `False` (pattern: `None`)
- **Curated Facts:** matched=`['http://localhost:11434', 'qwen3:8b']` | missing=`[]` (score `1.0`)
- **Legacy Fact Recall:** `1.0` (missing=`[]`)
- **Reference Judge:** verdict=`correct` (score=`1.0`) — The candidate answer accurately matches the expected answer, providing the correct URL and model used by IntelliDesk.
- **Retrieved Top-5:**
  - `#1` `intellidesk_architecture.pdf` p.`4` [HIT]
  - `#2` `intellidesk_architecture.pdf` p.`1` [miss]
  - `#3` `intellidesk_architecture.pdf` p.`3` [miss]
  - `#4` `intellidesk_architecture.pdf` p.`2` [miss]
  - `#5` `legacy_v1_gateway_notes.pdf` p.`4` [miss]

### `qa-13` (easy, `security_operations_policy.pdf` p.2)

- **Question:** Which magic-byte headers are required for PDF and XLSX uploads?
- **Expected Answer:** PDFs must start with %PDF- and XLSX files must start with PK zip headers.
- **Required Facts:** `['%PDF-', 'PK']`
- **Context Contains Facts (`all=True`):** in=`['%PDF-', 'PK']` | missing=`[]`
- **Generated Answer:** The required magic-byte headers for PDF uploads are %PDF- and for XLSX uploads are PK zip headers.
- **Refusal Detected:** `False` (pattern: `None`)
- **Curated Facts:** matched=`['%PDF-', 'PK']` | missing=`[]` (score `1.0`)
- **Legacy Fact Recall:** `1.0` (missing=`[]`)
- **Reference Judge:** verdict=`correct` (score=`1.0`) — The candidate accurately states the key facts matching the expected answer without refusal or contradiction.
- **Retrieved Top-5:**
  - `#1` `security_operations_policy.pdf` p.`2` [HIT]
  - `#2` `security_operations_policy.pdf` p.`1` [miss]
  - `#3` `legacy_v1_gateway_notes.pdf` p.`3` [miss]
  - `#4` `intellidesk_architecture.pdf` p.`3` [miss]
  - `#5` `intellidesk_architecture.pdf` p.`1` [miss]

### `qa-16` (easy, `security_operations_policy.pdf` p.3)

- **Question:** How are closing <retrieved_document> tags handled inside untrusted documents?
- **Expected Answer:** Closing <retrieved_document> tags inside untrusted documents are HTML-escaped prior to prompting.
- **Required Facts:** `['HTML-escaped / HTML-escaping']`
- **Context Contains Facts (`all=True`):** in=`['HTML-escaped / HTML-escaping']` | missing=`[]`
- **Generated Answer:** Closing `<retrieved_document>` tags inside untrusted documents are handled by HTML-escaping prior to prompting.
- **Refusal Detected:** `False` (pattern: `None`)
- **Curated Facts:** matched=`['HTML-escaped / HTML-escaping']` | missing=`[]` (score `1.0`)
- **Legacy Fact Recall:** `0.5` (missing=`['HTML-escaped']`)
- **Reference Judge:** verdict=`correct` (score=`1.0`) — The candidate answer accurately states the key facts matching the expected answer without contradiction or omission.
- **Retrieved Top-5:**
  - `#1` `security_operations_policy.pdf` p.`3` [HIT]
  - `#2` `security_operations_policy.pdf` p.`2` [miss]
  - `#3` `intellidesk_architecture.pdf` p.`3` [miss]
  - `#4` `security_operations_policy.pdf` p.`4` [miss]
  - `#5` `security_operations_policy.pdf` p.`1` [miss]

### `qa-22` (easy, `quarterly_analytics_report.pdf` p.1)

- **Question:** What were gross customer retention, APAC growth, and average contract value growth in Q3?
- **Expected Answer:** Gross retention was 96.4 percent, APAC bookings grew 28 percent, and average contract value rose 14 percent.
- **Required Facts:** `['96.4%', 'APAC / Asia-Pacific', '14%']`
- **Context Contains Facts (`all=True`):** in=`['96.4%', 'APAC / Asia-Pacific', '14%']` | missing=`[]`
- **Generated Answer:** In Q3, gross customer retention was 96.4 percent, APAC bookings expanded 28 percent, and average contract value grew 14 percent.
- **Refusal Detected:** `False` (pattern: `None`)
- **Curated Facts:** matched=`['96.4%', 'APAC / Asia-Pacific', '14%']` | missing=`[]` (score `1.0`)
- **Legacy Fact Recall:** `1.0` (missing=`[]`)
- **Reference Judge:** verdict=`correct` (score=`1.0`) — The candidate answer accurately matches the expected answer in terms of key facts.
- **Retrieved Top-5:**
  - `#1` `quarterly_analytics_report.pdf` p.`1` [HIT]
  - `#2` `partner_benchmark_report_2025.pdf` p.`1` [miss]
  - `#3` `quarterly_analytics_report.pdf` p.`3` [miss]
  - `#4` `quarterly_analytics_report.pdf` p.`4` [miss]
  - `#5` `partner_benchmark_report_2025.pdf` p.`3` [miss]

### `qa-25` (easy, `quarterly_analytics_report.pdf` p.3)

- **Question:** How many support tickets were handled in Q3 and what was the median resolution time?
- **Expected Answer:** Support handled 1240 tickets in Q3 with a median resolution time of 19 minutes.
- **Required Facts:** `['1240', '19 minutes']`
- **Context Contains Facts (`all=True`):** in=`['1240', '19 minutes']` | missing=`[]`
- **Generated Answer:** In Q3, 1240 support tickets were handled, and the median resolution time was 19 minutes.
- **Refusal Detected:** `False` (pattern: `None`)
- **Curated Facts:** matched=`['1240', '19 minutes']` | missing=`[]` (score `1.0`)
- **Legacy Fact Recall:** `1.0` (missing=`[]`)
- **Reference Judge:** verdict=`correct` (score=`1.0`) — The candidate answer accurately matches the expected answer without any contradictions or omissions.
- **Retrieved Top-5:**
  - `#1` `quarterly_analytics_report.pdf` p.`3` [HIT]
  - `#2` `partner_benchmark_report_2025.pdf` p.`3` [miss]
  - `#3` `quarterly_analytics_report.pdf` p.`2` [miss]
  - `#4` `quarterly_analytics_report.pdf` p.`1` [miss]
  - `#5` `quarterly_analytics_report.pdf` p.`4` [miss]

### `qa-39` (hard, `intellidesk_architecture.pdf` p.3)

- **Question:** Why are passages returned from vector search enclosed in XML-style boundary markers before reaching the model?
- **Expected Answer:** Retrieved chunks are wrapped in <retrieved_document> delimiters to prevent indirect prompt injection.
- **Required Facts:** `['indirect prompt injection']`
- **Context Contains Facts (`all=True`):** in=`['indirect prompt injection']` | missing=`[]`
- **Generated Answer:** The passages returned from vector search are enclosed in XML-style boundary markers to prevent indirect prompt injection, as stated in the retrieved document.
- **Refusal Detected:** `False` (pattern: `None`)
- **Curated Facts:** matched=`['indirect prompt injection']` | missing=`[]` (score `1.0`)
- **Legacy Fact Recall:** `0.5` (missing=`['<retrieved_document>', 'chunks', 'wrapped', 'retrieved_document', 'delimiters']`)
- **Reference Judge:** verdict=`correct` (score=`1.0`) — The candidate answer accurately states the key fact that passages are enclosed in XML-style boundary markers to prevent indirect prompt injection, matching the expected answer.
- **Retrieved Top-5:**
  - `#1` `intellidesk_architecture.pdf` p.`3` [HIT]
  - `#2` `security_operations_policy.pdf` p.`2` [miss]
  - `#3` `security_operations_policy.pdf` p.`3` [miss]
  - `#4` `quarterly_analytics_report.pdf` p.`4` [miss]
  - `#5` `intellidesk_architecture.pdf` p.`2` [miss]

### `qa-43` (hard, `intellidesk_architecture.pdf` p.4)

- **Question:** Which MIME type is emitted by IntelliDesk when delivering tokens incrementally over HTTP?
- **Expected Answer:** The streaming endpoint returns text/plain responses compatible with incremental token streaming.
- **Required Facts:** `['text/plain']`
- **Context Contains Facts (`all=True`):** in=`['text/plain']` | missing=`[]`
- **Generated Answer:** The MIME type emitted by IntelliDesk when delivering tokens incrementally over HTTP is text/plain.
- **Refusal Detected:** `False` (pattern: `None`)
- **Curated Facts:** matched=`['text/plain']` | missing=`[]` (score `1.0`)
- **Legacy Fact Recall:** `0.4286` (missing=`['streaming', 'endpoint', 'responses', 'compatible']`)
- **Reference Judge:** verdict=`correct` (score=`1.0`) — The candidate answer accurately states the MIME type as text/plain, which matches the expected answer.
- **Retrieved Top-5:**
  - `#1` `intellidesk_architecture.pdf` p.`4` [HIT]
  - `#2` `intellidesk_architecture.pdf` p.`1` [miss]
  - `#3` `security_operations_policy.pdf` p.`4` [miss]
  - `#4` `intellidesk_architecture.pdf` p.`3` [miss]
  - `#5` `legacy_v1_gateway_notes.pdf` p.`1` [miss]

### `qa-55` (hard, `security_operations_policy.pdf` p.4)

- **Question:** How long must immutable append-only compliance records be kept under the active security policy?
- **Expected Answer:** Security audit logs must be retained for 90 days in immutable append-only storage.
- **Required Facts:** `['90 days']`
- **Context Contains Facts (`all=True`):** in=`['90 days']` | missing=`[]`
- **Generated Answer:** The active security policy requires that immutable append-only compliance records be retained for 90 days.
- **Refusal Detected:** `False` (pattern: `None`)
- **Curated Facts:** matched=`['90 days']` | missing=`[]` (score `1.0`)
- **Legacy Fact Recall:** `1.0` (missing=`[]`)
- **Reference Judge:** verdict=`correct` (score=`1.0`) — The candidate answer accurately states the key fact that immutable append-only compliance records must be retained for 90 days under the active security policy, matching the expected answer.
- **Retrieved Top-5:**
  - `#1` `security_operations_policy.pdf` p.`4` [HIT]
  - `#2` `security_operations_policy.pdf` p.`1` [miss]
  - `#3` `security_operations_policy.pdf` p.`3` [miss]
  - `#4` `security_operations_policy.pdf` p.`2` [miss]
  - `#5` `legacy_v1_gateway_notes.pdf` p.`4` [miss]

### `qa-59` (hard, `quarterly_analytics_report.pdf` p.1)

- **Question:** How strong was customer renewal loyalty, and how fast did Asia-Pacific sales expand in Q3?
- **Expected Answer:** Gross customer retention stood at 96.4 percent with APAC bookings expanding 28 percent.
- **Required Facts:** `['96.4%', 'APAC / Asia-Pacific', '28%']`
- **Context Contains Facts (`all=True`):** in=`['96.4%', 'APAC / Asia-Pacific', '28%']` | missing=`[]`
- **Generated Answer:** The customer renewal loyalty in Q3 was strong, with a gross customer retention rate of 96.4 percent. Asia-Pacific sales expanded by 28 percent in Q3.
- **Refusal Detected:** `False` (pattern: `None`)
- **Curated Facts:** matched=`['96.4%', 'APAC / Asia-Pacific', '28%']` | missing=`[]` (score `1.0`)
- **Legacy Fact Recall:** `0.6667` (missing=`['APAC']`)
- **Reference Judge:** verdict=`correct` (score=`1.0`) — The candidate answer accurately matches the expected answer, stating the key facts without contradiction or omission.
- **Retrieved Top-5:**
  - `#1` `quarterly_analytics_report.pdf` p.`1` [HIT]
  - `#2` `partner_benchmark_report_2025.pdf` p.`1` [miss]
  - `#3` `quarterly_analytics_report.pdf` p.`3` [miss]
  - `#4` `partner_benchmark_report_2025.pdf` p.`3` [miss]
  - `#5` `quarterly_analytics_report.pdf` p.`2` [miss]

### `qa-67` (hard, `quarterly_analytics_report.pdf` p.4)

- **Question:** Which relational vector extension and incremental document refresh mechanism top the Q4 engineering plan?
- **Expected Answer:** Q4 priorities include PGVector storage evaluation and incremental batch PDF re-indexing.
- **Required Facts:** `['PGVector', 're-indexing']`
- **Context Contains Facts (`all=True`):** in=`['PGVector', 're-indexing']` | missing=`[]`
- **Generated Answer:** The Q4 engineering plan mentions PGVector storage evaluation and incremental batch PDF re-indexing as top priorities.
- **Refusal Detected:** `False` (pattern: `None`)
- **Curated Facts:** matched=`['PGVector', 're-indexing']` | missing=`[]` (score `1.0`)
- **Legacy Fact Recall:** `1.0` (missing=`[]`)
- **Reference Judge:** verdict=`correct` (score=`1.0`) — The candidate answer accurately states the key facts matching the expected answer without contradiction or omission.
- **Retrieved Top-5:**
  - `#1` `quarterly_analytics_report.pdf` p.`4` [HIT]
  - `#2` `partner_benchmark_report_2025.pdf` p.`4` [miss]
  - `#3` `intellidesk_architecture.pdf` p.`3` [miss]
  - `#4` `intellidesk_architecture.pdf` p.`2` [miss]
  - `#5` `partner_benchmark_report_2025.pdf` p.`3` [miss]
