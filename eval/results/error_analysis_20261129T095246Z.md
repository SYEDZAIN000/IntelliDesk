# IntelliDesk Error Analysis (20261129T095246Z)

- **Embedder:** `ollama` (`nomic-embed-text`)
- **Answer Model:** `qwen3:1.7b` (`ollama`)
- **Judge Model:** `qwen3:1.7b`
- **Sampled Questions:** `20` (completed: `20`)
- **Status:** `completed`

## Failure Group Counts

| Group | Count | Share |
|---|---:|---:|
| (a) Retrieval missed (expected page not in top-5) | 0 | 0.0000 |
| (b) Retrieval hit, facts missing | 13 | 0.6500 |
| (c) Facts present, judge disagreed (`< 1.0`) | 1 | 0.0500 |
| Passed (hit@5, all facts present, judge `1.0`) | 6 | 0.3000 |

## (a) Retrieval Missed

_None._

## (b) Retrieval Hit but Facts Missing

### `qa-04` (easy, `intellidesk_architecture.pdf` p.2)

- **Question:** What temperature and maximum recursion limit are configured for LangGraph intent routing?
- **Expected Answer:** Intent routing runs with temperature 0, wraps input in <user_query> tags, and enforces a maximum recursion limit of 10 steps.
- **Expected Facts:** `['0', '<user_query>', '10']`
- **Generated Answer:** The temperature configured for LangGraph intent routing is 0, and the maximum recursion limit is 10 steps per request.
- **Matched Facts:** `['0', '10']`
- **Missing Facts:** `['<user_query>']`
- **Judge Score:** `1.0` — The claims in the answer are directly supported by the retrieved context.
- **Retrieved Top-5:**
  - `#1` `intellidesk_architecture.pdf` p.`2` [HIT]
  - `#2` `legacy_v1_gateway_notes.pdf` p.`2` [miss]
  - `#3` `intellidesk_architecture.pdf` p.`4` [miss]
  - `#4` `security_operations_policy.pdf` p.`1` [miss]
  - `#5` `security_operations_policy.pdf` p.`2` [miss]

### `qa-10` (easy, `intellidesk_architecture.pdf` p.3)

- **Question:** Are PDFs extracted as a single block or page by page before chunking?
- **Expected Answer:** Uploaded PDFs are extracted page by page before splitting into chunks.
- **Expected Facts:** `['Uploaded', 'PDFs', 'extracted', 'page', 'splitting', 'chunks']`
- **Generated Answer:** The document does not provide information about how PDFs are extracted as a single block or page by page before chunking.
- **Matched Facts:** `['PDFs', 'extracted', 'page']`
- **Missing Facts:** `['Uploaded', 'splitting', 'chunks']`
- **Judge Score:** `0.0` — The claim is not supported by the retrieved context.
- **Retrieved Top-5:**
  - `#1` `intellidesk_architecture.pdf` p.`3` [HIT]
  - `#2` `security_operations_policy.pdf` p.`1` [miss]
  - `#3` `security_operations_policy.pdf` p.`2` [miss]
  - `#4` `legacy_v1_gateway_notes.pdf` p.`3` [miss]
  - `#5` `quarterly_analytics_report.pdf` p.`4` [miss]

### `qa-16` (easy, `security_operations_policy.pdf` p.3)

- **Question:** How are closing <retrieved_document> tags handled inside untrusted documents?
- **Expected Answer:** Closing <retrieved_document> tags inside untrusted documents are HTML-escaped prior to prompting.
- **Expected Facts:** `['<retrieved_document>', 'HTML-escaped']`
- **Generated Answer:** Closing `<retrieved_document>` tags inside untrusted documents are handled by HTML-escaping prior to prompting.
- **Matched Facts:** `['<retrieved_document>']`
- **Missing Facts:** `['HTML-escaped']`
- **Judge Score:** `1.0` — The claim is directly supported by the retrieved context.
- **Retrieved Top-5:**
  - `#1` `security_operations_policy.pdf` p.`3` [HIT]
  - `#2` `security_operations_policy.pdf` p.`2` [miss]
  - `#3` `intellidesk_architecture.pdf` p.`3` [miss]
  - `#4` `security_operations_policy.pdf` p.`4` [miss]
  - `#5` `security_operations_policy.pdf` p.`1` [miss]

### `qa-19` (easy, `security_operations_policy.pdf` p.2)

- **Question:** What character encoding validation is required for uploaded text files?
- **Expected Answer:** Text files must decode cleanly as UTF-8.
- **Expected Facts:** `['UTF-8', 'Text', 'files', 'decode', 'cleanly']`
- **Generated Answer:** The retrieved document does not contain information about character encoding validation for uploaded text files.
- **Matched Facts:** `['Text', 'files']`
- **Missing Facts:** `['UTF-8', 'decode', 'cleanly']`
- **Judge Score:** `1.0` — The candidate answer correctly states that the retrieved documents do not mention character encoding validation for text files.
- **Retrieved Top-5:**
  - `#1` `security_operations_policy.pdf` p.`2` [HIT]
  - `#2` `security_operations_policy.pdf` p.`1` [miss]
  - `#3` `legacy_v1_gateway_notes.pdf` p.`3` [miss]
  - `#4` `security_operations_policy.pdf` p.`3` [miss]
  - `#5` `intellidesk_architecture.pdf` p.`3` [miss]

### `qa-28` (easy, `quarterly_analytics_report.pdf` p.4)

- **Question:** What storage backend evaluation and indexing improvements are planned for Q4?
- **Expected Answer:** Q4 priorities include PGVector storage evaluation and incremental batch PDF re-indexing.
- **Expected Facts:** `['Q4', 'PDF', 're-indexing']`
- **Generated Answer:** The retrieved document does not explicitly mention any storage backend evaluation or indexing improvements planned for Q4.
- **Matched Facts:** `['Q4']`
- **Missing Facts:** `['PDF', 're-indexing']`
- **Judge Score:** `1.0` — The answer correctly states that the retrieved document does not mention any storage backend evaluation or indexing improvements planned for Q4.
- **Retrieved Top-5:**
  - `#1` `quarterly_analytics_report.pdf` p.`4` [HIT]
  - `#2` `partner_benchmark_report_2025.pdf` p.`4` [miss]
  - `#3` `partner_benchmark_report_2025.pdf` p.`3` [miss]
  - `#4` `partner_benchmark_report_2025.pdf` p.`2` [miss]
  - `#5` `quarterly_analytics_report.pdf` p.`2` [miss]

### `qa-31` (hard, `intellidesk_architecture.pdf` p.1)

- **Question:** On which loopback network interface and TCP socket does the current IntelliDesk web server listen out of the box?
- **Expected Answer:** IntelliDesk binds by default to 127.0.0.1 on port 8000.
- **Expected Facts:** `['127.0.0.1', '8000']`
- **Generated Answer:** The retrieved document does not provide information about the loopback network interface and TCP socket that the current IntelliDesk web server listens on out of the box.
- **Matched Facts:** `[]`
- **Missing Facts:** `['127.0.0.1', '8000']`
- **Judge Score:** `1.0` — The candidate answer correctly states that the retrieved documents do not provide information about the loopback network interface and TCP socket, which is directly supported by the retrieved context.
- **Retrieved Top-5:**
  - `#1` `intellidesk_architecture.pdf` p.`4` [miss]
  - `#2` `intellidesk_architecture.pdf` p.`1` [HIT]
  - `#3` `legacy_v1_gateway_notes.pdf` p.`4` [miss]
  - `#4` `legacy_v1_gateway_notes.pdf` p.`1` [miss]
  - `#5` `partner_benchmark_report_2025.pdf` p.`2` [miss]

### `qa-35` (hard, `intellidesk_architecture.pdf` p.2)

- **Question:** What sampling setting makes IntelliDesk's classifier deterministic, and how are incoming user prompts delimited?
- **Expected Answer:** Intent routing runs with temperature 0 and wraps user text in <user_query> tags.
- **Expected Facts:** `['0', '<user_query>']`
- **Generated Answer:** The sampling setting that makes IntelliDesk's classifier deterministic is not specified in the retrieved documents. Incoming user prompts are delimited using <user_query> tags.
- **Matched Facts:** `['<user_query>']`
- **Missing Facts:** `['0']`
- **Judge Score:** `0.0` — The claim that the sampling setting makes the classifier deterministic is not supported by any retrieved document. The claim about delimiters is partially supported but not explicitly stated in the documents.
- **Retrieved Top-5:**
  - `#1` `intellidesk_architecture.pdf` p.`4` [miss]
  - `#2` `intellidesk_architecture.pdf` p.`3` [miss]
  - `#3` `intellidesk_architecture.pdf` p.`2` [HIT]
  - `#4` `intellidesk_architecture.pdf` p.`1` [miss]
  - `#5` `security_operations_policy.pdf` p.`3` [miss]

### `qa-39` (hard, `intellidesk_architecture.pdf` p.3)

- **Question:** Why are passages returned from vector search enclosed in XML-style boundary markers before reaching the model?
- **Expected Answer:** Retrieved chunks are wrapped in <retrieved_document> delimiters to prevent indirect prompt injection.
- **Expected Facts:** `['<retrieved_document>', 'Retrieved', 'chunks', 'wrapped', 'retrieved_document', 'delimiters', 'prevent', 'indirect', 'prompt', 'injection']`
- **Generated Answer:** The passages returned from vector search are enclosed in XML-style boundary markers to prevent indirect prompt injection, as stated in the retrieved document.
- **Matched Facts:** `['Retrieved', 'prevent', 'indirect', 'prompt', 'injection']`
- **Missing Facts:** `['<retrieved_document>', 'chunks', 'wrapped', 'retrieved_document', 'delimiters']`
- **Judge Score:** `1.0` — The claim is directly supported by the retrieved context.
- **Retrieved Top-5:**
  - `#1` `intellidesk_architecture.pdf` p.`3` [HIT]
  - `#2` `security_operations_policy.pdf` p.`2` [miss]
  - `#3` `security_operations_policy.pdf` p.`3` [miss]
  - `#4` `quarterly_analytics_report.pdf` p.`4` [miss]
  - `#5` `intellidesk_architecture.pdf` p.`2` [miss]

### `qa-43` (hard, `intellidesk_architecture.pdf` p.4)

- **Question:** Which MIME type is emitted by IntelliDesk when delivering tokens incrementally over HTTP?
- **Expected Answer:** The streaming endpoint returns text/plain responses compatible with incremental token streaming.
- **Expected Facts:** `['text/plain', 'streaming', 'endpoint', 'responses', 'compatible', 'incremental', 'token']`
- **Generated Answer:** The MIME type emitted by IntelliDesk when delivering tokens incrementally over HTTP is text/plain.
- **Matched Facts:** `['text/plain', 'incremental', 'token']`
- **Missing Facts:** `['streaming', 'endpoint', 'responses', 'compatible']`
- **Judge Score:** `1.0` — The claim is directly supported by the retrieved context: 'The streaming endpoint returns text/plain responses compatible with incremental token streaming.'
- **Retrieved Top-5:**
  - `#1` `intellidesk_architecture.pdf` p.`4` [HIT]
  - `#2` `intellidesk_architecture.pdf` p.`1` [miss]
  - `#3` `security_operations_policy.pdf` p.`4` [miss]
  - `#4` `intellidesk_architecture.pdf` p.`3` [miss]
  - `#5` `legacy_v1_gateway_notes.pdf` p.`1` [miss]

### `qa-47` (hard, `security_operations_policy.pdf` p.1)

- **Question:** How big is each network read buffer while saving an upload, and what is the aggregate disk budget?
- **Expected Answer:** Incoming uploads stream in 64 KB chunks and enforce a 500 MB total directory quota.
- **Expected Facts:** `['64', 'KB', '500', 'MB']`
- **Generated Answer:** The retrieved documents do not provide information about the size of each network read buffer while saving an upload or the aggregate disk budget.
- **Matched Facts:** `[]`
- **Missing Facts:** `['64', 'KB', '500', 'MB']`
- **Judge Score:** `1.0` — The candidate answer correctly states that the retrieved documents do not provide information about the size of each network read buffer or the aggregate disk budget, which aligns with the retrieved context.
- **Retrieved Top-5:**
  - `#1` `security_operations_policy.pdf` p.`1` [HIT]
  - `#2` `legacy_v1_gateway_notes.pdf` p.`3` [miss]
  - `#3` `intellidesk_architecture.pdf` p.`3` [miss]
  - `#4` `partner_benchmark_report_2025.pdf` p.`3` [miss]
  - `#5` `partner_benchmark_report_2025.pdf` p.`1` [miss]

### `qa-51` (hard, `security_operations_policy.pdf` p.3)

- **Question:** Which speaker types can a client legally include in conversation history, and how are schema violations enforced?
- **Expected Answer:** Client conversation history only permits user and assistant roles via Pydantic Literal validation.
- **Expected Facts:** `['Client', 'conversation', 'history', 'permits', 'user', 'assistant', 'roles', 'Pydantic', 'Literal', 'validation']`
- **Generated Answer:** The retrieved document does not provide information about speaker types that can be included in conversation history or how schema violations are enforced.
- **Matched Facts:** `['conversation', 'history']`
- **Missing Facts:** `['Client', 'permits', 'user', 'assistant', 'roles', 'Pydantic', 'Literal', 'validation']`
- **Judge Score:** `1.0` — The candidate answer correctly states that the retrieved documents do not provide information about speaker types or schema violations enforcement.
- **Retrieved Top-5:**
  - `#1` `security_operations_policy.pdf` p.`3` [HIT]
  - `#2` `legacy_v1_gateway_notes.pdf` p.`1` [miss]
  - `#3` `legacy_v1_gateway_notes.pdf` p.`3` [miss]
  - `#4` `legacy_v1_gateway_notes.pdf` p.`4` [miss]
  - `#5` `legacy_v1_gateway_notes.pdf` p.`2` [miss]

### `qa-59` (hard, `quarterly_analytics_report.pdf` p.1)

- **Question:** How strong was customer renewal loyalty, and how fast did Asia-Pacific sales expand in Q3?
- **Expected Answer:** Gross customer retention stood at 96.4 percent with APAC bookings expanding 28 percent.
- **Expected Facts:** `['96.4', 'APAC', '28']`
- **Generated Answer:** The customer renewal loyalty in Q3 was strong, with a gross customer retention rate of 96.4 percent. Asia-Pacific sales expanded by 28 percent in Q3.
- **Matched Facts:** `['96.4', '28']`
- **Missing Facts:** `['APAC']`
- **Judge Score:** `1.0` — The claims in the answer are directly supported by the retrieved context: 'gross customer retention stood at 96.4 percent' and 'APAC bookings expanding 28 percent'.
- **Retrieved Top-5:**
  - `#1` `quarterly_analytics_report.pdf` p.`1` [HIT]
  - `#2` `partner_benchmark_report_2025.pdf` p.`1` [miss]
  - `#3` `quarterly_analytics_report.pdf` p.`3` [miss]
  - `#4` `partner_benchmark_report_2025.pdf` p.`3` [miss]
  - `#5` `quarterly_analytics_report.pdf` p.`2` [miss]

### `qa-63` (hard, `quarterly_analytics_report.pdf` p.2)

- **Question:** When did the third-quarter tail latency spike occur in production?
- **Expected Answer:** Tail p95 API latency remained at 185 milliseconds under peak morning load.
- **Expected Facts:** `['API', '185']`
- **Generated Answer:** The retrieved document does not contain information about the third-quarter tail latency spike in production.
- **Matched Facts:** `[]`
- **Missing Facts:** `['API', '185']`
- **Judge Score:** `1.0` — The candidate answer correctly states that the retrieved document does not contain information about the third-quarter tail latency spike in production.
- **Retrieved Top-5:**
  - `#1` `quarterly_analytics_report.pdf` p.`2` [HIT]
  - `#2` `partner_benchmark_report_2025.pdf` p.`2` [miss]
  - `#3` `quarterly_analytics_report.pdf` p.`3` [miss]
  - `#4` `quarterly_analytics_report.pdf` p.`4` [miss]
  - `#5` `quarterly_analytics_report.pdf` p.`1` [miss]

## (c) Facts Present but Judge Disagreed

### `qa-67` (hard, `quarterly_analytics_report.pdf` p.4)

- **Question:** Which relational vector extension and incremental document refresh mechanism top the Q4 engineering plan?
- **Expected Answer:** Q4 priorities include PGVector storage evaluation and incremental batch PDF re-indexing.
- **Expected Facts:** `['Q4', 'PDF', 're-indexing']`
- **Generated Answer:** The Q4 engineering plan mentions PGVector storage evaluation and incremental batch PDF re-indexing as top priorities.
- **Matched Facts:** `['Q4', 'PDF', 're-indexing']`
- **Missing Facts:** `[]`
- **Judge Score:** `0.0` — The claim about 'top priorities' is not directly supported by the retrieved context. The context only states the priorities but does not claim them as 'top'.
- **Retrieved Top-5:**
  - `#1` `quarterly_analytics_report.pdf` p.`4` [HIT]
  - `#2` `partner_benchmark_report_2025.pdf` p.`4` [miss]
  - `#3` `intellidesk_architecture.pdf` p.`3` [miss]
  - `#4` `intellidesk_architecture.pdf` p.`2` [miss]
  - `#5` `partner_benchmark_report_2025.pdf` p.`3` [miss]

## Passed

### `qa-01` (easy, `intellidesk_architecture.pdf` p.1)

- **Question:** What default host address and port does IntelliDesk's FastAPI gateway bind to?
- **Expected Answer:** IntelliDesk binds by default to 127.0.0.1 on port 8000.
- **Expected Facts:** `['127.0.0.1', '8000']`
- **Generated Answer:** The default host address and port for IntelliDesk's FastAPI gateway is 127.0.0.1 on port 8000.
- **Matched Facts:** `['127.0.0.1', '8000']`
- **Missing Facts:** `[]`
- **Judge Score:** `1.0` — The claim is directly supported by the retrieved context from the first document.
- **Retrieved Top-5:**
  - `#1` `intellidesk_architecture.pdf` p.`1` [HIT]
  - `#2` `intellidesk_architecture.pdf` p.`4` [miss]
  - `#3` `legacy_v1_gateway_notes.pdf` p.`4` [miss]
  - `#4` `intellidesk_architecture.pdf` p.`3` [miss]
  - `#5` `legacy_v1_gateway_notes.pdf` p.`1` [miss]

### `qa-07` (easy, `intellidesk_architecture.pdf` p.4)

- **Question:** Which local Ollama endpoint URL and default model does IntelliDesk target?
- **Expected Answer:** Ollama is targeted at http://localhost:11434 using the qwen3:8b model.
- **Expected Facts:** `['localhost:11434', 'qwen3:8b']`
- **Generated Answer:** The local Ollama endpoint URL targeted by IntelliDesk is http://localhost:11434, and the default model is qwen3:8b.
- **Matched Facts:** `['localhost:11434', 'qwen3:8b']`
- **Missing Facts:** `[]`
- **Judge Score:** `1.0` — The claims in the answer are directly supported by the retrieved context: the local Ollama endpoint URL and default model are explicitly stated in the document.
- **Retrieved Top-5:**
  - `#1` `intellidesk_architecture.pdf` p.`4` [HIT]
  - `#2` `intellidesk_architecture.pdf` p.`1` [miss]
  - `#3` `intellidesk_architecture.pdf` p.`3` [miss]
  - `#4` `intellidesk_architecture.pdf` p.`2` [miss]
  - `#5` `legacy_v1_gateway_notes.pdf` p.`4` [miss]

### `qa-13` (easy, `security_operations_policy.pdf` p.2)

- **Question:** Which magic-byte headers are required for PDF and XLSX uploads?
- **Expected Answer:** PDFs must start with %PDF- and XLSX files must start with PK zip headers.
- **Expected Facts:** `['%PDF-', 'XLSX', 'PK']`
- **Generated Answer:** The required magic-byte headers for PDF uploads are %PDF- and for XLSX uploads are PK zip headers.
- **Matched Facts:** `['%PDF-', 'XLSX', 'PK']`
- **Missing Facts:** `[]`
- **Judge Score:** `1.0` — The answer directly matches the retrieved context: PDF uploads must begin with %PDF- magic header, and XLSX files must begin with PK zip headers.
- **Retrieved Top-5:**
  - `#1` `security_operations_policy.pdf` p.`2` [HIT]
  - `#2` `security_operations_policy.pdf` p.`1` [miss]
  - `#3` `legacy_v1_gateway_notes.pdf` p.`3` [miss]
  - `#4` `intellidesk_architecture.pdf` p.`3` [miss]
  - `#5` `intellidesk_architecture.pdf` p.`1` [miss]

### `qa-22` (easy, `quarterly_analytics_report.pdf` p.1)

- **Question:** What were gross customer retention, APAC growth, and average contract value growth in Q3?
- **Expected Answer:** Gross retention was 96.4 percent, APAC bookings grew 28 percent, and average contract value rose 14 percent.
- **Expected Facts:** `['96.4', 'APAC', '28', '14']`
- **Generated Answer:** In Q3, gross customer retention was 96.4 percent, APAC bookings expanded 28 percent, and average contract value grew 14 percent.
- **Matched Facts:** `['96.4', 'APAC', '28', '14']`
- **Missing Facts:** `[]`
- **Judge Score:** `1.0` — All claims in the answer are directly supported by the retrieved context.
- **Retrieved Top-5:**
  - `#1` `quarterly_analytics_report.pdf` p.`1` [HIT]
  - `#2` `partner_benchmark_report_2025.pdf` p.`1` [miss]
  - `#3` `quarterly_analytics_report.pdf` p.`3` [miss]
  - `#4` `quarterly_analytics_report.pdf` p.`4` [miss]
  - `#5` `partner_benchmark_report_2025.pdf` p.`3` [miss]

### `qa-25` (easy, `quarterly_analytics_report.pdf` p.3)

- **Question:** How many support tickets were handled in Q3 and what was the median resolution time?
- **Expected Answer:** Support handled 1240 tickets in Q3 with a median resolution time of 19 minutes.
- **Expected Facts:** `['1240', 'Q3', '19']`
- **Generated Answer:** In Q3, 1240 support tickets were handled, and the median resolution time was 19 minutes.
- **Matched Facts:** `['1240', 'Q3', '19']`
- **Missing Facts:** `[]`
- **Judge Score:** `1.0` — The answer directly matches the retrieved context: 'Support handled 1240 total tickets during Q3 with a median resolution time of 19 minutes.'
- **Retrieved Top-5:**
  - `#1` `quarterly_analytics_report.pdf` p.`3` [HIT]
  - `#2` `partner_benchmark_report_2025.pdf` p.`3` [miss]
  - `#3` `quarterly_analytics_report.pdf` p.`2` [miss]
  - `#4` `quarterly_analytics_report.pdf` p.`1` [miss]
  - `#5` `quarterly_analytics_report.pdf` p.`4` [miss]

### `qa-55` (hard, `security_operations_policy.pdf` p.4)

- **Question:** How long must immutable append-only compliance records be kept under the active security policy?
- **Expected Answer:** Security audit logs must be retained for 90 days in immutable append-only storage.
- **Expected Facts:** `['90', 'append-only']`
- **Generated Answer:** The active security policy requires that immutable append-only compliance records be retained for 90 days.
- **Matched Facts:** `['90', 'append-only']`
- **Missing Facts:** `[]`
- **Judge Score:** `1.0` — The claim is directly supported by the retrieved context: 'Security audit logs must be retained for 90 days in immutable append-only storage.'
- **Retrieved Top-5:**
  - `#1` `security_operations_policy.pdf` p.`4` [HIT]
  - `#2` `security_operations_policy.pdf` p.`1` [miss]
  - `#3` `security_operations_policy.pdf` p.`3` [miss]
  - `#4` `security_operations_policy.pdf` p.`2` [miss]
  - `#5` `legacy_v1_gateway_notes.pdf` p.`4` [miss]
