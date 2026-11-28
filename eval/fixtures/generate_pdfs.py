"""Generate the 5 multi-page sample PDFs (3 target + 2 distractors) for IntelliDesk evals."""

from pathlib import Path

PDF_DIR = Path(__file__).resolve().parent / "pdfs"

DISTRACTOR_PDFS: tuple[str, ...] = (
    "legacy_v1_gateway_notes.pdf",
    "partner_benchmark_report_2025.pdf",
)

SAMPLE_DOCUMENTS: dict[str, list[list[str]]] = {
    "intellidesk_architecture.pdf": [
        [
            "IntelliDesk Architecture Guide - Page 1: FastAPI Gateway and Authentication",
            "IntelliDesk exposes a FastAPI HTTP gateway bound by default to 127.0.0.1 "
            "on port 8000.",
            "Protected endpoints require X-API-Key or Authorization Bearer tokens via "
            "require_api_key.",
            "CORS middleware disables allow_credentials and restricts methods to GET, "
            "POST, and OPTIONS.",
        ],
        [
            "IntelliDesk Architecture Guide - Page 2: LangGraph Multi-Agent Orchestrator",
            "The LangGraph orchestrator routes queries across four agents: pdf_qa, "
            "code_review, data_analysis, and debate.",
            "Intent routing runs with temperature 0 and wraps user text in <user_query> tags.",
            "Graph execution enforces a maximum recursion limit of 10 steps per request.",
        ],
        [
            "IntelliDesk Architecture Guide - Page 3: ChromaDB RAG Pipeline",
            "Uploaded PDFs are extracted page by page and split with CHUNK_SIZE 1000 "
            "and CHUNK_OVERLAP 200.",
            "Vector search retrieves the top 5 matching chunks controlled by RETRIEVAL_TOP_K.",
            "Retrieved chunks are wrapped in <retrieved_document> delimiters to prevent "
            "indirect prompt injection.",
        ],
        [
            "IntelliDesk Architecture Guide - Page 4: Ollama Local Inference and Streaming",
            "Local LLM inference targets Ollama at http://localhost:11434 using model qwen3:8b.",
            "Synchronous chat requests apply a 120 second HTTP timeout via httpx.AsyncClient.",
            "The streaming endpoint returns text/plain responses compatible with "
            "incremental token streaming.",
        ],
    ],
    "security_operations_policy.pdf": [
        [
            "Security Operations Policy - Page 1: File Upload Limits and Streaming",
            "PDF uploads are capped at MAX_PDF_SIZE_MB 20 MB while spreadsheets allow 50 MB.",
            "Plain text and source code uploads are capped at MAX_TEXT_SIZE_MB 5 MB.",
            "Incoming uploads stream in 64 KB chunks and enforce a 500 MB total directory quota.",
        ],
        [
            "Security Operations Policy - Page 2: Magic Bytes and Filename Sanitization",
            "Every PDF upload must begin with the %PDF- magic header before acceptance.",
            "XLSX files must begin with PK zip headers and text files must decode "
            "cleanly as UTF-8.",
            "Filenames strip directory traversal paths and store on disk under random "
            "UUID hex names.",
        ],
        [
            "Security Operations Policy - Page 3: Prompt Injection and Role Hardening",
            "Client conversation history only permits user and assistant roles via "
            "Pydantic Literal validation.",
            "Any client-supplied system role or unexpected extra JSON field is rejected "
            "with HTTP 422.",
            "Closing <retrieved_document> tags inside untrusted documents are "
            "HTML-escaped prior to prompting.",
        ],
        [
            "Security Operations Policy - Page 4: Incident Response and Key Rotation",
            "Suspected INTELLIDESK_API_KEY leaks require credential rotation within 15 minutes.",
            "Security audit logs must be retained for 90 days in immutable append-only storage.",
            "Non-loopback deployments without an API key fail closed with HTTP 401.",
        ],
    ],
    "quarterly_analytics_report.pdf": [
        [
            "Quarterly Analytics Report - Page 1: Q3 Revenue and Customer Growth",
            "Total annual recurring revenue in Q3 reached 4.82 million USD across "
            "142 enterprise accounts.",
            "Gross customer retention stood at 96.4 percent with APAC bookings "
            "expanding 28 percent.",
            "Average contract value rose 14 percent following multi-agent workspace adoption.",
        ],
        [
            "Quarterly Analytics Report - Page 2: Service Latency and Availability SLOs",
            "Median p50 API latency across all endpoints measured 42 milliseconds in Q3.",
            "Tail p95 API latency remained at 185 milliseconds under peak morning load.",
            "Platform uptime achieved 99.94 percent while GPU cluster utilization "
            "averaged 67 percent.",
        ],
        [
            "Quarterly Analytics Report - Page 3: Support Ticket Distribution",
            "Support handled 1240 total tickets during Q3 with a median resolution time "
            "of 19 minutes.",
            "Ticket share by agent was 38 percent PDF QA, 27 percent code review, "
            "22 percent data analysis, and 13 percent debate.",
            "Automated RAG citations reduced repeat documentation questions by 31 percent.",
        ],
        [
            "Quarterly Analytics Report - Page 4: Q4 Engineering Roadmap",
            "Q4 priorities include PGVector storage evaluation and incremental batch "
            "PDF re-indexing.",
            "Role-based access control per workspace will ship alongside per-tenant usage quotas.",
            "Engineering targets reducing tail p95 API latency below 150 milliseconds by year end.",
        ],
    ],
    "legacy_v1_gateway_notes.pdf": [
        [
            "Legacy v1 Gateway Notes - Page 1: Deprecated HTTP Server and Token Auth",
            "The deprecated v1 gateway listened on 0.0.0.0 port 8080 behind an internal proxy.",
            "Legacy endpoints accepted X-Legacy-Token headers without Bearer validation.",
            "Older CORS rules enabled allow_credentials and allowed PUT and DELETE methods.",
        ],
        [
            "Legacy v1 Gateway Notes - Page 2: Older 3-Agent Pipeline and FAISS Index",
            "Version 1 routed requests across three bots: doc_bot, lint_bot, and sql_bot.",
            "Legacy routing ran at temperature 0.7 with a 25 step recursion cap.",
            "The deprecated FAISS pipeline used chunk size 512, overlap 64, and top 3 results.",
        ],
        [
            "Legacy v1 Gateway Notes - Page 3: Deprecated File Limits and Storage",
            "Legacy v1 uploads capped PDF documents at 10 MB and spreadsheets at 25 MB.",
            "Text uploads were restricted to 2 MB, streamed in 32 KB buffers under a 100 MB cap.",
            "Version 1 kept original client filenames on disk and skipped UTF-8 validation.",
        ],
        [
            "Legacy v1 Gateway Notes - Page 4: Older Inference Host and Audit Retention",
            "Version 1 queried an Ollama daemon on port 11435 running llama3.1:8b with a "
            "30s timeout.",
            "All responses returned buffered application/json payloads without token streaming.",
            "Deprecated v1 policy kept audit logs for 30 days and rotated keys within 60 minutes.",
        ],
    ],
    "partner_benchmark_report_2025.pdf": [
        [
            "Partner Benchmark Report 2025 - Page 1: Annual Revenue and Account Footprint",
            "External benchmark peers reported 3.15 million USD in annual recurring revenue "
            "across 98 accounts.",
            "Peer gross retention averaged 91.2 percent while EMEA bookings expanded 19 percent.",
            "Average contract value in the 2025 cohort increased 8 percent year over year.",
        ],
        [
            "Partner Benchmark Report 2025 - Page 2: Latency and Cluster Telemetry",
            "Peer median p50 API latency measured 78 milliseconds across regional gateways.",
            "Tail p95 API latency reached 310 milliseconds during batch ingestion peaks.",
            "Benchmark availability averaged 99.72 percent with 84 percent GPU cluster load.",
        ],
        [
            "Partner Benchmark Report 2025 - Page 3: Support Volume and Resolution Mix",
            "Partner support teams closed 890 tickets in 2025 with a 34 minute median turnaround.",
            "Category shares were 45 percent document lookup, 25 percent code analysis, "
            "20 percent metrics, and 10 percent comparison.",
            "Static FAQ links lowered repeat documentation inquiries by 18 percent.",
        ],
        [
            "Partner Benchmark Report 2025 - Page 4: 2026 Peer Infrastructure Outlook",
            "Peer engineering teams evaluated Milvus and Qdrant alongside quarterly full "
            "re-indexing.",
            "Project-level access lists were prioritized ahead of global rate limits.",
            "Partner benchmarks targeted bringing tail p95 latency under 220 milliseconds.",
        ],
    ],
}


def _escape_pdf_text(line: str) -> str:
    return line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_multipage_pdf(pages: list[list[str]]) -> bytes:
    """Construct a valid multi-page PDF 1.4 byte payload from text lines per page."""
    # Object numbering:
    # 1: Catalog
    # 2: Pages
    # 3: Font F1 (Helvetica)
    # Per page i (0-indexed): page_obj = 4 + 2*i, content_obj = 5 + 2*i
    num_pages = len(pages)
    page_ids = [4 + 2 * i for i in range(num_pages)]
    kids_ref = " ".join(f"{pid} 0 R" for pid in page_ids)

    objects: list[bytes] = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        f"2 0 obj\n<< /Type /Pages /Kids [{kids_ref}] /Count {num_pages} >>\nendobj\n".encode(
            "latin-1"
        ),
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]

    for i, lines in enumerate(pages):
        page_id = 4 + 2 * i
        content_id = 5 + 2 * i
        stream_cmds = ["BT", "/F1 11 Tf", "50 740 Td", "16 TL"]
        for idx, line in enumerate(lines):
            prefix = "" if idx == 0 else "T* "
            stream_cmds.append(f"{prefix}({_escape_pdf_text(line)}) Tj")
        stream_cmds.append("ET")
        stream_bytes = ("\n".join(stream_cmds) + "\n").encode("latin-1")

        objects.append(
            (
                f"{page_id} 0 obj\n"
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>\n"
                f"endobj\n"
            ).encode("latin-1")
        )
        objects.append(
            (
                f"{content_id} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1")
                + stream_bytes
                + b"endstream\nendobj\n"
            )
        )

    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)

    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets:
        buf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    buf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("latin-1")
    )
    return bytes(buf)


def generate_all_pdfs(output_dir: Path | None = None) -> list[Path]:
    """Write all 5 sample PDFs (3 target + 2 distractors) to output_dir and return their paths."""
    target_dir = output_dir or PDF_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for filename, pages in SAMPLE_DOCUMENTS.items():
        path = target_dir / filename
        path.write_bytes(build_multipage_pdf(pages))
        written.append(path)
    return written


if __name__ == "__main__":
    for pdf_path in generate_all_pdfs():
        print(f"Generated {pdf_path}")
