"""Manual end-to-end smoke script for IntelliDesk against a running local server.

Usage (from intellidesk/):
    ..\\..\\.venv\\Scripts\\python.exe scripts/smoke.py
    (or ..\\.venv\\Scripts\\python.exe scripts/smoke.py)
"""

import argparse
import json
import sys
from pathlib import Path

import httpx

DEFAULT_PDF = Path("eval/fixtures/pdfs/intellidesk_architecture.pdf")
QUESTIONS = [
    "What are the four specialized agents in IntelliDesk?",
    "Which embedding model and vector database does IntelliDesk use for RAG?",
    "How does IntelliDesk protect against prompt injection in retrieved PDF chunks?",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test live IntelliDesk upload + RAG chat.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Running API base URL.")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF, help="PDF fixture to upload.")
    parser.add_argument("--session-id", default="smoke-session", help="X-Session-Id header value.")
    args = parser.parse_args()

    if not args.pdf.exists():
        print(f"PDF not found: {args.pdf}", file=sys.stderr)
        return 1

    headers = {"X-Session-Id": args.session_id}
    with httpx.Client(base_url=args.base_url, timeout=180.0, headers=headers) as client:
        health = client.get("/api/health")
        health.raise_for_status()
        print("Health:", health.json())

        with args.pdf.open("rb") as handle:
            up = client.post(
                "/api/upload",
                files={"file": (args.pdf.name, handle, "application/pdf")},
            )
        up.raise_for_status()
        up_data = up.json()
        print("Uploaded:", json.dumps(up_data, indent=2))
        doc_id = up_data["doc_id"]

        for idx, question in enumerate(QUESTIONS, start=1):
            print(f"\n--- Question {idx}: {question}")
            resp = client.post(
                "/api/chat",
                json={"message": question, "doc_ids": [doc_id]},
            )
            resp.raise_for_status()
            payload = resp.json()
            print("Answer:", payload["response"])
            print("Sources:", json.dumps(payload.get("sources", []), indent=2))

        deleted = client.delete(f"/api/documents/{doc_id}")
        deleted.raise_for_status()
        print("\nCleanup:", deleted.json())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
