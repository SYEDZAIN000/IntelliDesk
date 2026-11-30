"""Generate a blank human labeling template JSON from an error_analysis markdown report."""

import argparse
import json
import re
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_ERROR_ANALYSIS_PATH = EVAL_DIR / "results" / "error_analysis_20261129T095246Z.md"
DEFAULT_OUTPUT_PATH = EVAL_DIR / "fixtures" / "human_labels.json"
VALID_HUMAN_LABELS: tuple[str, ...] = ("correct", "incorrect", "refusal")

_HEADER_RE = re.compile(r"^### `([^`]+)` \(([^,]+), `([^`]+)` p\.(\d+)\)\s*$")


def parse_error_analysis_entries(markdown_text: str) -> list[dict[str, Any]]:
    """Extract sampled QA entries from an error_analysis markdown file without judge scores."""
    entries: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    for raw_line in markdown_text.splitlines():
        line = raw_line.strip()
        header_match = _HEADER_RE.match(line)
        if header_match:
            if current is not None:
                entries.append(current)
            qid, difficulty, pdf_name, page_str = header_match.groups()
            current = {
                "id": qid,
                "difficulty": difficulty.strip(),
                "pdf": pdf_name.strip(),
                "source_page": int(page_str),
                "question": "",
                "expected_answer": "",
                "generated_answer": "",
                "human_label": None,
                "notes": "",
            }
            continue

        if current is None:
            continue

        if line.startswith("- **Question:** "):
            current["question"] = line.removeprefix("- **Question:** ").strip()
        elif line.startswith("- **Expected Answer:** "):
            current["expected_answer"] = line.removeprefix("- **Expected Answer:** ").strip()
        elif line.startswith("- **Generated Answer:** "):
            current["generated_answer"] = line.removeprefix("- **Generated Answer:** ").strip()

    if current is not None:
        entries.append(current)

    return entries


def build_human_labels_template(
    entries: list[dict[str, Any]],
    *,
    source_label: str,
) -> dict[str, Any]:
    """Build a blank labeling template JSON structure for human annotation."""
    return {
        "source_error_analysis": source_label,
        "valid_labels": list(VALID_HUMAN_LABELS),
        "instructions": (
            "Fill `human_label` for each item with one of: "
            "'correct', 'incorrect', or 'refusal'."
        ),
        "items": sorted(entries, key=lambda item: str(item["id"])),
    }


def generate_human_labels_template(
    error_analysis_path: Path = DEFAULT_ERROR_ANALYSIS_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> Path:
    """Read an error_analysis markdown report and write a blank human_labels.json template."""
    markdown_text = error_analysis_path.read_text(encoding="utf-8")
    entries = parse_error_analysis_entries(markdown_text)
    if not entries:
        raise ValueError(f"No sampled question entries parsed from {error_analysis_path}")

    repo_root = EVAL_DIR.parent
    try:
        source_label = error_analysis_path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        source_label = str(error_analysis_path)

    payload = build_human_labels_template(entries, source_label=source_label)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a blank human_labels.json template from an error_analysis report."
    )
    parser.add_argument(
        "--error-analysis",
        type=Path,
        default=DEFAULT_ERROR_ANALYSIS_PATH,
        help="Path to error_analysis_<timestamp>.md.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Destination path for human_labels.json template.",
    )
    args = parser.parse_args()
    written = generate_human_labels_template(
        error_analysis_path=args.error_analysis,
        output_path=args.output,
    )
    print(f"Generated blank human labels template: {written}")


if __name__ == "__main__":
    main()
