"""Export redacted ToolSmith evaluation outcomes for TraceForge."""
from __future__ import annotations

import argparse
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .core import validate_call


def build_evaluation_events(
    examples: list[dict[str, Any]],
    predictions: list[str | dict[str, Any]],
    *,
    run_id: str | None = None,
) -> list[dict[str, Any]]:
    """Build versioned events without prompts, argument values, or exception text."""
    if len(examples) != len(predictions) or not examples:
        raise ValueError("Provide matching, nonempty examples and predictions")
    run_id = run_id or uuid.uuid4().hex
    events = []
    for index, (example, prediction) in enumerate(zip(examples, predictions)):
        expected = validate_call(example["expected"])
        started = time.perf_counter()
        schema_valid = True
        try:
            actual = validate_call(prediction)
        except (ValueError, TypeError, json.JSONDecodeError):
            actual = None
            schema_valid = False
        duration_ms = (time.perf_counter() - started) * 1000
        tool_correct = bool(actual and actual["tool"] == expected["tool"])
        exact_call_correct = bool(actual and actual == expected)
        if not schema_valid:
            status, error_category = "error", "invalid_call"
        elif not tool_correct:
            status, error_category = "error", "tool_selection_mismatch"
        elif not exact_call_correct:
            status, error_category = "error", "argument_mismatch"
        else:
            status, error_category = "ok", None
        events.append({
            "schema_version": "1.0",
            "run_id": run_id,
            "event_id": uuid.uuid4().hex,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "operation": "toolsmith.evaluate_case",
            "status": status,
            "duration_ms": round(duration_ms, 3),
            "attributes": {
                "case_index": index,
                "schema_valid": schema_valid,
                "tool_correct": tool_correct,
                "exact_call_correct": exact_call_correct,
                "expected_tool": expected["tool"],
                "predicted_tool": actual["tool"] if actual else None,
                "error_category": error_category,
            },
        })
    return events


def export_evaluation_events(
    examples: list[dict[str, Any]],
    predictions: list[str | dict[str, Any]],
    output_path: str | Path,
    *,
    run_id: str | None = None,
) -> str:
    events = build_evaluation_events(examples, predictions, run_id=run_id)
    Path(output_path).write_text(
        "".join(json.dumps(event, separators=(",", ":")) + "\n" for event in events),
        encoding="utf-8",
    )
    return events[0]["run_id"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ToolSmith evaluation outcomes as TraceForge JSONL")
    parser.add_argument("--dataset", default="data/examples.json")
    parser.add_argument("--predictions", required=True, help="JSON array of candidate tool calls")
    parser.add_argument("--output", default="toolsmith-events.jsonl")
    args = parser.parse_args()
    examples = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    predictions = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
    run_id = export_evaluation_events(examples, predictions, args.output)
    print(json.dumps({"run_id": run_id, "event_count": len(examples), "output": args.output}, indent=2))


if __name__ == "__main__":
    main()
