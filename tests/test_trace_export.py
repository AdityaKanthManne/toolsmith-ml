import json

import pytest

from toolsmith.trace_export import build_evaluation_events, export_evaluation_events


def examples():
    return [
        {
            "prompt": "Private prompt text must not be exported",
            "expected": {
                "tool": "get_revenue",
                "arguments": {"company": "Apple", "fiscal_year": 2025},
            },
        },
        {
            "prompt": "Another private prompt",
            "expected": {
                "tool": "search_filing",
                "arguments": {"company": "Microsoft", "query": "risk factors"},
            },
        },
    ]


def test_builds_success_and_failure_events_without_payloads():
    predictions = [
        {"tool": "get_revenue", "arguments": {"company": "Apple", "fiscal_year": 2025}},
        {"tool": "calculate_growth", "arguments": {"company": "Microsoft", "start_year": 2024, "end_year": 2025}},
    ]
    events = build_evaluation_events(examples(), predictions, run_id="run-test")
    assert [event["status"] for event in events] == ["ok", "error"]
    assert events[1]["attributes"]["error_category"] == "tool_selection_mismatch"
    encoded = json.dumps(events)
    assert "Private prompt text" not in encoded
    assert "risk factors" not in encoded
    assert events[0]["run_id"] == "run-test"


def test_exports_jsonl_for_traceforge(tmp_path):
    destination = tmp_path / "events.jsonl"
    predictions = [
        {"tool": "get_revenue", "arguments": {"company": "Apple", "fiscal_year": 2025}},
        {"tool": "search_filing", "arguments": {"company": "Microsoft", "query": "risk factors"}},
    ]
    run_id = export_evaluation_events(examples(), predictions, destination, run_id="run-test")
    rows = [json.loads(line) for line in destination.read_text().splitlines()]
    assert run_id == "run-test"
    assert len(rows) == 2
    assert all(row["schema_version"] == "1.0" for row in rows)


def test_requires_matching_nonempty_inputs():
    with pytest.raises(ValueError, match="matching, nonempty"):
        build_evaluation_events([], [])
