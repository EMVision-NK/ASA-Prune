import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URL = "https://validation-server.onrender.com/api/upload/"
DEFAULT_RESULTS = PROJECT_ROOT / "logs/asa_prune/egoschema_submission_results.jsonl"
DEFAULT_EXPECTED_COUNT = 5031


def load_submission_count(json_file):
    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Submission file must contain a JSON object: {json_file}")
    return len(data)


def send_post_request(json_file, url):
    headers = {"Content-Type": "application/json"}
    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    return requests.post(url, headers=headers, json=data)


def find_latest_submission(search_root):
    root = Path(search_root)
    candidates = sorted(root.glob("**/inference_results_egoschema_*.json"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"No EgoSchema submission file found under: {root}")
    return candidates[-1]


def append_result(result_file, payload):
    result_path = Path(result_file)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with result_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=True) + "\n")


def parse_response_content(response):
    try:
        return response.json()
    except ValueError:
        return response.text


def parse_accuracy_summary(response_content):
    if not isinstance(response_content, str):
        return {}

    patterns = {
        "total": r"Total result:\s*(\d+)\s+correct,\s*(\d+)\s+wrong,\s*(\d+)\s+missing,\s*(\d+)\s+invalid,\s*accuracy:\s*([0-9.]+)",
        "subset": r"Subset result:\s*(\d+)\s+correct,\s*(\d+)\s+wrong,\s*(\d+)\s+missing,\s*(\d+)\s+invalid,\s*accuracy:\s*([0-9.]+)",
    }

    summary = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, response_content)
        if match:
            summary[key] = {
                "correct": int(match.group(1)),
                "wrong": int(match.group(2)),
                "missing": int(match.group(3)),
                "invalid": int(match.group(4)),
                "accuracy": float(match.group(5)),
            }
    return summary


def write_json(path, payload):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")


def find_latest_results_json(out_dir):
    candidates = sorted(Path(out_dir).glob("**/*_results.json"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        return None
    return candidates[-1]


def make_record(submission_file, url, out_dir, submission_count, skipped, skip_reason, response_payload=None, response=None):
    record = {
        "submitted_at_utc": datetime.now(timezone.utc).isoformat(),
        "submission_file": str(submission_file),
        "url": url,
        "submission_count": submission_count,
        "skipped": skipped,
        "skip_reason": skip_reason,
        "out_dir": str(out_dir) if out_dir else None,
    }
    if response is not None:
        parsed_content = parse_response_content(response)
        record.update(
            {
                "status_code": response.status_code,
                "ok": response.ok,
                "response": parsed_content,
                "accuracy_summary": parse_accuracy_summary(parsed_content if isinstance(parsed_content, str) else json.dumps(parsed_content, ensure_ascii=True)),
            }
        )
    elif response_payload is not None:
        record.update(response_payload)
    return record


def main():
    parser = argparse.ArgumentParser(description="Submit an EgoSchema result file and store submission records.")
    parser.add_argument("--f", help="Path to the EgoSchema submission JSON file.")
    parser.add_argument(
        "--search-root",
        default=str(PROJECT_ROOT / "logs/ov-7b-asa_prune-egoschema"),
        help="If --f is omitted, recursively search this directory for the newest EgoSchema submission JSON.",
    )
    parser.add_argument(
        "--result-file",
        default=str(DEFAULT_RESULTS),
        help="Append one JSON line per submission result to this file.",
    )
    parser.add_argument("--url", default=DEFAULT_URL, help="Submission endpoint.")
    parser.add_argument("--dry-run", action="store_true", help="Resolve target submission file and print metadata only.")
    parser.add_argument("--out-dir", help="Evaluation output directory.")
    parser.add_argument("--expected-count", type=int, default=DEFAULT_EXPECTED_COUNT, help="Expected full submission size.")
    parser.add_argument(
        "--skip-if-count-mismatch",
        action="store_true",
        help="Skip submission if the JSON entry count does not match --expected-count.",
    )

    args = parser.parse_args()

    if args.out_dir:
        out_dir = Path(args.out_dir).resolve()
        submission_file = Path(args.f).resolve() if args.f else find_latest_submission(out_dir / "submissions")
    else:
        out_dir = None
        submission_file = Path(args.f).resolve() if args.f else find_latest_submission(args.search_root)
    submission_file = submission_file.resolve()

    submission_count = load_submission_count(submission_file)

    if args.dry_run:
        print(f"Resolved submission file: {submission_file}")
        print(f"Submission count: {submission_count}")
        print(f"Expected count: {args.expected_count}")
        print(f"Result file: {Path(args.result_file).resolve()}")
        print(f"Submission URL: {args.url}")
        if out_dir:
            print(f"Out dir: {out_dir}")
        return

    if args.skip_if_count_mismatch and submission_count != args.expected_count:
        skip_reason = f"submission_count_mismatch: expected {args.expected_count}, got {submission_count}"
        result_record = make_record(submission_file, args.url, out_dir, submission_count, True, skip_reason)
        append_result(args.result_file, result_record)

        if out_dir:
            lmms_eval_results_path = find_latest_results_json(out_dir)
            submission_record = dict(result_record)
            submission_record["lmms_eval_results_json"] = str(lmms_eval_results_path) if lmms_eval_results_path else None
            write_json(out_dir / "submission_record.json", submission_record)
            write_json(
                out_dir / "result.json",
                {
                    "submitted_at_utc": result_record["submitted_at_utc"],
                    "submission_file": str(submission_file),
                    "submission_url": args.url,
                    "submission_count": submission_count,
                    "skipped": True,
                    "skip_reason": skip_reason,
                    "lmms_eval_results_json": str(lmms_eval_results_path) if lmms_eval_results_path else None,
                    "accuracy_summary": {},
                    "raw_response": None,
                },
            )

        print(f"Skip submission: {skip_reason}")
        print(f"Recorded to: {Path(args.result_file).resolve()}")
        if out_dir:
            print(f"Submission record: {out_dir / 'submission_record.json'}")
            print(f"Result summary: {out_dir / 'result.json'}")
        return

    response = send_post_request(str(submission_file), args.url)
    parsed_content = parse_response_content(response)
    accuracy_summary = parse_accuracy_summary(parsed_content if isinstance(parsed_content, str) else json.dumps(parsed_content, ensure_ascii=True))

    result_record = make_record(
        submission_file,
        args.url,
        out_dir,
        submission_count,
        False,
        None,
        response_payload={
            "status_code": response.status_code,
            "ok": response.ok,
            "response": parsed_content,
            "accuracy_summary": accuracy_summary,
        },
    )
    append_result(args.result_file, result_record)

    if out_dir:
        submission_record_path = out_dir / "submission_record.json"
        result_json_path = out_dir / "result.json"
        lmms_eval_results_path = find_latest_results_json(out_dir)

        submission_record = dict(result_record)
        submission_record["lmms_eval_results_json"] = str(lmms_eval_results_path) if lmms_eval_results_path else None
        write_json(submission_record_path, submission_record)

        result_summary = {
            "submitted_at_utc": result_record["submitted_at_utc"],
            "submission_file": str(submission_file),
            "submission_url": args.url,
            "submission_count": submission_count,
            "status_code": response.status_code,
            "ok": response.ok,
            "skipped": False,
            "skip_reason": None,
            "lmms_eval_results_json": str(lmms_eval_results_path) if lmms_eval_results_path else None,
            "accuracy_summary": accuracy_summary,
            "raw_response": parsed_content,
        }
        write_json(result_json_path, result_summary)

    print(f"Response Status Code: {response.status_code}")
    print(f"Response Content:\n{parsed_content}")
    print(f"Recorded to: {Path(args.result_file).resolve()}")
    if out_dir:
        print(f"Submission record: {out_dir / 'submission_record.json'}")
        print(f"Result summary: {out_dir / 'result.json'}")


if __name__ == "__main__":
    main()
