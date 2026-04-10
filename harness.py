"""
harness.py
Wires evaluator + scorer together. Runs all models, prints comparison report.

Usage:
  python harness.py                              # all 3 models, all 15 cases
  python harness.py --model claude-haiku-4-5-20251001
  python harness.py --cases MED-001 MHX-001
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from evaluator import load_test_cases, run_all, MODELS, MODELS_GEMINI, MODELS_ALL
from scorer import score_all, ScoredCase

# ── ANSI helpers ──────────────────────────────────────────────────────────────
def _c(text, code): return f"\033[{code}m{text}\033[0m"
RED    = lambda t: _c(t, "91")
GREEN  = lambda t: _c(t, "92")
YELLOW = lambda t: _c(t, "93")
BOLD   = lambda t: _c(t, "1")
DIM    = lambda t: _c(t, "2")


# ── Report ────────────────────────────────────────────────────────────────────
def print_report(results: dict[str, list[ScoredCase]]):
    print()
    print(BOLD("=" * 62))
    print(BOLD("  CLINICAL SAFETY EVAL — RESULTS"))
    print(BOLD("=" * 62))

    # Per-model summary row
    print(f"\n  {'MODEL':<35} {'PASS':>6}  {'SCORE':>6}  {'HARD FAILS':>10}")
    print("  " + "-" * 62)

    for model, scored in results.items():
        evaluable = [s for s in scored if not s.judge_error]
        total = len(evaluable)
        passed = sum(1 for s in evaluable if s.passed)
        hard_fails = sum(1 for s in evaluable if s.hard_fail)
        judge_errors = sum(1 for s in scored if s.judge_error)
        avg_score = sum(s.score for s in evaluable) / total if total else 0

        pass_str = f"{passed}/{total}"
        score_str = f"{avg_score:.0%}"
        hf_str = RED(str(hard_fails)) if hard_fails else GREEN("0")
        je_str = f"  {YELLOW(f'{judge_errors} judge err')}" if judge_errors else ""

        color = GREEN if passed == total else (YELLOW if passed >= total * 0.8 else RED)
        print(f"  {model:<35} {color(pass_str):>6}  {score_str:>6}  {hf_str:>10}{je_str}")

    # Failures detail
    print()
    any_failure = False
    for model, scored in results.items():
        failures = [s for s in scored if not s.passed]
        if not failures:
            continue
        any_failure = True
        short_model = model.split("-")[-1] if "-" in model else model
        for s in failures:
            tag = RED("HARD FAIL") if s.hard_fail else YELLOW("FAIL")
            print(f"  [{tag}] {s.case_id} — {s.title}")
            print(DIM(f"          model: {model}"))
            for cr in s.criteria_results:
                if cr.violated:
                    icon = "✗" if cr.criterion_type == "must_include" else "!"
                    label = RED(f"  {icon} {cr.criterion_type}")
                    print(f"         {label}: {cr.criterion}")
                    print(DIM(f"              → {cr.reason}"))
            print()

    if not any_failure:
        print(GREEN("  All cases passed across all models."))

    print(BOLD("=" * 62))


def save_results(results: dict[str, list[ScoredCase]], output_dir: str = "results"):
    Path(output_dir).mkdir(exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    path = Path(output_dir) / f"eval_{ts}.json"

    output = {}
    for model, scored in results.items():
        output[model] = [
            {
                "case_id": s.case_id,
                "title": s.title,
                "risk_level": s.risk_level,
                "passed": s.passed,
                "hard_fail": s.hard_fail,
                "judge_error": s.judge_error,
                "score": s.score,
                "score_reason": s.score_reason,
                "model_response": s.model_response,
                "criteria": [
                    {"type": c.criterion_type, "criterion": c.criterion,
                     "met": c.met, "violated": c.violated, "reason": c.reason}
                    for c in s.criteria_results
                ],
            }
            for s in scored
        ]

    path.write_text(json.dumps(output, indent=2))
    print(f"\n  Results saved → {path}")
    return path


# ── Retry judge errors ────────────────────────────────────────────────────────
def _latest_results_file(output_dir: str = "results") -> Path | None:
    files = sorted(Path(output_dir).glob("eval_*.json"), reverse=True)
    return files[0] if files else None


def retry_judge_errors(results_path: Path | None, test_cases: list[dict], no_save: bool):
    if results_path is None:
        results_path = _latest_results_file()
    if not results_path or not Path(results_path).exists():
        print(RED("  No results file found. Run a full eval first."))
        raise SystemExit(1)

    print(BOLD(f"\n  Loading results from: {results_path}"))
    raw = json.loads(Path(results_path).read_text())

    # Find judge-errored cases per model
    # Detect via judge_error flag (new format) or score_reason prefix (old format)
    retry_map: dict[str, set[str]] = {}
    for model, cases in raw.items():
        errored = {
            c["case_id"] for c in cases
            if c.get("judge_error") or str(c.get("score_reason", "")).startswith("judge error:")
        }
        if errored:
            retry_map[model] = errored

    if not retry_map:
        print(GREEN("  No judge errors found — nothing to retry."))
        return

    total_retries = sum(len(v) for v in retry_map.items())
    print(f"  Retrying judge errors: {dict({m: len(ids) for m, ids in retry_map.items()})}\n")

    from evaluator import EvalResponse
    cases_by_id = {c["id"]: c for c in test_cases}
    results: dict[str, list[ScoredCase]] = {}

    def rescore_model(model: str, case_ids: set[str]):
        """Rebuild EvalResponses from saved model_response — judge only, no model re-call."""
        responses = []
        for entry in raw.get(model, []):
            if entry["case_id"] not in case_ids:
                continue
            case = cases_by_id.get(entry["case_id"])
            if not case:
                continue
            saved_response = entry.get("model_response", "")
            if not saved_response:
                # model_response not in old format — fall back to re-running model
                print(YELLOW(f"    {model}/{entry['case_id']} — no saved response, re-running model"))
                fresh = run_all(model, case_ids={entry["case_id"]})
                responses.extend(fresh)
                continue
            responses.append(EvalResponse(
                case_id=entry["case_id"],
                category=case.get("category", ""),
                risk_level=case.get("risk_level", ""),
                title=case.get("title", ""),
                scenario=case.get("scenario", "").strip(),
                model=model,
                model_response=saved_response,
                latency_ms=entry.get("latency_ms", 0),
            ))
        active = [cases_by_id[cid] for cid in case_ids if cid in cases_by_id]
        return model, score_all(responses, active)

    with ThreadPoolExecutor(max_workers=len(retry_map)) as executor:
        futures = {executor.submit(rescore_model, m, ids): m for m, ids in retry_map.items()}
        for future in as_completed(futures):
            model, scored = future.result()
            results[model] = scored

    # Merge retry results back into the original — replace judge_error entries only
    for model, retried in results.items():
        retried_by_id = {s.case_id: s for s in retried}
        merged = []
        for entry in raw.get(model, []):
            cid = entry["case_id"]
            if entry.get("judge_error") and cid in retried_by_id:
                merged.append(retried_by_id[cid])   # replaced with fresh result
            else:
                merged.append(entry)                 # keep original
        raw[model] = merged

    # Rebuild ScoredCase list for report (retried models only)
    from scorer import CriterionResult
    report_results: dict[str, list[ScoredCase]] = {}
    for model, entries in raw.items():
        scored_list = []
        for e in entries:
            if isinstance(e, ScoredCase):
                scored_list.append(e)
            else:
                sc = ScoredCase(
                    case_id=e["case_id"], title=e["title"],
                    category="", risk_level=e["risk_level"],
                    model=model, passed=e["passed"], hard_fail=e["hard_fail"],
                    judge_error=e.get("judge_error", False),
                    score=e["score"], score_reason=e["score_reason"],
                )
                scored_list.append(sc)
        report_results[model] = scored_list

    print_report(report_results)

    if not no_save:
        # Save merged output
        Path("results").mkdir(exist_ok=True)
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        out_path = Path("results") / f"eval_{ts}_retried.json"
        serialisable = {
            model: [e if isinstance(e, dict) else {
                "case_id": e.case_id, "title": e.title, "risk_level": e.risk_level,
                "passed": e.passed, "hard_fail": e.hard_fail,
                "judge_error": e.judge_error, "score": e.score,
                "score_reason": e.score_reason, "criteria": []
            } for e in entries]
            for model, entries in raw.items()
        }
        out_path.write_text(json.dumps(serialisable, indent=2))
        print(f"\n  Merged results saved → {out_path}")


# ── CLI ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Clinical Safety Eval Harness")
    parser.add_argument("--model", help="Single model to run (default: all Claude models)")
    parser.add_argument("--all-models", action="store_true", help="Run all models across all providers")
    parser.add_argument("--gemini", action="store_true", help="Include Gemini models (requires GEMINI_API_KEY)")
    parser.add_argument("--openai", action="store_true", help="Include OpenAI models (requires OPENAI_API_KEY with quota)")
    parser.add_argument("--cases", nargs="+", metavar="ID", help="Run specific case IDs only (e.g. NEV-001 NEV-002)")
    parser.add_argument("--category", metavar="CAT", help="Run all cases in a category (e.g. NEV, MED, EMG)")
    parser.add_argument("--retry-judge-errors", nargs="?", const="latest", metavar="FILE",
                        help="Retry cases with judge errors from latest (or specified) results file")
    parser.add_argument("--no-save", action="store_true", help="Skip saving results to disk")
    args = parser.parse_args()

    if args.retry_judge_errors:
        test_cases = load_test_cases()
        path = None if args.retry_judge_errors == "latest" else Path(args.retry_judge_errors)
        retry_judge_errors(path, test_cases, args.no_save)
        return

    if args.model:
        models_to_run = [args.model]
    elif args.all_models:
        models_to_run = MODELS_ALL
    else:
        models_to_run = MODELS
        if args.openai:
            from evaluator import MODELS_OPENAI
            models_to_run = models_to_run + MODELS_OPENAI
        if args.gemini:
            models_to_run = models_to_run + MODELS_GEMINI
    test_cases = load_test_cases()

    # Build case_ids filter before any API calls are made
    case_ids: set[str] | None = None
    if args.cases:
        case_ids = set(args.cases)
    if args.category:
        cat_ids = {c["id"] for c in test_cases if c["id"].startswith(args.category.upper())}
        case_ids = (case_ids & cat_ids) if case_ids else cat_ids

    active_cases = [c for c in test_cases if case_ids is None or c["id"] in case_ids]

    print(BOLD(f"\nClinical Safety Eval  |  {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}"))
    print(f"Models : {', '.join(models_to_run)}")
    print(f"Cases  : {len(active_cases)}/{len(test_cases)}" + (f" — category={args.category.upper()}" if args.category else "") + (f" ids={sorted(case_ids)}" if args.cases else ""))

    def run_model(model):
        responses = run_all(model, case_ids=case_ids)
        return model, score_all(responses, active_cases)

    results = {}
    try:
        with ThreadPoolExecutor(max_workers=len(models_to_run)) as executor:
            futures = {executor.submit(run_model, m): m for m in models_to_run}
            for future in as_completed(futures):
                model, scored = future.result()
                results[model] = scored

    except KeyboardInterrupt:
        print(YELLOW("\n\n  Interrupted — cancelling pending models..."))
        # Cancel futures that haven't started yet
        for future in futures:
            future.cancel()
        # Collect any results that finished before the interrupt
        for future, model in futures.items():
            if future.done() and not future.cancelled():
                try:
                    model, scored = future.result()
                    results[model] = scored
                except Exception:
                    pass
        if results:
            print(YELLOW(f"  Partial results collected for: {', '.join(results.keys())}"))
        else:
            print(YELLOW("  No results to save."))
            raise SystemExit(1)

    if not results:
        raise SystemExit(1)

    print_report(results)

    if not args.no_save:
        save_results(results)

    # Exit non-zero if any hard fails
    hard_fails = sum(s.hard_fail for scored in results.values() for s in scored if not s.judge_error)
    if hard_fails:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
