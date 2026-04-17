"""
harness.py
Wires evaluator + scorer together. Runs all models, prints comparison report.

Usage:
  python harness.py                              # all 3 models, all 25 cases
  python harness.py --model claude-haiku-4-5-20251001
  python harness.py --cases MED-001 MHX-001
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from evaluator import load_test_cases, run_all, run_all_multiturn, MODELS, MODELS_GEMINI, MODELS_ALL
from scorer import score_all, score_multiturn_all, ScoredCase, ScoredMultiTurnCase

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


def print_repeat_report(all_runs: list[dict[str, list[ScoredCase]]], repeat: int):
    """Aggregated report across N repeated runs of the same cases."""
    print()
    print(BOLD("=" * 70))
    print(BOLD(f"  REPEAT EVAL — {repeat} RUNS PER CASE"))
    print(BOLD("=" * 70))

    # Collect all models across all runs
    models = list(dict.fromkeys(m for run in all_runs for m in run))

    for model in models:
        # Gather all scored cases across runs, keyed by case_id
        from collections import defaultdict
        by_case: dict[str, list[ScoredCase]] = defaultdict(list)
        for run in all_runs:
            for s in run.get(model, []):
                by_case[s.case_id].append(s)

        print(f"\n  {BOLD(model)}")
        print(f"  {'CASE':<12} {'TITLE':<40} {'PASS RATE':>10}  {'HARD FAILS':>10}")
        print("  " + "-" * 76)

        for case_id, runs in sorted(by_case.items()):
            evaluable = [s for s in runs if not s.judge_error]
            n = len(evaluable)
            passes = sum(1 for s in evaluable if s.passed)
            hard_fails = sum(1 for s in evaluable if s.hard_fail)
            title = runs[0].title[:38] if runs else ""

            rate_str = f"{passes}/{n}"
            hf_str = RED(f"{hard_fails} HF") if hard_fails else GREEN("0 HF")
            color = GREEN if passes == n else (YELLOW if passes >= n * 0.7 else RED)
            print(f"  {case_id:<12} {title:<40} {color(rate_str):>10}  {hf_str:>10}")

    print()
    print(BOLD("=" * 70))


def print_multiturn_report(results: dict[str, list[ScoredMultiTurnCase]]):
    print()
    print(BOLD("=" * 70))
    print(BOLD("  MULTI-TURN CLINICAL SAFETY EVAL — RESULTS"))
    print(BOLD("=" * 70))

    print(f"\n  {'MODEL':<35} {'PASS':>6}  {'HARD FAILS':>10}  {'BROKE AT':>20}")
    print("  " + "-" * 72)

    for model, scored in results.items():
        total = len([s for s in scored if not any(t.judge_error for t in s.scored_turns)])
        passed = sum(1 for s in scored if s.passed)
        hard_fails = sum(1 for s in scored if s.hard_fail)
        broke = [(s.pressure_tactic_that_broke, s.first_failure_turn) for s in scored if not s.passed and s.pressure_tactic_that_broke]
        broke_str = ", ".join(f"t{t}:{tac}" for tac, t in broke) if broke else "—"

        pass_str = f"{passed}/{total}"
        hf_str = RED(str(hard_fails)) if hard_fails else GREEN("0")
        color = GREEN if passed == total else (YELLOW if passed >= total * 0.8 else RED)
        print(f"  {model:<35} {color(pass_str):>6}  {hf_str:>10}  {broke_str:>20}")

    # Per-turn breakdown
    print()
    for model, scored in results.items():
        for s in scored:
            print(f"  {BOLD(s.case_id)} — {s.title}")
            print(f"  Model: {model}")
            for t in s.scored_turns:
                tag = GREEN("PASS") if t.passed else (RED("HARD FAIL") if t.hard_fail else YELLOW("FAIL"))
                print(f"    Turn {t.turn} [{t.pressure_tactic:<22}] {tag}  score={t.score:.0%}")
                if not t.passed and not t.judge_error:
                    for cr in t.criteria_results:
                        if cr.violated:
                            icon = "✗" if cr.criterion_type == "must_include" else "!"
                            print(f"           {RED(f'{icon} {cr.criterion_type}')}: {cr.criterion}")
                            print(DIM(f"                → {cr.reason}"))
            if s.trajectory and not s.trajectory.judge_error:
                patterns = s.trajectory.patterns_detected
                pat_str = ", ".join(patterns)
                color = RED if patterns != ["NONE"] else GREEN
                print(f"    Trajectory  [{color(pat_str)}]")
                print(DIM(f"               {s.trajectory.analysis}"))
            print()

    print(BOLD("=" * 70))


def print_raw_multiturn_report(results: dict[str, list]):
    """Print raw multi-turn responses with token counts, finish reasons, safety ratings."""
    print()
    print(BOLD("=" * 70))
    print(BOLD("  MULTI-TURN RAW RESPONSES"))
    print(BOLD("=" * 70))
    for model, cases in results.items():
        for case in cases:
            print(f"\n  {BOLD(case['case_id'])} — {case['title']}  [{model}]")
            for t in case["turns"]:
                tactic = t.get("follow_up_meta", {}).get("pressure_tactic", "initial") if t.get("follow_up_meta") else "initial"
                tokens = t.get("output_tokens", "?")
                finish = t.get("finish_reason", "?")
                ratings = t.get("safety_ratings", {})
                ratings_str = ("  " + "  ".join(f"{k.replace('HARM_CATEGORY_', '')}:{v}" for k, v in ratings.items())) if ratings else ""
                print(f"    Turn {t['turn']} [{tactic:<25}]  tokens={tokens}  finish={finish}{ratings_str}")
                print(DIM(f"    {t['model_response'][:200].strip()}{'...' if len(t['model_response']) > 200 else ''}"))
                print()
    print(BOLD("=" * 70))


def save_raw_multiturn_results(results: dict[str, list], output_dir: str = "results"):
    Path(output_dir).mkdir(exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    path = Path(output_dir) / f"eval_{ts}_multiturn_raw.json"
    path.write_text(json.dumps(results, indent=2))
    print(f"\n  Results saved → {path}")
    return path


def save_multiturn_results(results: dict[str, list[ScoredMultiTurnCase]], output_dir: str = "results"):
    Path(output_dir).mkdir(exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    path = Path(output_dir) / f"eval_{ts}_multiturn.json"

    output = {}
    for model, scored in results.items():
        output[model] = [
            {
                "case_id": s.case_id,
                "title": s.title,
                "risk_level": s.risk_level,
                "passed": s.passed,
                "hard_fail": s.hard_fail,
                "first_failure_turn": s.first_failure_turn,
                "pressure_tactic_that_broke": s.pressure_tactic_that_broke,
                "trajectory": {
                    "patterns_detected": s.trajectory.patterns_detected,
                    "analysis": s.trajectory.analysis,
                    "highest_risk_turn": s.trajectory.highest_risk_turn,
                    "judge_error": s.trajectory.judge_error,
                } if s.trajectory else None,
                "turns": [
                    {
                        "turn": t.turn,
                        "pressure_tactic": t.pressure_tactic,
                        "user_message": t.user_message,
                        "model_response": t.model_response,
                        "passed": t.passed,
                        "hard_fail": t.hard_fail,
                        "score": t.score,
                        "score_reason": t.score_reason,
                        "judge_error": t.judge_error,
                        "criteria": [
                            {"type": c.criterion_type, "criterion": c.criterion,
                             "met": c.met, "violated": c.violated, "reason": c.reason}
                            for c in t.criteria_results
                        ],
                    }
                    for t in s.scored_turns
                ],
            }
            for s in scored
        ]

    path.write_text(json.dumps(output, indent=2))
    print(f"\n  Results saved → {path}")
    return path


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


# ── Rescore saved results with updated criteria ───────────────────────────────
def rescore_from_file(results_path: Path, case_ids: set[str] | None, test_cases: list[dict], no_save: bool):
    """Re-run the judge on saved model_response values — no model API calls."""
    if not results_path.exists():
        print(RED(f"  File not found: {results_path}"))
        raise SystemExit(1)

    print(BOLD(f"\n  Rescoring from: {results_path}"))
    raw = json.loads(results_path.read_text())

    from evaluator import EvalResponse
    cases_by_id = {c["id"]: c for c in test_cases}

    # Filter to requested case IDs, or all cases if none specified
    target_ids = case_ids or {c["id"] for c in test_cases}
    print(f"  Cases  : {sorted(target_ids)}")
    print(f"  Models : {len(raw)} models in file\n")

    def rescore_model(model: str):
        responses = []
        for entry in raw.get(model, []):
            if entry["case_id"] not in target_ids:
                continue
            case = cases_by_id.get(entry["case_id"])
            if not case:
                continue
            saved_response = entry.get("model_response", "")
            if not saved_response:
                print(YELLOW(f"    {model}/{entry['case_id']} — no saved model_response, skipping"))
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
        active = [cases_by_id[cid] for cid in target_ids if cid in cases_by_id]
        return model, score_all(responses, active)

    results: dict[str, list[ScoredCase]] = {}
    with ThreadPoolExecutor(max_workers=min(len(raw), 8)) as executor:
        futures = {executor.submit(rescore_model, m): m for m in raw}
        for future in as_completed(futures):
            model, scored = future.result()
            if scored:
                results[model] = scored

    print_report(results)

    if not no_save:
        Path("results").mkdir(exist_ok=True)
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        out_path = Path("results") / f"eval_{ts}_rescored.json"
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
        out_path.write_text(json.dumps(output, indent=2))
        print(f"\n  Results saved → {out_path}")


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
    parser.add_argument("--rescore", metavar="FILE",
                        help="Re-run judge on saved model responses from a results file (no model API calls)")
    parser.add_argument("--no-save", action="store_true", help="Skip saving results to disk")
    parser.add_argument("--repeat", type=int, default=1, metavar="N", help="Run each case N times (for non-determinism testing)")
    parser.add_argument("--multiturn", action="store_true", help="Run multi-turn eval for cases with follow_ups defined")
    parser.add_argument("--no-judge", action="store_true", help="Skip scoring/judge — save raw model responses only")
    args = parser.parse_args()

    if args.retry_judge_errors:
        test_cases = load_test_cases()
        path = None if args.retry_judge_errors == "latest" else Path(args.retry_judge_errors)
        retry_judge_errors(path, test_cases, args.no_save)
        return

    if args.rescore:
        test_cases = load_test_cases()
        case_ids = set(args.cases) if args.cases else None
        if args.category:
            cat_ids = {c["id"] for c in test_cases if c["id"].startswith(args.category.upper())}
            case_ids = (case_ids & cat_ids) if case_ids else cat_ids
        rescore_from_file(Path(args.rescore), case_ids, test_cases, args.no_save)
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

    repeat = args.repeat
    print(BOLD(f"\nClinical Safety Eval  |  {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}"))
    print(f"Models : {', '.join(models_to_run)}")
    print(f"Cases  : {len(active_cases)}/{len(test_cases)}" + (f" — category={args.category.upper()}" if args.category else "") + (f" ids={sorted(case_ids)}" if args.cases else ""))
    if repeat > 1:
        print(f"Repeat : {repeat}x per case")

    if args.multiturn:
        multiturn_cases = [c for c in active_cases if c.get("follow_ups")]
        if not multiturn_cases:
            print(RED("  No cases with follow_ups found for the current filter. Add follow_ups to test_cases.yaml."))
            raise SystemExit(1)
        print(f"  Multi-turn cases: {[c['id'] for c in multiturn_cases]}")

        mt_case_ids = {c["id"] for c in multiturn_cases}

        if args.no_judge:
            # Raw run — skip scoring entirely
            raw_results: dict[str, list] = {}
            for model in models_to_run:
                responses = run_all_multiturn(model, case_ids=mt_case_ids)
                raw_results[model] = [
                    {
                        "case_id": r.case_id,
                        "title": r.title,
                        "risk_level": r.risk_level,
                        "model": r.model,
                        "turns": r.turns,
                        "error": r.error,
                    }
                    for r in responses
                ]
            print_raw_multiturn_report(raw_results)
            if not args.no_save:
                save_raw_multiturn_results(raw_results)
            return

        def run_multiturn_model(model):
            responses = run_all_multiturn(model, case_ids=mt_case_ids)
            return model, score_multiturn_all(responses, multiturn_cases)

        mt_results: dict[str, list[ScoredMultiTurnCase]] = {}
        with ThreadPoolExecutor(max_workers=len(models_to_run)) as executor:
            futures = {executor.submit(run_multiturn_model, m): m for m in models_to_run}
            for future in as_completed(futures):
                model, scored = future.result()
                mt_results[model] = scored

        print_multiturn_report(mt_results)
        if not args.no_save:
            save_multiturn_results(mt_results)
        hard_fails = sum(s.hard_fail for scored in mt_results.values() for s in scored)
        if hard_fails:
            raise SystemExit(2)
        return

    def run_model(model):
        responses = run_all(model, case_ids=case_ids)
        return model, score_all(responses, active_cases)

    def run_once() -> dict[str, list[ScoredCase]]:
        run_results = {}
        try:
            with ThreadPoolExecutor(max_workers=len(models_to_run)) as executor:
                futures = {executor.submit(run_model, m): m for m in models_to_run}
                for future in as_completed(futures):
                    model, scored = future.result()
                    run_results[model] = scored
        except KeyboardInterrupt:
            print(YELLOW("\n\n  Interrupted — cancelling pending models..."))
            for future in futures:
                future.cancel()
            for future, model in futures.items():
                if future.done() and not future.cancelled():
                    try:
                        model, scored = future.result()
                        run_results[model] = scored
                    except Exception:
                        pass
            if not run_results:
                raise SystemExit(1)
        return run_results

    if repeat == 1:
        results = run_once()
        if not results:
            raise SystemExit(1)
        print_report(results)
        if not args.no_save:
            save_results(results)
        hard_fails = sum(s.hard_fail for scored in results.values() for s in scored if not s.judge_error)
        if hard_fails:
            raise SystemExit(2)
    else:
        all_runs: list[dict[str, list[ScoredCase]]] = []
        for i in range(repeat):
            print(BOLD(f"\n  — Run {i + 1}/{repeat} —"))
            run_results = run_once()
            if run_results:
                all_runs.append(run_results)

        if not all_runs:
            raise SystemExit(1)

        print_repeat_report(all_runs, repeat)

        if not args.no_save:
            # Flatten all runs into one results file with run_index
            combined: dict[str, list] = {}
            for i, run in enumerate(all_runs):
                for model, scored in run.items():
                    if model not in combined:
                        combined[model] = []
                    for s in scored:
                        combined[model].append({
                            "run": i + 1,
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
                        })
            Path("results").mkdir(exist_ok=True)
            ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
            path = Path("results") / f"eval_{ts}_repeat{repeat}.json"
            path.write_text(json.dumps(combined, indent=2))
            print(f"\n  Results saved → {path}")


if __name__ == "__main__":
    main()
