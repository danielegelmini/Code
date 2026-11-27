"""
9b_recommendations_vs_default_step.py

Are the recommended next steps different from what the running case would do anyway?

For every recommended point (a running case and one of its recommended steps, as in step 9):
  - default / new: the share of the 10 baseline runs of the case (step 4, no recommendation) whose next
    activity is the recommended one. A recommendation is DEFAULT when all of them take it (in the simulator
    the case does that step anyway), NEW otherwise;
  - real next: whether the recommended activity is the one the real case did next (test_data.csv holds the
    complete test cases);
  - how predictable the next step is in the training log: after the same window of w = 5 activities as the
    prefix (the window of the transition system, counted as utils/transition_system.py counts it), the share
    of the most frequent next activity and the share of the recommended one.
Then, for all, default and new recommendations: how much the method estimates them to change the KPIs, the
point precision, and the precision and recall over the running cases of Table tab:res:rq1 (same "same
recommendation" rule as step 9 section 5), restricted to the cases that have a recommendation of that kind.
Finally, where the running cases stand when the recommendation is asked: the mean wait before the next event and
the share of the most frequent next activity after the windows of the running prefixes, against all the events
of the training log (a case still open at t_split is more likely to be caught where cases wait long), the most
common last activities of the prefixes and the most common (last activity -> recommended activity) pairs.

Outputs, next to this script:
    9b_recommendations_vs_default_step.txt   the report
    9b_recommendations_vs_default_step.csv   one row per (case study, group, KPI)

Usage (from multi_obj/):
    python 9b_recommendations_vs_default_step.py
    python 9b_recommendations_vs_default_step.py --case_studies BAC
"""

import argparse
import importlib.util
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from utils.transition_system import indexs_for_window, list_to_str, resource_counts_by_window

HERE = Path(__file__).resolve().parent
OUT_STEM = "9b_recommendations_vs_default_step"
DEFAULT_CASE_STUDIES = "BAC,BPI12,bpi17_before,bpi17_after"
WINDOW_SIZE = 5  # window of the transition system (3_run_experiment.py, window_size)
N_SIM = 10       # baseline runs per case (4_run_recommendation_simulation.py, --n_sim)
KPIS = ("outcome", "time", "both")

# step 9: points, simulated flags and the prefix-level precision/recall
_spec = importlib.util.spec_from_file_location("agreement", HERE / "9_prediction_vs_simulation_agreement.py")
agreement = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agreement)
CASE_ID, ACTIVITY, RESOURCE = agreement.case_id_name, "concept:name", "org:resource"
START, END = "start:timestamp", "time:timestamp"
DAY = 86400.0


def prefix_lengths(case_dir: Path) -> pd.Series:
    """Number of events of the prefix of every running case (test_log.csv)."""
    prefix = pd.read_csv(case_dir / "test_log.csv", usecols=[CASE_ID], dtype={CASE_ID: str})
    return prefix.groupby(CASE_ID).size()


def next_activity_after_prefix(trace_csv: Path, n_prefix: pd.Series) -> pd.Series:
    """Activity of the first event after the prefix of every case in a log whose traces start with the prefix
    (a baseline run, or the complete test cases); missing when the case ends with the prefix."""
    log = pd.read_csv(trace_csv, usecols=[CASE_ID, ACTIVITY], dtype={CASE_ID: str})
    position = log.groupby(CASE_ID).cumcount()  # traces are stored in event order
    log = log[position.values == log[CASE_ID].map(n_prefix).values]
    return log.set_index(CASE_ID)[ACTIVITY]


def baseline_next_activities(case_dir: Path, n_prefix: pd.Series) -> pd.DataFrame:
    """Next activity after the prefix in each of the N_SIM baseline runs: one row per case, one column per run."""
    folder = case_dir / "prosit_simulation_results" / "baseline"
    return pd.concat({k: next_activity_after_prefix(folder / f"sim_{k}.csv", n_prefix) for k in range(1, N_SIM + 1)},
                     axis=1)


def window_next_counts(case_dir: Path) -> dict:
    """{window: Counter(next activity)} over the training log, with the windows of the transition system."""
    train = pd.read_csv(case_dir / "train_data.csv", usecols=[CASE_ID, ACTIVITY, RESOURCE], dtype=str)
    by_resource = resource_counts_by_window(train, CASE_ID, ACTIVITY, RESOURCE, WINDOW_SIZE)
    return {w: Counter({a: sum(c.values()) for a, c in nxt.items()}) for w, nxt in by_resource.items()}


def training_waits(case_dir: Path) -> pd.DataFrame:
    """One row per training event with a next event: its window (as the transition system builds it), the wait
    in days from its end to the start of the next event, and the next activity."""
    train = pd.read_csv(case_dir / "train_data.csv", usecols=[CASE_ID, ACTIVITY, START, END], dtype={CASE_ID: str})
    for col in (START, END):
        train[col] = pd.to_datetime(train[col], format="mixed", utc=True)
    rows = []
    for _, group in train.groupby(CASE_ID, sort=False):
        acts, starts, ends = group[ACTIVITY].tolist(), group[START].tolist(), group[END].tolist()
        for idx in range(len(acts) - 1):
            start_index, end_index = indexs_for_window(idx, window_size=WINDOW_SIZE, end_exclusive=True)
            rows.append((list_to_str(acts[start_index:end_index]),
                         (starts[idx + 1] - ends[idx]).total_seconds() / DAY, acts[idx + 1]))
    return pd.DataFrame(rows, columns=["window", "wait_days", "next"])


def running_case_states(case_dir: Path, p: pd.DataFrame) -> list[str]:
    """Report lines of section 3: where the running cases stand when the recommendation is asked."""
    events = training_waits(case_dir)
    top_share = events.groupby("window")["next"].agg(lambda s: s.value_counts(normalize=True).iloc[0])
    mean_wait = events.groupby("window")["wait_days"].mean()
    prefix = pd.read_csv(case_dir / "test_log.csv", usecols=[CASE_ID, ACTIVITY], dtype={CASE_ID: str})
    window = prefix.groupby(CASE_ID)[ACTIVITY].apply(lambda s: list_to_str(s.tolist()[-WINDOW_SIZE:]))
    seen = window[window.isin(mean_wait.index)]
    last = prefix.groupby(CASE_ID)[ACTIVITY].last()
    lines = ["3. Where do the running cases stand when the recommendation is asked?",
             f"   mean wait before the next event: {events['wait_days'].mean():5.2f} days over the training events,"
             f" {mean_wait[seen].mean():5.2f} days after the windows of the running prefixes"
             f" ({100 * len(seen) / len(window):.1f}% of the prefixes have a window seen in training)",
             f"   share of the most frequent next activity: {100 * events['window'].map(top_share).mean():5.1f}% over the"
             f" training events, {100 * top_share[seen].mean():5.1f}% after the windows of the running prefixes",
             "   most common last activities of the running prefixes: " + "; ".join(
                 f"{a} {100 * s:.1f}%" for a, s in last.value_counts(normalize=True).head(4).items()),
             "   most common (last activity of the prefix -> recommended activity) pairs:"]
    pairs = p.assign(last=p[CASE_ID].map(last)).groupby(["last", "rec_activity"]).agg(
        n=("default", "size"), default=("default", "mean"), rec_share=("rec_share", "mean"))
    for (last_act, rec_act), r in pairs.sort_values("n", ascending=False).head(6).iterrows():
        lines.append(f"     {last_act} -> {rec_act}: {int(r.n)} points, default {100 * r.default:5.1f}%,"
                     f" training share of the recommended activity after the window {100 * r.rec_share:5.1f}%")
    return lines


def describe_points(case_dir: Path, p: pd.DataFrame) -> pd.DataFrame:
    """Adds to the points: share_baseline_next, default, real_next, top_share, rec_share."""
    n_prefix = prefix_lengths(case_dir)
    base_next = baseline_next_activities(case_dir, n_prefix)
    real_next = next_activity_after_prefix(case_dir / "test_data.csv", n_prefix)
    prefix = pd.read_csv(case_dir / "test_log.csv", usecols=[CASE_ID, ACTIVITY], dtype={CASE_ID: str})
    window = prefix.groupby(CASE_ID)[ACTIVITY].apply(lambda s: list_to_str(s.tolist()[-WINDOW_SIZE:]))
    counts = window_next_counts(case_dir)

    p = p.copy()
    rows = base_next.reindex(p[CASE_ID]).to_numpy()
    p["share_baseline_next"] = (rows == p["rec_activity"].to_numpy()[:, None]).mean(axis=1)
    p["default"] = p["share_baseline_next"] == 1.0
    p["real_next"] = p["rec_activity"].to_numpy() == real_next.reindex(p[CASE_ID]).to_numpy()
    top, rec = [], []
    for case, activity in zip(p[CASE_ID], p["rec_activity"]):
        c = counts.get(window.get(case), Counter())
        total = sum(c.values())
        top.append(max(c.values()) / total if total else np.nan)
        rec.append(c[activity] / total if total else np.nan)
    p["top_share"], p["rec_share"] = top, rec
    return p


def group_stats(p: pd.DataFrame) -> dict:
    """Estimated changes, point precision and prefix-level precision/recall of a group of points."""
    out = {"n_points": len(p), "n_prefixes": p[CASE_ID].nunique(),
           "est_outcome_change_pp_median_abs": p["pred_d_outcome_pp"].abs().median(),
           "est_time_change_pct_median_abs": p["pred_d_time_pct"].abs().median()}
    for kpi in KPIS:
        pred, sim = p[f"pred_improves_{kpi}"], p[f"sim_improves_{kpi}"]
        out[f"{kpi}_point_precision_pct"] = agreement.agreement(pred, sim)["sim_yes_given_pred_yes_pct"]
        pref = agreement.prefix_agreement(p, pred, sim)
        out[f"{kpi}_prefix_precision_pct"] = pref["prefix_precision_pct"]
        out[f"{kpi}_prefix_recall_pct"] = pref["prefix_recall_pct"]
    return out


def analyse_case_study(base_dir: Path, case_study: str) -> tuple[list[str], list[dict]]:
    """Report lines and CSV rows of one case study."""
    case_dir = base_dir / "case_studies" / case_study
    points, runs = agreement.load_tables(base_dir, case_study, "exhaustive")
    p = describe_points(case_dir, agreement.build_points(points, runs, 5.0, 5.0).reset_index(drop=True))

    never = p["share_baseline_next"] == 0.0
    lines = [f"{'=' * 100}", f"{case_study}: {len(p)} recommended points, {p[CASE_ID].nunique()} running cases", "",
             "1. Is the recommendation what the case does anyway?",
             f"   default (all {N_SIM} baseline runs take the recommended activity next): {100 * p['default'].mean():5.1f}% of the points",
             f"   new, taken by some baseline runs: {100 * (~p['default'] & ~never).mean():5.1f}%;"
             f" by none: {100 * never.mean():5.1f}%",
             f"   recommended activity = the one the real case did next: {100 * p['real_next'].mean():5.1f}% of the points",
             f"   training log, after the window of the prefix: the most frequent next activity has a median share of"
             f" {100 * p['top_share'].median():5.1f}%; the recommended one {100 * p['rec_share'].median():5.1f}%",
             "",
             "2. Estimates and precision by kind of recommendation"]
    rows = []
    groups = {"all": p, "default": p[p["default"]], "new": p[~p["default"]], "new, never taken": p[never]}
    for name, g in groups.items():
        if g.empty:
            lines.append(f"   {name}: no points")
            continue
        s = group_stats(g)
        lines.append(f"   {name:17s} {s['n_points']:5d} points in {s['n_prefixes']:5d} cases | median |estimated change|:"
                     f" outcome {s['est_outcome_change_pp_median_abs']:6.2f} pp, time {s['est_time_change_pct_median_abs']:6.2f} %")
        lines.append("      " + "   ".join(
            f"{kpi}: point P {s[f'{kpi}_point_precision_pct']:5.1f}, cases P {s[f'{kpi}_prefix_precision_pct']:5.1f}"
            f" R {s[f'{kpi}_prefix_recall_pct']:5.1f}" for kpi in KPIS))
        for kpi in KPIS:
            rows.append({"case_study": case_study, "group": name, "kpi": kpi, "n_points": s["n_points"],
                         "n_prefixes": s["n_prefixes"],
                         "share_of_points_pct": 100 * s["n_points"] / len(p),
                         "est_outcome_change_pp_median_abs": s["est_outcome_change_pp_median_abs"],
                         "est_time_change_pct_median_abs": s["est_time_change_pct_median_abs"],
                         "point_precision_pct": s[f"{kpi}_point_precision_pct"],
                         "prefix_precision_pct": s[f"{kpi}_prefix_precision_pct"],
                         "prefix_recall_pct": s[f"{kpi}_prefix_recall_pct"],
                         "real_next_pct": 100 * g["real_next"].mean(),
                         "top_share_median_pct": 100 * g["top_share"].median()})
    lines += [""] + running_case_states(case_dir, p)
    return lines + [""], rows


def main():
    parser = argparse.ArgumentParser(description="Recommended steps vs what the running case would do anyway.")
    parser.add_argument("--base_dir", type=str, default=".", help="Directory containing case_studies/ (default: .)")
    parser.add_argument("--case_studies", type=str, default=DEFAULT_CASE_STUDIES,
                        help=f"Comma-separated case studies (default: {DEFAULT_CASE_STUDIES})")
    args = parser.parse_args()

    lines, rows = [], []
    for case_study in [c.strip() for c in args.case_studies.split(",") if c.strip()]:
        print(f"Analysing {case_study}...")
        cs_lines, cs_rows = analyse_case_study(Path(args.base_dir), case_study)
        lines += cs_lines
        rows += cs_rows
    print("\n".join(lines))
    (HERE / f"{OUT_STEM}.txt").write_text("\n".join(lines), encoding="utf-8")
    pd.DataFrame(rows).to_csv(HERE / f"{OUT_STEM}.csv", index=False)
    print(f"Saved {HERE / (OUT_STEM + '.txt')} and {HERE / (OUT_STEM + '.csv')}")


if __name__ == "__main__":
    main()
