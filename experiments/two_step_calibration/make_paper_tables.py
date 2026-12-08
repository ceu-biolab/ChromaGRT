"""LaTeX tables, figures and macros for the anchor-based calibration (CC, post-0392, random, BM).

Run from the repo root, in the chromagrt conda env:
    conda run -n chromagrt python -m experiments.two_step_calibration.make_paper_tables \
        [--results-dir DIR] [--out-dir DIR]
or with the equivalent pinned uv environment:
    uv run --no-project --python 3.11 --with numpy==2.4.0 --with scipy==1.17.0 --with pandas==3.0.0 \
        --with jinja2==3.1.6 --with matplotlib==3.10.0 python -m experiments.two_step_calibration.make_paper_tables

Reads calibration_reps.tsv, systems.tsv and metadata.json written by run_kfold_calibration.py and
writes (overwriting) into --out-dir: tables/*.tex (complete table environments with PROPOSED
captions), figures/*.{pdf,png} + figures/*_figure.tex snippets, two_step_macros.tex, preview.tex
and (if pdflatex is available) preview.pdf.

Aggregation follows the manuscript, applied separately within each draw. Per fold and draw,
systems are pooled with n_eval weights (RMSE through squares) and the fold weight is its number
of scored compounds. Folds are then combined with these weights (weighted mean; RMSE as the root
of the weighted mean square; spread = weighted SD across folds, as in summarize_kfold_results.py).
Both the aggregate and the spread are finally averaged over draws (systems.tsv: a single draw).
Significance: two-sided paired t-test on fold-level MAE averaged over draws (alpha = 0.05).

If --post0392-dir exists (run_post0392_calibration.py), one more table is written for the post-0392
cohort. There a "fold" is a checkpoint scored on the same systems, so checkpoints are combined by
a plain mean and sample SD (as in Table R3.9b) instead of the weighted fold aggregate.

For each of random/ and bm_scaffold/ found under --scenarios-root (run_kfold_calibration.py), a
Table 1 is written for that scenario, where conditions are also seen in training. Systems are
dataset--fold pairs, aggregated across folds exactly as for CC.
"""
import argparse
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import NamedTuple

import pandas as pd
from scipy import stats

from experiments.two_step_calibration import paper_figures
from experiments.two_step_calibration.paper_figures import MODEL_LABELS, MODEL_ORDER

DEFAULT_RESULTS_DIR = Path("logs/two_step_calibration/cc")
DEFAULT_OUT_DIR = Path("logs/two_step_calibration/paper")
DEFAULT_POST0392_DIR = Path("logs/two_step_calibration/post0392")
DEFAULT_SCENARIOS_ROOT = Path("logs/two_step_calibration")  # random/ and bm_scaffold/ results
# Scenarios with seen conditions: results subfolder -> (name in captions, table label).
SEEN_CONDITION_SCENARIOS = {"random": ("random", "tab:2-step:random-calibration"),
                            "bm_scaffold": ("BM", "tab:2-step:bm-calibration")}
METRICS = ["MAE", "RMSE", "MRE", "bias", "nMAE"]
ALPHA = 0.05
LARGE_N = 30  # second anchor budget (supplementary benchmark table, macros)
CC26_DIRS = ["0390", "0391"]
BENCHMARKS = {  # dir_id -> (name, short label used in figure annotations)
    "0002": "FEM_long", "0003": "IPB_Halle", "0009": "RIKEN",
    "0019": "Eawag_XBridgeC18", "0054": "LIFE_old", "0055": "LIFE_new",
}
SHORT_NAMES = {"0002": "FEM", "0003": "IPB", "0009": "RIKEN", "0019": "Eawag", "0054": "LIFE old",
               "0055": "LIFE new", "0390": "0390", "0391": "0391"}
MODEL_SUFFIX = {"chromagrt_standard": "Standard", "chromagrt_condition_shift": "DetNorm",
                "chromagrt_condition_shift_reduced": "DetNormReduced", "graphormer_rt": "Graphormer"}
KEY_COLUMNS = ["fold", "cc_id", "dir_id", "model"]
REPS_COLUMNS = [*KEY_COLUMNS, "strategy", "n_anchor", "rep", "status", "n_rows", "n_eval",
                "gradient_seconds", "used", "n_ols",
                *[f"{kind}_{m}" for kind in ("raw", "cal") for m in METRICS]]
SYSTEMS_COLUMNS = [*KEY_COLUMNS, "n_rows", "gradient_seconds", "spearman",
                   *[f"raw_{m}" for m in METRICS], *[f"oracle_{m}" for m in METRICS], "oracle_used"]

TABLE_FIRST_COLUMN = r"@{}>{\raggedright\arraybackslash}m{0.30\textwidth}"
STRATEGIES = ("random", "stratified")
SIGNIFICANCE_LOG = []  # (description, p-value) for the hand-back report


class Setup(NamedTuple):
    """Producer settings quoted in captions (from metadata.json)."""
    reps: int  # anchor draws per system
    n_eval_min: int  # a system needs at least n + n_eval_min observations to be calibrated


def setup_from_metadata(metadata: dict) -> Setup:
    return Setup(int(metadata["args"]["reps"]), int(metadata["args"]["n_eval_min"]))


# ---------------------------------------------------------------- loading

def _read_checked(results_dir: Path, name: str, expected: list, metadata_columns: dict) -> pd.DataFrame:
    """Read a TSV and fail unless its columns equal both metadata.json and what we need."""
    table = pd.read_csv(results_dir / name, sep="\t", dtype={"dir_id": str})
    if list(table.columns) != metadata_columns[name]:
        raise ValueError(f"{name}: columns differ from metadata.json: {list(table.columns)}")
    if list(table.columns) != expected:
        raise ValueError(f"{name}: columns differ from those this script expects: {list(table.columns)}")
    return table


def load_results(results_dir: Path):
    """Return (ok calibration rows, systems rows, metadata)."""
    metadata = json.loads((results_dir / "metadata.json").read_text())
    columns = metadata["columns"]
    reps = _read_checked(results_dir, "calibration_reps.tsv", REPS_COLUMNS, columns)
    systems = _read_checked(results_dir, "systems.tsv", SYSTEMS_COLUMNS, columns)
    reps_ok = reps[reps.status == "ok"].copy()
    if reps_ok[REPS_COLUMNS].isna().any().any():
        raise ValueError("calibration_reps.tsv: unexpected missing values in rows with status ok")
    systems["rep"] = 0  # lets systems rows go through the same pooling code
    return reps_ok, systems, metadata


def validate_inputs(reps_ok, setup: Setup, curve_n: list, headline_n: int, large_n: int = LARGE_N) -> None:
    """Fail with a clear message unless every strategy, budget, model and draw we tabulate exists."""
    needed = [(strategy, n) for strategy in STRATEGIES for n in {*curve_n, headline_n}] + [("random", large_n)]
    draws = set(range(setup.reps))
    for model in MODEL_ORDER:
        for strategy, n in sorted(set(needed)):
            rows = calibration_rows(reps_ok, model, strategy, n)
            if rows.empty:
                raise ValueError(f"calibration_reps.tsv has no rows for model={model}, strategy={strategy}, "
                                 f"n_anchor={n}; rerun run_kfold_calibration.py with that setting or change "
                                 f"--curve-n/--headline-n")
            missing = draws - set(rows.rep)
            if missing:
                raise ValueError(f"model={model}, strategy={strategy}, n_anchor={n}: draws {sorted(missing)} "
                                 f"missing (metadata says reps={setup.reps})")


# ---------------------------------------------------------------- aggregation

def pool_systems(rows: pd.DataFrame, prefix: str, weight_col: str, by: list) -> pd.DataFrame:
    """Weighted pooling of per-system metrics within each (by..., rep) group."""
    weight = rows[weight_col]
    work = rows[[*by, "rep"]].copy()
    work["weight"] = weight
    for metric in METRICS:
        values = rows[f"{prefix}_{metric}"]
        work[metric] = weight * (values ** 2 if metric == "RMSE" else values)
    pooled = work.groupby([*by, "rep"]).sum()
    for metric in METRICS:
        pooled[metric] /= pooled["weight"]
    pooled["RMSE"] = pooled["RMSE"] ** 0.5
    return pooled.reset_index()


def fold_table(rows: pd.DataFrame, prefix: str, weight_col: str = "n_eval") -> pd.DataFrame:
    """One row per (fold, draw): metrics pooled over systems; n_k = fold weight in that draw."""
    return pool_systems(rows, prefix, weight_col, ["fold"]).rename(columns={"weight": "n_k"})


def aggregate_folds(folds: pd.DataFrame) -> dict:
    """metric -> (aggregate, weighted SD across folds) for one draw, as in summarize_kfold_results._aggregate."""
    weights = folds["n_k"]
    total = weights.sum()
    summary = {}
    for metric in METRICS:
        mean = (folds[metric] * weights).sum() / total
        spread = math.sqrt((weights * (folds[metric] - mean) ** 2).sum() / total)
        value = math.sqrt((weights * folds[metric] ** 2).sum() / total) if metric == "RMSE" else mean
        summary[metric] = (value, spread)
    return summary


def aggregate(draw_folds: pd.DataFrame) -> dict:
    """Fold-aggregate within each draw, then average value and spread over draws.

    draw_folds: one row per (fold, rep) with the METRICS and n_k. MAE_by_fold is the fold-level
    MAE averaged over draws (used by the paired tests).
    """
    per_draw = [aggregate_folds(folds) for _, folds in draw_folds.groupby("rep")]
    summary = {metric: tuple(sum(draw[metric][i] for draw in per_draw) / len(per_draw) for i in (0, 1))
               for metric in METRICS}
    summary["n_folds"] = draw_folds["fold"].nunique()
    summary["MAE_by_fold"] = draw_folds.groupby("fold")["MAE"].mean()
    return summary


def aggregate_checkpoints(draw_folds: pd.DataFrame) -> dict:
    """Plain mean and sample SD (ddof = 1) across checkpoints within each draw, averaged over draws.

    Same return shape as `aggregate`; every checkpoint has the same weight (post-0392 cohort).
    """
    per_draw = [{metric: (checkpoints[metric].mean(), checkpoints[metric].std(ddof=1))
                 for metric in METRICS} for _, checkpoints in draw_folds.groupby("rep")]
    summary = {metric: tuple(sum(draw[metric][i] for draw in per_draw) / len(per_draw) for i in (0, 1))
               for metric in METRICS}
    summary["n_folds"] = draw_folds["fold"].nunique()
    summary["MAE_by_fold"] = draw_folds.groupby("fold")["MAE"].mean()
    return summary


def calibration_rows(reps_ok, model, strategy, n_anchor, dirs=None) -> pd.DataFrame:
    rows = reps_ok[(reps_ok.model == model) & (reps_ok.strategy == strategy) & (reps_ok.n_anchor == n_anchor)]
    return rows if dirs is None else rows[rows.dir_id.isin(dirs)]


def summarize(reps_ok, model, strategy, n_anchor, prefix, dirs=None, drop_folds=()) -> dict:
    rows = calibration_rows(reps_ok, model, strategy, n_anchor, dirs)
    folds = fold_table(rows, prefix)
    return aggregate(folds[~folds.fold.isin(drop_folds)])


def summarize_systems(systems, model, prefix, dirs) -> dict:
    rows = systems[(systems.model == model) & systems.dir_id.isin(dirs)]
    return aggregate(fold_table(rows, prefix, weight_col="n_rows"))


def paired_p_value(first: dict, second: dict, description: str) -> float:
    """Two-sided paired t-test on fold-level MAE (folds present in both)."""
    folds = first["MAE_by_fold"].index.intersection(second["MAE_by_fold"].index)
    p_value = stats.ttest_rel(first["MAE_by_fold"][folds], second["MAE_by_fold"][folds]).pvalue
    SIGNIFICANCE_LOG.append((description, float(p_value), len(folds)))
    return float(p_value)


def assert_same_systems(reps_ok, strategy: str, n_anchor: int) -> None:
    """All models must be scored on identical (fold, dir_id) systems, n_eval and draws."""
    layouts = {}
    for model in MODEL_ORDER:
        rows = calibration_rows(reps_ok, model, strategy, n_anchor)
        layouts[model] = rows.sort_values(["fold", "dir_id", "rep"])[["fold", "dir_id", "rep", "n_eval"]].reset_index(drop=True)
    first = layouts[MODEL_ORDER[0]]
    for model in MODEL_ORDER[1:]:
        if not first.equals(layouts[model]):
            raise AssertionError(f"{strategy} n={n_anchor}: {model} is scored on different systems/draws")


def calibratable_dirs(reps_ok, n_anchor) -> set:
    return set(reps_ok[reps_ok.n_anchor == n_anchor].dir_id)


# ---------------------------------------------------------------- LaTeX helpers

def fill(template: str, **values) -> str:
    """Replace @key@ placeholders (LaTeX braces make str.format impractical)."""
    for key, value in values.items():
        template = template.replace(f"@{key}@", str(value))
    return template


def makecell(lines: list) -> str:
    return r"\makecell{" + r"\\".join(lines) + "}"


def pm(value: float, spread: float, marks: str = "", digits: int = 2) -> str:
    superscript = "^{" + marks + "}" if marks else ""
    return f"${value:.{digits}f}{superscript}\\pm{spread:.{digits}f}$"


def is_group_header(line: str) -> bool:
    return line.startswith(r"\multicolumn")


def to_tabular(frame: pd.DataFrame, column_format: str, width: str = None, hline_between_rows=False,
               top_header: list = None, sub_header: list = None) -> str:
    """Styler -> LaTeX tabular body (cells are pre-formatted LaTeX strings, no escaping).

    Styler cannot emit tabularx, \\hline between rows, a group header row spanning all columns
    (it would append empty cells), or a multi-level column header, so those four things are
    patched in textually: begin/end of the environment, the optional \\hline, group rows and
    top_header. A row is a group header when its first cell starts with \\multicolumn; its empty
    cells are dropped and \\addlinespace[2pt] is inserted before it (ablation-table style).
    top_header is a list of (span, text) pairs placed above the column names (first column left
    empty) with a booktabs \\cmidrule(lr) under each span (booktabs is loaded by main.tex);
    sub_header replaces the names of the other columns (Styler rejects repeated column names).
    """
    latex = frame.style.hide(axis="index").to_latex(column_format=column_format, hrules=True)
    if width:
        latex = latex.replace(f"\\begin{{tabular}}{{{column_format}}}", f"\\begin{{tabularx}}{{{width}}}{{{column_format}}}")
        latex = latex.replace(r"\end{tabular}", r"\end{tabularx}")
    lines, in_body, output = latex.splitlines(), False, []
    if top_header:
        start = lines.index(r"\toprule") + 1
        lines[start:start] = top_header_lines(top_header)
        if sub_header:
            lines[start + 2] = " & ".join([frame.columns[0], *sub_header]) + r" \\"
    body_end = lines.index(r"\bottomrule")
    for index, line in enumerate(lines):
        if is_group_header(line):
            output.append(r"\addlinespace[2pt]" if output[-1] != r"\midrule" else r"\addlinespace[0pt]")
            line = line.split(" & ")[0] + r" \\"
        output.append(line)
        in_body = in_body or line == r"\midrule"
        next_is_row = index + 1 < body_end and not is_group_header(lines[index + 1])
        if hline_between_rows and in_body and line.endswith(r"\\") and next_is_row:
            output.append(r"\hline")
    return "\n".join(output) + "\n"


def top_header_lines(spans: list) -> list:
    """Header row of \\multicolumn spans (after an empty first cell) plus the \\cmidrule under each."""
    cells = " & ".join(r"\multicolumn{" + str(span) + r"}{c}{" + text + "}" for span, text in spans)
    rules, column = [], 2
    for span, _ in spans:
        rules.append(rf"\cmidrule(lr){{{column}-{column + span - 1}}}")
        column += span
    return [f"& {cells} \\\\", "".join(rules)]


def group_row(text: str, n_columns: int, columns: list) -> dict:
    row = {column: "" for column in columns}
    row[columns[0]] = r"\multicolumn{" + str(n_columns) + r"}{@{}l}{\textit{" + text + "}}"
    return row


def table_environment(body: str, caption: str, label: str, size: str = r"\small") -> str:
    return "\n".join([r"\begin{table}[t]", r"\centering", size, r"\caption{" + caption + "}",
                      r"\label{" + label + "}", body.rstrip("\n"), r"\end{table}", ""])


def figure_snippet(name: str, caption: str, label: str) -> str:
    return "\n".join([
        "% Assumes the PDFs of this folder are copied to chroma_paper/figures/2-step/.",
        r"\begin{figure}[t]", r"\centering",
        r"\includegraphics[width=\textwidth]{figures/2-step/" + name + ".pdf}",
        r"\caption{" + caption + "}", r"\label{" + label + "}", r"\end{figure}", ""])


# ---------------------------------------------------------------- T1

def t1_cell(summary: dict, marks: str) -> str:
    lines = [pm(*summary["MAE"], marks), pm(*summary["RMSE"]), pm(*summary["MRE"]), pm(*summary["nMAE"])]
    return makecell(lines)


T1_CAPTION_CC = (
    r"Retention-time prediction for held-out chromatographic conditions (CC scenario) before and after "
    r"calibration with @n@ anchor compounds per dataset, drawn at random or stratified by observed RT, on "
    r"the @s@ of @t@ held-out datasets with at least $@n@+@emin@$ test observations.")
T1_CAPTION_SEEN = (
    r"Retention-time prediction in the @scenario@ scenario, whose test compounds were measured under "
    r"chromatographic conditions also represented in training, before and after calibration with @n@ anchor "
    r"compounds per dataset and test fold, drawn at random or stratified by observed RT. Calibration was "
    r"applied to the @pairs@ dataset--fold pairs with at least $@n@+@emin@$ test observations, from @s@ of the "
    r"@t@ datasets and covering @share@\% of the test observations.")
T1_CAPTION_TAIL = (
    r" Uncalibrated and "
    r"calibrated predictions are scored on the same non-anchor compounds; the uncalibrated column uses "
    r"the compounds left by random anchors, and stratified results are tested against the uncalibrated "
    r"predictions of their own non-anchor compounds. Each cell reports MAE, RMSE, MRE "
    r"and nMAE on consecutive lines as weighted aggregate $\pm$ sample-count-weighted standard deviation "
    r"across the ten test folds, averaged over @reps@ anchor draws. MAE and RMSE are expressed in seconds, "
    r"MRE and nMAE as percentages. An asterisk denotes a significant difference from Graphormer-RT in the "
    r"same column (uncalibrated or calibrated with the same anchors), and a dagger a significant difference "
    r"from the uncalibrated predictions of the same model, both in fold-level MAE (two-sided paired "
    r"$t$-test, $\alpha=0.05$).")


def make_t1(reps_ok, n_anchor: int, n_total: int, setup: Setup, scenario: str = "cc", systems=None) -> str:
    """Uncalibrated vs calibrated table. scenario 'cc' or a SEEN_CONDITION_SCENARIOS key (needs systems)."""
    settings = [("Uncalibrated", "random", "raw"),
                (f"{n_anchor} anchors (random)", "random", "cal"),
                (f"{n_anchor} anchors (stratified)", "stratified", "cal")]
    dirs = calibratable_dirs(reps_ok, n_anchor)
    for _, strategy, _ in settings:
        assert_same_systems(reps_ok, strategy, n_anchor)
    summaries = {(m, label): summarize(reps_ok, m, strategy, n_anchor, prefix, dirs)
                 for m in MODEL_ORDER for label, strategy, prefix in settings}
    # Dagger reference: raw_* of exactly the same rows (strategy, draws, n_eval weights) as each column.
    reference = {(m, label): summarize(reps_ok, m, strategy, n_anchor, "raw", dirs)
                 for m in MODEL_ORDER for label, strategy, prefix in settings}
    tag = "T1" if scenario == "cc" else f"T1 {scenario}"
    rows, dagger_increases = [], set()
    for model in MODEL_ORDER:
        row = {"Model": MODEL_LABELS[model]}
        for label, strategy, prefix in settings:
            marks = ""
            graph = summaries[("graphormer_rt", label)]
            if model != "graphormer_rt" and paired_p_value(
                    summaries[(model, label)], graph, f"{tag} {label}: {model} vs graphormer") < ALPHA:
                marks += "*"
            calibrated, uncalibrated = summaries[(model, label)], reference[(model, label)]
            if prefix == "cal" and paired_p_value(
                    calibrated, uncalibrated, f"{tag} {label}: {model} vs uncalibrated") < ALPHA:
                marks += r"\dagger"
                dagger_increases.add(bool((calibrated["MAE_by_fold"] - uncalibrated["MAE_by_fold"]).mean() > 0))
            row[label] = t1_cell(summaries[(model, label)], marks)
        rows.append(row)
    frame = pd.DataFrame(rows)
    column_format = r"@{}>{\raggedright\arraybackslash}m{0.24\textwidth}*{3}{>{\centering\arraybackslash}X}@{}"
    body = to_tabular(frame, column_format, width=r"\textwidth", hline_between_rows=True)
    values = dict(s=len(dirs), t=n_total, n=n_anchor, reps=setup.reps, emin=setup.n_eval_min)
    if scenario == "cc":
        return table_environment(body, fill(T1_CAPTION_CC + T1_CAPTION_TAIL, **values), "tab:2-step:cc-calibration")
    name, table_label = SEEN_CONDITION_SCENARIOS[scenario]
    calibrated_pairs = calibration_rows(reps_ok, MODEL_ORDER[0], "random", n_anchor).set_index(
        ["fold", "dir_id"]).index.unique()
    model_systems = systems[systems.model == MODEL_ORDER[0]].set_index(["fold", "dir_id"])
    share = 100 * model_systems.n_rows[model_systems.index.isin(calibrated_pairs)].sum() / model_systems.n_rows.sum()
    caption = fill(T1_CAPTION_SEEN + T1_CAPTION_TAIL, scenario=name, pairs=len(calibrated_pairs),
                   share=f"{share:.0f}", **values)
    if len(dagger_increases) == 1:  # all daggers point the same way: say which
        direction = "an increase" if dagger_increases.pop() else "a decrease"
        caption += f" Here, every dagger marks {direction} in error after calibration."
    return table_environment(body, caption, table_label)


# ---------------------------------------------------------------- post-0392 table

def summarize_checkpoints(reps_ok, model, n_anchor, prefix) -> dict:
    rows = calibration_rows(reps_ok, model, "random", n_anchor)
    return aggregate_checkpoints(fold_table(rows, prefix))


def make_post0392_table(reps_ok, systems, n_anchor: int, setup: Setup) -> str:
    """Uncalibrated vs calibrated (random anchors) for the post-0392 cohort; `fold` = checkpoint."""
    assert_same_systems(reps_ok, "random", n_anchor)
    n_dirs, n_conditions = systems.dir_id.nunique(), systems.cc_id.nunique()
    assert calibratable_dirs(reps_ok, n_anchor) == set(systems.dir_id), "some datasets were not calibrated"
    n_checkpoints = systems.fold.nunique()
    n_observations = int(systems[(systems.fold == systems.fold.min()) & (systems.model == MODEL_ORDER[0])].n_rows.sum())
    settings = [("Uncalibrated", "raw"), (f"{n_anchor} anchors (random)", "cal")]
    summaries = {(m, label): summarize_checkpoints(reps_ok, m, n_anchor, prefix)
                 for m in MODEL_ORDER for label, prefix in settings}
    reference = {m: summarize_checkpoints(reps_ok, m, n_anchor, "raw") for m in MODEL_ORDER}
    rows = []
    for model in MODEL_ORDER:
        row = {"Model": MODEL_LABELS[model]}
        for label, prefix in settings:
            marks = ""
            if model != "graphormer_rt" and paired_p_value(
                    summaries[(model, label)], summaries[("graphormer_rt", label)],
                    f"post0392 {label}: {model} vs graphormer") < ALPHA:
                marks += "*"
            if prefix == "cal" and paired_p_value(
                    summaries[(model, label)], reference[model], f"post0392 {label}: {model} vs uncalibrated") < ALPHA:
                marks += r"\dagger"
            row[label] = t1_cell(summaries[(model, label)], marks)
        rows.append(row)
    column_format = r"@{}>{\raggedright\arraybackslash}m{0.24\textwidth}*{2}{>{\centering\arraybackslash}X}@{}"
    body = to_tabular(pd.DataFrame(rows), column_format, width=r"\textwidth", hline_between_rows=True)
    first = calibration_rows(reps_ok, MODEL_ORDER[0], "random", n_anchor)
    n_scored = int(first[(first.fold == first.fold.min()) & (first.rep == 0)].n_eval.sum())
    caption = fill(
        r"Retention-time prediction for the post-0392 hold-out cohort (@obs@ observations, @cc@ chromatographic "
        r"conditions, @dirs@ datasets) before and after calibration with @n@ randomly drawn anchor compounds per "
        r"dataset. The models are the @k@ checkpoints of the CC folds (ChromaGRT checkpoints from the CC ablation "
        r"runs, Graphormer-RT checkpoints from the original benchmark), each scored on the whole cohort. "
        r"Uncalibrated and calibrated predictions are scored on the same @scored@ non-anchor compounds, so the "
        r"uncalibrated values differ from the hold-out errors computed over all @obs@ observations. Each cell reports MAE, "
        r"RMSE, MRE and nMAE on consecutive lines as mean $\pm$ sample standard deviation across the @k@ "
        r"checkpoints, averaged over @reps@ anchor draws. MAE and RMSE are expressed in seconds, MRE and nMAE as "
        r"percentages. An asterisk denotes a significant difference from Graphormer-RT in the same column, and a "
        r"dagger a significant difference from the uncalibrated predictions of the same model, both in "
        r"checkpoint-level MAE (two-sided paired $t$-test, $\alpha=0.05$). As all checkpoints are scored on the same "
        r"compounds, the tests reflect the variation between checkpoints, not between datasets.",
        obs=f"{n_observations:,}", cc=n_conditions, dirs=n_dirs, n=n_anchor, k=n_checkpoints,
        scored=f"{n_scored:,}", reps=setup.reps)
    return table_environment(body, caption, "tab:2-step:post0392-calibration")


# ---------------------------------------------------------------- T2

def benchmark_cell(mae, spread, nmae) -> str:
    spread_text = "" if spread is None else f"\\pm{spread:.2f}"
    return f"${mae:.2f}{spread_text}$ ({nmae:.1f})"


def draws_summary(reps_ok, model, n_anchor, dir_id):
    rows = calibration_rows(reps_ok, model, "random", n_anchor, [dir_id])
    if rows.empty:
        return None
    return rows.cal_MAE.mean(), rows.cal_MAE.std(ddof=1), rows.cal_nMAE.mean()


def make_t2(reps_ok, systems, n_anchor: int, setup: Setup, label: str) -> str:
    columns = ["Dataset", "Uncalibrated", f"{n_anchor} anchors"]
    rows = []
    for model in MODEL_ORDER:
        rows.append(group_row(MODEL_LABELS[model], len(columns), columns))
        for dir_id, name in BENCHMARKS.items():
            system = systems[(systems.model == model) & (systems.dir_id == dir_id)].iloc[0]
            minutes = system.gradient_seconds / 60
            row = {"Dataset": f"{name.replace('_', chr(92) + '_')} (\\texttt{{{dir_id}}}, {minutes:g}~min)"}
            rows_n = calibration_rows(reps_ok, model, "random", n_anchor, [dir_id])
            if rows_n.empty:
                row[columns[1]] = row[columns[2]] = "---"
            else:
                row[columns[1]] = benchmark_cell(rows_n.raw_MAE.mean(), None, rows_n.raw_nMAE.mean())
                row[columns[2]] = benchmark_cell(*draws_summary(reps_ok, model, n_anchor, dir_id))
            rows.append(row)
    body = to_tabular(pd.DataFrame(rows), r"@{}lcc@{}")
    dash_note = (rf"A dash marks datasets with fewer than ${n_anchor}+{setup.n_eval_min}$ test observations. "
                 if any("---" in str(row.get(columns[1], "")) for row in rows) else "")
    caption = (r"Calibration on the literature benchmark datasets contained in RepoRT, each held out in the CC "
               r"folds. Values are MAE in seconds and, in parentheses, nMAE in percent; the first column gives "
               rf"the dataset identifier and gradient length. Calibrated values are mean $\pm$ standard deviation "
               rf"over {setup.reps} draws of {n_anchor} random anchors, and uncalibrated values are scored on the "
               rf"same non-anchor compounds. {dash_note}UniToyama Atlantis is not included because its gradient "
               r"program is not available.")
    return table_environment(body, caption, label, size=r"\footnotesize")


# ---------------------------------------------------------------- T3 / F1

def fixed_set_dirs(reps_ok, curve_n: list) -> set:
    return set.intersection(*(calibratable_dirs(reps_ok, n) for n in curve_n))


def learning_curve_data(reps_ok, systems, curve_n, dirs):
    """Summaries on the fixed system set: dict[(model, strategy, n)] with n=0 uncalibrated, plus oracle."""
    summaries, oracle = {}, {}
    for model in MODEL_ORDER:
        uncalibrated = summarize_systems(systems, model, "raw", dirs)
        oracle[model] = summarize_systems(systems, model, "oracle", dirs)
        for strategy in ("random", "stratified"):
            summaries[(model, strategy, 0)] = uncalibrated
            for n in curve_n:
                summaries[(model, strategy, n)] = summarize(reps_ok, model, strategy, n, "cal", dirs)
    return summaries, oracle


def two_line_cell(summary: dict) -> str:
    return makecell([pm(*summary["MAE"]), pm(*summary["nMAE"], digits=2)])


def make_t3(summaries, oracle, curve_n, n_fixed, setup: Setup) -> str:
    columns = ["Anchors", "Uncalibrated", *[f"$n={n}$" for n in curve_n], "Oracle"]
    rows = []
    for model in MODEL_ORDER:
        rows.append(group_row(MODEL_LABELS[model], len(columns), columns))
        for strategy in ("random", "stratified"):
            first = strategy == "random"
            row = {"Anchors": strategy,
                   "Uncalibrated": two_line_cell(summaries[(model, strategy, 0)]) if first else "",
                   "Oracle": two_line_cell(oracle[model]) if first else ""}
            for n, column in zip(curve_n, columns[2:-1]):
                row[column] = two_line_cell(summaries[(model, strategy, n)])
            rows.append(row)
    body = to_tabular(pd.DataFrame(rows), r"@{}l*{" + str(len(columns) - 1) + r"}{c}@{}")
    caption = fill(
        r"Learning curve of anchor-based calibration on a fixed set of @n@ CC datasets with at least "
        r"$@max@+@emin@$ test observations. Each cell gives MAE in seconds (first line) and nMAE in percent "
        r"(second line) as weighted aggregate $\pm$ sample-count-weighted standard deviation across the ten "
        r"test folds, averaged over @reps@ anchor draws for the calibrated columns. Uncalibrated and oracle "
        r"values use all test observations. The oracle is the calibration fitted on all observations of each "
        r"dataset (in-sample diagnostic).",
        n=n_fixed, max=max(curve_n), emin=setup.n_eval_min, reps=setup.reps)
    return table_environment(body, caption, "tab:2-step:learning-curve",
                             size=r"\footnotesize" "\n" r"\setlength{\tabcolsep}{3pt}")


def learning_curve_frames(summaries, oracle, curve_n):
    records = [{"model": m, "strategy": s, "n_anchor": n, "MAE": v["MAE"][0], "MAE_sd": v["MAE"][1],
                "nMAE": v["nMAE"][0], "nMAE_sd": v["nMAE"][1]} for (m, s, n), v in summaries.items()]
    oracle_frame = pd.DataFrame([{"model": m, "MAE": v["MAE"][0], "nMAE": v["nMAE"][0]} for m, v in oracle.items()])
    return pd.DataFrame(records), oracle_frame


# ---------------------------------------------------------------- T4

def pooled_over_draws(rows, prefix, weight_col, metric="MAE"):
    """Pool the given systems per draw; return (mean, SD over draws) of one metric."""
    per_draw = pool_systems(rows, prefix, weight_col, [])[metric]
    return per_draw.mean(), (per_draw.std(ddof=1) if len(per_draw) > 1 else 0.0)


def cc26_numbers(reps_ok, systems, n_anchor) -> dict:
    result = {}
    for model in MODEL_ORDER:
        system_rows = systems[(systems.model == model) & systems.dir_id.isin(CC26_DIRS)]
        same_rows = calibration_rows(reps_ok, model, "random", n_anchor, CC26_DIRS)
        raw_bias = pool_systems(system_rows, "raw", "n_rows", [])
        oracle = pool_systems(system_rows, "oracle", "n_rows", [])
        calibrated = pooled_over_draws(calibration_rows(reps_ok, model, "random", n_anchor, CC26_DIRS),
                                       "cal", "n_eval")
        result[model] = {"raw_MAE": pooled_over_draws(same_rows, "raw", "n_eval")[0],
                         "bias": raw_bias.bias[0], "oracle_MAE": oracle.MAE[0],
                         "cal_MAE": calibrated[0], "cal_MAE_sd": calibrated[1]}
    return result


def make_t4(reps_ok, systems, n_anchor: int, folds_contain_cc26: bool, setup: Setup) -> str:
    cc26 = cc26_numbers(reps_ok, systems, n_anchor)
    columns_a = ["Model", makecell(["Uncalibrated", "MAE"]), makecell(["Mean signed", "error"]),
                 r"$|\mathrm{bias}|/\mathrm{MAE}$", makecell([f"{n_anchor} anchors", "MAE"]), makecell(["Oracle", "MAE"])]
    rows = [group_row("Condition shared by RepoRT datasets 0390 and 0391", len(columns_a), columns_a)]
    for model in MODEL_ORDER:
        v = cc26[model]
        rows.append({columns_a[0]: MODEL_LABELS[model], columns_a[1]: f"${v['raw_MAE']:.2f}$",
                     columns_a[2]: f"${v['bias']:+.2f}$", columns_a[3]: f"${abs(v['bias']) / v['raw_MAE']:.2f}$",
                     columns_a[4]: pm(v["cal_MAE"], v["cal_MAE_sd"]), columns_a[5]: f"${v['oracle_MAE']:.2f}$"})
    format_a = TABLE_FIRST_COLUMN + r"*{5}{>{\centering\arraybackslash}X}@{}"
    body_a = to_tabular(pd.DataFrame(rows, columns=columns_a), format_a, width=r"\textwidth")

    dirs = calibratable_dirs(reps_ok, n_anchor)
    columns_b = ["Model", "raw_all", "cal_all", "raw_drop", "cal_drop"]  # shown via top_header/sub_header
    rows = [group_row("CC aggregate with and without this condition", len(columns_b), columns_b)]
    for model in MODEL_ORDER:
        cells = [pm(*summarize(reps_ok, model, "random", n_anchor, prefix, dirs, drop)["MAE"])
                 for drop in ((), (0,)) for prefix in ("raw", "cal")]
        rows.append(dict(zip(columns_b, [MODEL_LABELS[model], *cells])))
    format_b = TABLE_FIRST_COLUMN + r"*{4}{>{\centering\arraybackslash}X}@{}"
    body_b = to_tabular(pd.DataFrame(rows, columns=columns_b), format_b, width=r"\textwidth",
                        top_header=[(2, "All folds"), (2, "Without fold 0")],
                        sub_header=["Uncal.", f"${n_anchor}$ anchors"] * 2)
    note = "" if folds_contain_cc26 else " (WARNING: fold 0 holds more than this condition)"
    caption = fill(
        r"Effect of calibration on the largest held-out condition, shared by RepoRT datasets \texttt{0390} "
        r"and \texttt{0391} (fold 0)@note@. (a) MAE (s) before calibration, mean signed error (s; predicted "
        r"minus observed) and its share of the MAE, MAE after calibration with @n@ random anchors per dataset "
        r"(separate mappings for the two datasets; mean "
        r"$\pm$ standard deviation over @reps@ draws) and oracle MAE (in-sample diagnostic). (b) CC MAE (s) "
        r"over all folds and over the nine folds without this condition, as weighted aggregate $\pm$ "
        r"sample-count-weighted standard deviation across folds.",
        note=note, n=n_anchor, reps=setup.reps)
    body = body_a + "\\par\\medskip\n" + body_b
    return table_environment(body, caption, "tab:2-step:cc26"), cc26


# ---------------------------------------------------------------- F2

def condition_points(reps_ok, n_anchor: int) -> pd.DataFrame:
    rows = reps_ok[(reps_ok.strategy == "random") & (reps_ok.n_anchor == n_anchor)]
    return (rows.groupby(["model", "dir_id"])
            .agg(n_rows=("n_rows", "first"), raw_MAE=("raw_MAE", "mean"), cal_MAE=("cal_MAE", "mean"))
            .reset_index())


# ---------------------------------------------------------------- macros

def macro(name: str, comment: str, value) -> str:
    return f"% {comment}\n\\newcommand{{\\TwoStep{name}}}{{{value}}}\n"


def make_macros(reps_ok, n_anchor, n_total, n_curve_max, n_fixed, points, cc26, headline) -> str:
    dirs = calibratable_dirs(reps_ok, n_anchor)
    chunks = [macro("HeadlineAnchors", "Anchor budget of the headline numbers.", n_anchor),
              macro("NumDatasetsTotal", "Datasets (RepoRT directories) in the CC test collection.", n_total),
              macro("NumDatasetsHeadline", f"Datasets calibratable with {n_anchor} anchors.", len(dirs)),
              macro("NumDatasetsFixedSet", f"Datasets calibratable at every learning-curve size (fixed set).", n_fixed),
              macro("NumDatasetsLarge", f"Datasets calibratable with {n_curve_max} anchors.",
                    len(calibratable_dirs(reps_ok, n_curve_max)))]
    for model in MODEL_ORDER:
        suffix, label = MODEL_SUFFIX[model], MODEL_LABELS[model]
        raw, cal = headline[model]["raw"]["MAE"][0], headline[model]["cal"]["MAE"][0]
        part = points[points.model == model]
        improved = int((part.cal_MAE < part.raw_MAE).sum())
        fits = calibration_rows(reps_ok, model, "random", n_anchor)
        chunks += [
            macro(f"RawMae{suffix}", f"{label}: uncalibrated CC MAE (s), calibratable datasets.", f"{raw:.2f}"),
            macro(f"CalMae{suffix}", f"{label}: CC MAE (s) after {n_anchor} random anchors.", f"{cal:.2f}"),
            macro(f"RelChange{suffix}", f"{label}: relative MAE change (%) from calibration.", f"{100 * (cal - raw) / raw:+.1f}"),
            macro(f"NumImproved{suffix}", f"{label}: datasets whose MAE decreased after calibration.", improved),
            macro(f"ShareImproved{suffix}", f"{label}: share (%) of datasets whose MAE decreased.", f"{100 * improved / len(part):.1f}"),
            macro(f"RefitAccepted{suffix}", f"{label}: share (%) of fits whose OLS refit was used ({n_anchor} random anchors).",
                  f"{100 * (fits.used == 'ols').mean():.1f}"),
            macro(f"CcRawMae{suffix}", f"{label}: uncalibrated MAE (s) of the 0390/0391 condition.", f"{cc26[model]['raw_MAE']:.2f}"),
            macro(f"CcCalMae{suffix}", f"{label}: MAE (s) of the 0390/0391 condition after {n_anchor} random anchors.", f"{cc26[model]['cal_MAE']:.2f}"),
            macro(f"CcBias{suffix}", f"{label}: mean signed error (s) of the 0390/0391 condition.", f"{cc26[model]['bias']:+.2f}"),
        ]
    return "\n".join(chunks)


# ---------------------------------------------------------------- preview

PREVIEW_PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[portrait,margin=1in]{geometry}
\usepackage{booktabs}
\usepackage{array}
\usepackage{tabularx}
\usepackage{graphicx}
\usepackage{amsmath}
\usepackage{makecell}
\usepackage{placeins}
% Float pages are centred vertically by default; start them at the top instead (preview only).
\makeatletter\setlength{\@fptop}{0pt}\makeatother
% The figure snippets point to figures/2-step/<name>.pdf (layout of chroma_paper/). Here the PDFs
% sit in figures/, so \includegraphics is wrapped to drop the "2-step/" part of the path; the
% snippets themselves stay untouched and no symlink or copy is needed.
\let\TwoStepOriginalIncludegraphics\includegraphics
\def\TwoStepStripFolder#1figures/2-step/#2\relax{figures/#2}
\renewcommand{\includegraphics}[2][]{\TwoStepOriginalIncludegraphics[#1]{\TwoStepStripFolder#2\relax}}
\input{two_step_macros.tex}
\begin{document}
"""


def write_preview(out_dir: Path, table_names: list, figure_names: list) -> Path:
    parts = [PREVIEW_PREAMBLE]
    for name in table_names:
        parts.append(f"\\input{{tables/{name}.tex}}\n\\FloatBarrier\n")
    for name in figure_names:
        parts.append(f"\\input{{figures/{name}_figure.tex}}\n\\FloatBarrier\n")
    parts.append("\\end{document}\n")
    path = out_dir / "preview.tex"
    path.write_text("".join(parts))
    return path


def compile_preview(out_dir: Path) -> None:
    """Compile preview.tex in a temporary copy; only preview.pdf (or preview.log on failure) comes back."""
    if shutil.which("pdflatex") is None:
        print("WARNING: pdflatex not found; preview.tex written but not compiled.")
        return
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch) / "preview"
        shutil.copytree(out_dir, work)
        command = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "preview.tex"]
        outcome = subprocess.run(command, cwd=work, capture_output=True, text=True)
        if outcome.returncode == 0 and (work / "preview.pdf").exists():
            shutil.copy(work / "preview.pdf", out_dir / "preview.pdf")
            return
        log_path = out_dir / "preview.log"
        shutil.copy(work / "preview.log", log_path) if (work / "preview.log").exists() else None
        print(f"WARNING: pdflatex failed; see {log_path}. preview.tex was kept.")


# ---------------------------------------------------------------- main

def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def condition_limits(points: pd.DataFrame) -> tuple:
    """Common log-axis limits covering every raw and calibrated MAE of every panel."""
    values = pd.concat([points.raw_MAE, points.cal_MAE])
    limits = (0.8 * values.min(), 1.25 * values.max())
    assert values.between(*limits).all(), "a plotted MAE lies outside the axis limits"
    return limits


def make_figures(out_dir, curve_frames, points, n_anchor):
    figures_dir = out_dir / "figures"
    paper_figures.plot_learning_curve(*curve_frames, figures_dir / "learning_curve")
    highlight = {dir_id: SHORT_NAMES[dir_id] for dir_id in [*CC26_DIRS, *BENCHMARKS]}
    paper_figures.plot_condition_mae(points, figures_dir / "condition_mae", highlight,
                                     condition_limits(points), n_anchor)


def post0392_table(post0392_dir: Path, headline_n: int):
    """The post-0392 table text, or None (with a note) if its results directory is missing."""
    if not post0392_dir.is_dir():
        print(f"Note: {post0392_dir} not found; skipping the post-0392 table.")
        return None
    reps_ok, systems, metadata = load_results(post0392_dir)
    print("post-0392 fit flags (used):")
    for model in MODEL_ORDER:
        rows = calibration_rows(reps_ok, model, "random", headline_n)
        print(f"  {model}: {rows.used.value_counts().to_dict()}")
    return make_post0392_table(reps_ok, systems, headline_n, setup_from_metadata(metadata))


def seen_condition_table(scenarios_root: Path, scenario: str, headline_n: int):
    """Table 1 for a random/BM results folder, or None (with a note) if the folder is missing."""
    results_dir = scenarios_root / scenario
    if not results_dir.is_dir():
        print(f"Note: {results_dir} not found; skipping the {scenario} table.")
        return None
    reps_ok, systems, metadata = load_results(results_dir)
    if metadata.get("scenario") != scenario:
        raise ValueError(f"{results_dir}/metadata.json is for scenario {metadata.get('scenario')!r}, not {scenario!r}")
    return make_t1(reps_ok, headline_n, systems.dir_id.nunique(), setup_from_metadata(metadata),
                   scenario=scenario, systems=systems)


def run(results_dir: Path, out_dir: Path, curve_n: list, headline_n: int, compile_pdf: bool,
        post0392_dir: Path = DEFAULT_POST0392_DIR, scenarios_root: Path = DEFAULT_SCENARIOS_ROOT) -> None:
    reps_ok, systems, metadata = load_results(results_dir)
    setup = setup_from_metadata(metadata)
    n_total = systems.dir_id.nunique()
    curve_n = sorted(curve_n)
    validate_inputs(reps_ok, setup, curve_n, headline_n)
    fixed_dirs = fixed_set_dirs(reps_ok, curve_n)
    fold0_dirs = set(systems[systems.fold == 0].dir_id)

    t4, cc26 = make_t4(reps_ok, systems, headline_n, fold0_dirs == set(CC26_DIRS), setup)
    summaries, oracle = learning_curve_data(reps_ok, systems, curve_n, fixed_dirs)
    tables = {
        "cc_calibration": make_t1(reps_ok, headline_n, n_total, setup),
        "benchmark_datasets": make_t2(reps_ok, systems, headline_n, setup, "tab:2-step:benchmark-datasets"),
        "benchmark_datasets_large": make_t2(reps_ok, systems, LARGE_N, setup,
                                            "tab:2-step:benchmark-datasets-large"),
        "learning_curve": make_t3(summaries, oracle, curve_n, len(fixed_dirs), setup),
        "cc26": t4,
    }
    post0392 = post0392_table(post0392_dir, headline_n)
    if post0392 is not None:
        tables["post0392_calibration"] = post0392
    for scenario in SEEN_CONDITION_SCENARIOS:
        table = seen_condition_table(scenarios_root, scenario, headline_n)
        if table is not None:
            tables[f"{scenario}_calibration"] = table
    for name, text in tables.items():
        write_text(out_dir / "tables" / f"{name}.tex", text)

    points = condition_points(reps_ok, headline_n)
    make_figures(out_dir, learning_curve_frames(summaries, oracle, curve_n), points, headline_n)
    dirs = calibratable_dirs(reps_ok, headline_n)
    n_improved = {m: int((points[points.model == m].cal_MAE < points[points.model == m].raw_MAE).sum())
                  for m in MODEL_ORDER}
    improved_text = ", ".join(f"{n_improved[m]} of {len(dirs)} for {MODEL_LABELS[m]}" for m in MODEL_ORDER)
    snippets = {
        "learning_curve": (fill(
            r"Learning curve of anchor-based calibration on the fixed set of @n@ CC datasets with at least "
            r"$@max@+@emin@$ test observations. Left, nMAE (MAE as a percentage of gradient length); right, MAE in "
            r"seconds. Solid lines: anchors drawn at random; dashed lines: one anchor per equal-width interval "
            r"of observed RT (stratified); points at 0 anchors are the uncalibrated predictions. Lines are "
            r"sample-count-weighted aggregates over the ten folds, computed within each of the @reps@ draws and then "
            r"averaged; shaded bands show the weighted standard deviation across folds (likewise averaged over "
            r"draws) for random anchors. Dotted horizontal lines mark the oracle, the calibration fitted on all "
            r"observations of each dataset (in-sample diagnostic, not an estimate of achievable performance).",
            n=len(fixed_dirs), max=max(curve_n), emin=setup.n_eval_min, reps=setup.reps), "fig:2-step:learning-curve"),
        "condition_mae": (fill(
            r"Per-condition CC test MAE before (x) and after (y) calibration with @n@ random anchors (mean over "
            r"@reps@ draws), for the @d@ datasets with at least $@n@+@emin@$ test observations. The dashed identity line "
            r"denotes equal performance, marker size encodes the number of test observations using logarithmic "
            r"scaling, and both axes are logarithmic. Datasets \texttt{0390} and \texttt{0391} and the "
            r"literature benchmark datasets are outlined and labelled. Calibration lowered MAE in @improved@.",
            n=headline_n, d=len(dirs), improved=improved_text,
            reps=setup.reps, emin=setup.n_eval_min), "fig:2-step:condition-mae"),
    }
    for name, (caption, label) in snippets.items():
        write_text(out_dir / "figures" / f"{name}_figure.tex", figure_snippet(name, caption, label))

    headline = {m: {"raw": summarize(reps_ok, m, "random", headline_n, "raw", dirs),
                    "cal": summarize(reps_ok, m, "random", headline_n, "cal", dirs)} for m in MODEL_ORDER}
    write_text(out_dir / "two_step_macros.tex",
               make_macros(reps_ok, headline_n, n_total, LARGE_N,
                           len(fixed_dirs), points, cc26, headline))
    write_preview(out_dir, list(tables), list(snippets))
    if compile_pdf:
        compile_preview(out_dir)
    report(reps_ok, headline_n, n_total, fixed_dirs, cc26, headline)


def report(reps_ok, headline_n, n_total, fixed_dirs, cc26, headline) -> None:
    print(f"datasets total={n_total}; n={headline_n}: {len(calibratable_dirs(reps_ok, headline_n))}; "
          f"n={LARGE_N}: {len(calibratable_dirs(reps_ok, LARGE_N))}; fixed set: {len(fixed_dirs)}")
    for model in MODEL_ORDER:
        print(model, "headline raw/cal MAE:",
              f"{headline[model]['raw']['MAE'][0]:.2f} / {headline[model]['cal']['MAE'][0]:.2f}",
              "| cc26:", {k: round(v, 2) for k, v in cc26[model].items()})
    for description, p_value, n_folds in SIGNIFICANCE_LOG:
        fold_note = "" if n_folds == 10 else f" [only {n_folds} folds]"
        print(f"p={p_value:.4f} {'*' if p_value < ALPHA else ' '} {description}{fold_note}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="default: %(default)s")
    parser.add_argument("--curve-n", type=int, nargs="+", default=[5, 10, 15, 20, 30])
    parser.add_argument("--headline-n", type=int, default=15)
    parser.add_argument("--post0392-dir", type=Path, default=DEFAULT_POST0392_DIR,
                        help="results of run_post0392_calibration.py; skipped if missing (default: %(default)s)")
    parser.add_argument("--scenarios-root", type=Path, default=DEFAULT_SCENARIOS_ROOT,
                        help="folder with the random/ and bm_scaffold/ results of run_kfold_calibration.py; "
                             "each is skipped if missing (default: %(default)s)")
    parser.add_argument("--no-preview-pdf", action="store_true", help="write preview.tex but do not compile it")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args.results_dir, args.out_dir, args.curve_n, args.headline_n, not args.no_preview_pdf,
        args.post0392_dir, args.scenarios_root)


if __name__ == "__main__":
    main()
