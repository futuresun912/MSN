"""Read benchmark_msn output from *.log files for one runtime at a time.

Example: python3 benchmarks/summarize.py --logs logs --out results
Keep classic and anchored logs in separate directories.
Outputs runs.csv (one fit per row), summary.csv (one metric per row) and
diagnostics.csv (one dataset per plan). Positive gain always means better.
Only complete five-run means are compared to the printed Table 4 values.
The grouped results are a separate stress test. The init columns describe
the starting model of the selected candidate, without separate tuning.
Search time includes the selected fit. Near-zero fractions include the
bias, while exact support counts only original features. Pairwise counts
include both directions and the diagonal, as in benchmark_msn.m.
"""
import argparse
import csv
import math
import re
from pathlib import Path
from statistics import fmean, stdev

SEEDS = (1, 23, 347, 811, 1559)
WIDTH = dict(colon=2000, relathe=4322, pcmac=3289, basehock=4862,
             parkinsons=16, sarcos=21, wine=11)
PANELS = {"split": list(WIDTH),
          "grouped": ["relathe", "basehock", "parkinsons", "sarcos", "wine"]}
FIELDS = ("seed grid_id score1 score2 fit_s predict_s search_s iterations converged "
          "initial_objective final_objective screened_features active_fraction "
          "near_zero_rows near_zero_entries near_equal_pairs init1 init2").split()
CLASS = ("ACC", "AUC")
REG = ("RMSE", "MAE")


def require(test, message):
    if not test:
        raise ValueError(message)


def metrics(name):
    return CLASS if name in list(WIDTH)[:4] else REG


def references(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        records = list(csv.DictReader(f))
    refs = {(r["dataset"], r["metric"]): r for r in records}
    expected = {(d, m) for d in WIDTH for m in metrics(d)}
    require(set(refs) == expected and len(records) == len(expected), "Bad target list")
    for (_, metric), ref in refs.items():
        require(ref["goal"] == ("max" if metric in CLASS else "min") and
                ref["method"] == "MSN22" and ref["table"] == "4" and
                all(re.fullmatch(r"\d+\.\d{4}", ref[k]) for k in ("paper_mean", "paper_sd")),
                f"Bad reference {ref}")
    return refs


def parse(path, line, number):
    loc = f"{path} line {number}"
    plan, name, *cells = line.split("MSN_ROW,", 1)[1].strip().split(",")
    require(plan in PANELS and name in PANELS[plan] and len(cells) == len(FIELDS),
            f"Unknown dataset, plan or field count at {loc}")
    r = dict(zip(FIELDS, map(float, cells)))
    require(all(math.isfinite(v) and v >= 0 for v in r.values()), f"Invalid value at {loc}")
    for key in ("seed", "grid_id", "iterations", "converged", "screened_features"):
        require(r[key].is_integer(), f"Expected integer {key} at {loc}")
        r[key] = int(r[key])
    require(r["seed"] in SEEDS and r["grid_id"] > 0 and r["iterations"] > 0 and
            r["converged"] in (0, 1) and 0 < r["screened_features"] <= WIDTH[name],
            f"Invalid seed or fit metadata at {loc}")
    require(max(r[k] for k in FIELDS[12:16]) <= 1 and
            r["active_fraction"] * WIDTH[name] <= r["screened_features"] + 1e-8,
            f"Invalid support at {loc}")
    if metrics(name) == CLASS:
        require(max(r[k] for k in ("score1", "score2", "init1", "init2")) <= 1,
                f"Classification score outside [0,1] at {loc}")
    else:
        require(r["score1"]+1e-12 >= r["score2"] and r["init1"]+1e-12 >= r["init2"],
                f"RMSE below MAE at {loc}")
    m1, m2 = metrics(name)
    return dict(plan=plan, dataset=name, metric1=m1, metric2=m2, **r)


def read_logs(folder):
    rows, bounds = {}, {}
    for path in sorted(folder.glob("*.log")):
        with path.open(encoding="utf-8-sig") as f:
            for n, line in enumerate(f, 1):
                if "MSN_BOUND," in line and "MSN_BOUND,%s" not in line:
                    plan, name, seed, weight, gap, relative, stable = (
                        line.split("MSN_BOUND,", 1)[1].strip().split(","))
                    key = plan, name, int(seed)
                    require(key not in bounds, f"Repeated gap record {key}")
                    info = dict(anchor_weight=float(weight), gap_bound=float(gap),
                                relative_gap_bound=float(relative), objective_stable=int(stable))
                    require(all(math.isfinite(v) and v >= 0 for v in info.values())
                            and info["anchor_weight"] > 0 and info["objective_stable"] in (0, 1),
                            f"Invalid gap record {key}")
                    bounds[key] = info
                    continue
                if "MSN_ROW," not in line or "MSN_ROW,%s" in line:
                    continue
                r = parse(path, line, n)
                key = r["plan"], r["dataset"], r["seed"]
                require(key not in rows, f"Repeated row {key} in {path}")
                rows[key] = r
    require(rows, f"No MSN_ROW records in {folder}")
    if bounds:
        require(bounds.keys() == rows.keys(),
                "Incomplete gap records or mixed anchored and classic profiles")
        for key, info in bounds.items():
            row = rows[key]
            expected = info["gap_bound"] / max(row["final_objective"], 2**-52)
            require(math.isclose(expected, info["relative_gap_bound"], rel_tol=1e-9),
                    f"Inconsistent relative gap bound for {key}")
            require(not row["converged"] or (info["objective_stable"] and expected <= 1e-4),
                    f"Stopping rule violated for {key}")
            row.update(info)
    return rows


def summarize(records, refs, plans, partial):
    runs, scores, diagnostics = [], [], []
    for plan in plans:
        hits = 0
        n_metrics = 0
        for name in PANELS[plan]:
            keys = [(plan, name, seed) for seed in SEEDS]
            panel = [records[k] for k in keys if k in records]
            complete = len(panel) == len(SEEDS)
            require(partial or complete, f"Missing rows {[k for k in keys if k not in records]}")
            if not panel:
                continue
            runs.extend(panel)
            index = dict(plan=plan, dataset=name, runs=len(panel))
            for i, m in enumerate(metrics(name), 1):
                ref = refs[name, m]
                direction = 1 if ref["goal"] == "max" else -1
                new = [r[f"score{i}"] for r in panel]
                init = [r[f"init{i}"] for r in panel]
                gain = direction * (fmean(new) - float(ref["paper_mean"]))
                scores.append(dict(index, metric=m, goal=ref["goal"], mean=fmean(new),
                                   sd=stdev(new) if len(new)>1 else None,
                                   paper_mean=ref["paper_mean"], paper_sd=ref["paper_sd"],
                                   gain_vs_paper=gain, hit=int(gain>=0) if complete else None,
                                   init_mean=fmean(init), init_sd=stdev(init) if len(init)>1 else None,
                                   gain_vs_init=direction*(fmean(new)-fmean(init))))
                if complete:
                    n_metrics += 1
                    hits += int(gain >= 0)
            diag = dict(index, converged=sum(r["converged"] for r in panel),
                        objective_decreased=sum(r["final_objective"] < r["initial_objective"]
                                                for r in panel))
            for k in ("iterations", "screened_features", *FIELDS[12:16],
                      "fit_s", "predict_s", "search_s"):
                diag["mean_"+k] = fmean(r[k] for r in panel)
            diag["zero_row_fraction"] = 1 - diag["mean_active_fraction"]
            diag["total_search_predict_s"] = sum(r["search_s"]+r["predict_s"] for r in panel)
            if "anchor_weight" in panel[0]:
                diag["stable"] = sum(r["objective_stable"] for r in panel)
                diag["max_relative_gap_bound"] = max(r["relative_gap_bound"] for r in panel)
                diag["mean_active_rows"] = WIDTH[name] * diag["mean_active_fraction"]
            diagnostics.append(diag)
        print(f"{plan} met {hits}/{n_metrics} reference means across complete datasets")
    require(runs, "No measurements for the requested plans")
    return {"runs": runs, "summary": scores, "diagnostics": diagnostics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, default=Path("logs"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--targets", type=Path, default=Path(__file__).with_name("paper_targets.csv"))
    parser.add_argument("--plan", choices=["split", "grouped", "both"], default="both")
    parser.add_argument("--allow-partial", action="store_true",
                        help="Allow missing seeds or datasets and leave incomplete hits blank")
    args = parser.parse_args()
    plans = list(PANELS) if args.plan == "both" else [args.plan]
    outputs = summarize(read_logs(args.logs), references(args.targets), plans, args.allow_partial)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in outputs.items():
        with (args.out/(name+".csv")).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
