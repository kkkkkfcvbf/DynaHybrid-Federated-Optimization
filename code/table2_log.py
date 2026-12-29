"""Format archived Table II metrics. Uses only the Python standard library."""

import argparse
import csv
import json
import math
import os
from pathlib import Path


def format_flops(value):
    value = float(value)
    if value == 0:
        return "0"
    if abs(value) >= 1e12:
        return f"{value / 1e12:.4f}e12"
    if abs(value) >= 1e9:
        return f"{value / 1e9:.4f}e9"
    return f"{value:.4f}"


def build_report(rows, cfg):
    datasets = {"cifar10": "C10", "cifar100": "C100", "mnist": "MN"}
    models = {"alexnet": "A", "resnet18": "R", "googlenet": "G"}
    task = f"{datasets[cfg['dataset']]}/{models[cfg['model_name']]}"
    rounds = int(cfg["num_rounds"])
    lines = [
        f"========== FLOPs Log: {task} | {cfg['dataset']}/{cfg['model_name']} | seed{cfg['seed']} ==========",
        f"Dataset: {cfg['dataset']}; Model: {cfg['model_name']}; Seed: {cfg['seed']}; Rounds: {rounds}",
    ]
    finals = {}
    for algo, title, label in (
        ("fedsophia", "FedSophia (FS, full-model)", "fedsophia"),
        ("dynahybrid_sophia", "DynaHybrid", "dynahybrid"),
    ):
        selected = sorted(
            (row for row in rows if row["algo"] == algo),
            key=lambda row: int(row["round"]),
        )
        if not selected:
            continue
        for index, row in enumerate(selected, 1):
            if int(row["round"]) != index:
                raise ValueError(f"{algo}: duplicated or missing round {index}")
            if (row["dataset"], row["model"], int(row["partition_seed"])) != (
                cfg["dataset"], cfg["model_name"], int(cfg["seed"])
            ):
                raise ValueError(f"{algo}: metrics do not match config.json")
            if row["partition"] != cfg["partition"]:
                raise ValueError(f"{algo}: partition does not match config.json")
            for field in (
                "test_acc", "round_time_sec", "elapsed_train_time_sec",
                "hessian_time_sec_total", "estimated_total_flops_round",
                "estimated_total_flops_total",
            ):
                if not math.isfinite(float(row[field])):
                    raise ValueError(f"{algo}: non-finite {field} at round {index}")
        last = selected[-1]
        if len(selected) > rounds:
            raise ValueError(f"{algo}: more rounds than planned")
        complete = len(selected) == rounds
        if complete:
            finals[algo] = last
        lines.extend(["", f"========== {title} =========="])
        if not complete:
            lines.append(f"INCOMPLETE: completed {len(selected)}/{rounds} rounds")
        accuracy_label = "Final" if complete else "Last completed round"
        lines.extend([
            f"{accuracy_label} test accuracy: {float(last['test_acc']) * 100:.2f}%",
            f"Total wall-clock time: {float(last['elapsed_train_time_sec']):.2f}s",
            f"Total Hessian time: {float(last['hessian_time_sec_total']):.2f}s",
            "--- FLOPs breakdown (cumulative at final round) ---" if complete
            else "--- FLOPs breakdown (cumulative at last completed round) ---",
        ])
        for component in (
            "forward_backward", "hessian_gnb", "optimizer", "scoring",
            "aggregation", "evaluation", "total",
        ):
            key = f"estimated_{component}_flops_total"
            lines.append(f"  {key}: {format_flops(last[key])}")
        lines.append(
            f"  estimated_total_tflops_total: {float(last['estimated_total_flops_total']) / 1e12:.6f} TFLOPs"
        )
        key = "estimated_full_fedsophia_flops_budget_total"
        lines.append(f"  {key}: {format_flops(last[key])}")
        for metric in ("ratio", "saving"):
            key = f"estimated_flops_{metric}_vs_full_fedsophia"
            value = float(last[key])
            lines.append(f"  {key}: {value:.6f} ({value * 100:.2f}%)")
        lines.extend(["", f"--- Per-round total FLOPs ({title}) ---"])
        for row in selected:
            lines.append(
                f"[{label}] Round {int(row['round']):03d}/{rounds} | "
                f"test_acc={float(row['test_acc']) * 100:.2f}% | "
                f"flops_round={format_flops(row['estimated_total_flops_round'])} | "
                f"flops_total={format_flops(row['estimated_total_flops_total'])} | "
                f"round_time={float(row['round_time_sec']):.2f}s"
            )
    if not any(row["algo"] in ("fedsophia", "dynahybrid_sophia") for row in rows):
        raise ValueError("No FedSophia or DynaHybrid-Sophia metrics found")
    if "fedsophia" in finals and "dynahybrid_sophia" in finals:
        fs = finals["fedsophia"]
        dh = finals["dynahybrid_sophia"]
        fs_acc, dh_acc = float(fs["test_acc"]) * 100, float(dh["test_acc"]) * 100
        fs_time, dh_time = float(fs["elapsed_train_time_sec"]), float(dh["elapsed_train_time_sec"])
        fs_flops = float(fs["estimated_total_flops_total"])
        if fs_flops <= 0:
            raise ValueError("FedSophia total FLOPs must be positive")
        saving = 100 * (1 - float(dh["estimated_total_flops_total"]) / fs_flops)
        lines.extend([
            "", "========== Table II Comparison (vs full-model FedSophia) ==========",
            f"ΔAcc (DynaHybrid - FS) = {dh_acc - fs_acc:+.2f} pp  (FS={fs_acc:.2f}%, DH={dh_acc:.2f}%)",
            f"FLOPs saved (reported) = {saving:.2f}%",
            f"ΔTime (FS - DynaHybrid) = {fs_time - dh_time:+.1f}s  (FS={fs_time:.1f}s, DH={dh_time:.1f}s)",
        ])
    else:
        lines.extend(["", "Table II Comparison: unavailable until both algorithms complete in this run."])
    return "\n".join(lines) + "\n"


def write_table2_log(rows, cfg):
    """Called by main.py after training, outside the training timer."""
    values = vars(cfg) if not isinstance(cfg, dict) else cfg
    report = build_report(rows, values)
    output = Path(values["output_dir"]) / (
        f"{values['dataset']}_{values['model_name']}_seed{values['seed']}_flops.log"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    report += f"\nSaved FLOPs log: {output}\n"
    temporary = output.with_suffix(f".log.{os.getpid()}.tmp")
    try:
        temporary.write_text(report, encoding="utf-8")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    print(report, end="")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results_dir", required=True)
    args = parser.parse_args()
    directory = Path(args.results_dir)
    cfg = json.loads((directory / "config.json").read_text(encoding="utf-8-sig"))
    cfg["output_dir"] = str(directory)
    rows = []
    # Only use algorithms requested by this run's config.
    for algo in cfg["algorithms"]:
        if algo in ("fedsophia", "dynahybrid_sophia"):
            with (directory / f"{algo}_metrics.csv").open(encoding="utf-8-sig", newline="") as handle:
                rows.extend(csv.DictReader(handle))
    write_table2_log(rows, cfg)


if __name__ == "__main__":
    main()
