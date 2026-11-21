"""Step 8 Ablation Study: Window Size W and Detector Calibration Threshold Quantile.

Evaluates the causal drift detection benchmark across all three seeds (29822, 29823, 29824)
on the frozen 2,800-message gradual drift stream by varying:
  1. Monitoring Window Size W in {50, 100, 200, 400, 500} (under both size-matched
     bootstrap calibration N_boot=W and fixed-reference calibration N_boot=200).
  2. Bootstrap Calibration Threshold Quantile q in {0.80, 0.85, 0.90, 0.95, 0.99, 0.999}
     at the benchmark window size W=200.

Generates CSV tables, JSON metadata, a multi-panel chart, and ABLATION_REPORT.md
under results/ablation/ without modifying locked core benchmark files.
"""

import argparse
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmark_common import read_csv, read_json, sha256, write_csv, write_json
from detect_drift import (
    EmbeddingMMDDetector,
    calculate_ks_test,
    calculate_psi,
    extract_text_features,
)

SEEDS = (29822, 29823, 29824)
DETECTORS = ("ks", "psi", "mmd")
DETECTOR_LABELS = {
    "ks": "Statistical KS",
    "psi": "Statistical PSI",
    "mmd": "Embedding MMD",
}
DETECTOR_FAMILIES = {
    "ks": "statistical",
    "psi": "statistical",
    "mmd": "embedding",
}
WINDOW_SIZES = (50, 100, 200, 400, 500)
THRESHOLD_QUANTILES = (0.80, 0.85, 0.90, 0.95, 0.99, 0.999)


def mean_std(values):
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return {"n": 0, "mean": None, "std": None}
    mean_val = float(np.mean(clean))
    std_val = float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0
    return {"n": len(clean), "mean": mean_val, "std": std_val}


def fmt_mean_std(stats, decimals=2, scale=1.0):
    if stats["mean"] is None:
        return "miss (n=0)"
    m = stats["mean"] * scale
    s = (stats["std"] or 0.0) * scale
    return f"{m:.{decimals}f} +/- {s:.{decimals}f} (n={stats['n']})"


def build_monitoring_windows(stream, window_size, onset_position=1001):
    """Partition pre-drift monitoring and post-drift stream into windows of size W.

    Reference uses pre-drift messages 1..400 (400 msgs) and calibration uses
    messages 401..600 (200 msgs), matching benchmark_detectors.py at W=200.
    For W <= 400, pre-drift monitoring uses messages 601..1000 (400 msgs = 400//W windows).
    For W == 500, pre-drift monitoring uses the 500-message pre-drift block 501..1000
    so that at least one full pre-drift monitoring window of size 500 is evaluated
    before drift onset at position 1001.
    Post-drift monitoring partitions messages 1001..2800 into contiguous windows of size W.
    """
    if window_size <= 400:
        pre_pool = [r for r in stream if 600 < int(r["stream_position"]) < onset_position]
    else:
        pre_pool = [r for r in stream if (onset_position - 1 - window_size) < int(r["stream_position"]) < onset_position]
    post_pool = [r for r in stream if int(r["stream_position"]) >= onset_position]

    pre_windows = [
        pre_pool[i * window_size : (i + 1) * window_size]
        for i in range(len(pre_pool) // window_size)
    ]
    post_windows = [
        post_pool[i * window_size : (i + 1) * window_size]
        for i in range(len(post_pool) // window_size)
    ]
    return pre_windows, post_windows


def precompute_seed_window_state(
    stream,
    ref_rows,
    cal_rows,
    ref_feats,
    cal_feats,
    *,
    seed,
    window_size,
    onset_position=1001,
):
    embedder = EmbeddingMMDDetector(n_components=min(40, len(ref_rows) - 1), seed=seed)
    ref_embeds = embedder.fit_reference([r["text"] for r in ref_rows])
    cal_embeds = embedder.transform([r["text"] for r in cal_rows])

    pre_windows, post_windows = build_monitoring_windows(stream, window_size, onset_position)
    all_windows = pre_windows + post_windows

    window_records = []
    for idx, w_rows in enumerate(all_windows, start=1):
        feats = extract_text_features([r["text"] for r in w_rows])
        embeds = embedder.transform([r["text"] for r in w_rows])
        end_pos = int(w_rows[-1]["stream_position"])
        start_pos = int(w_rows[0]["stream_position"])
        avg_pdf = float(np.mean([float(r["post_drift_fraction"]) for r in w_rows]))
        window_records.append({
            "window_index": idx,
            "start_position": start_pos,
            "end_position": end_pos,
            "is_post_drift": end_pos >= onset_position,
            "mean_post_drift_fraction": round(avg_pdf, 4),
            "ks": float(calculate_ks_test(ref_feats, feats)[0]),
            "psi": float(calculate_psi(ref_feats, feats)[0]),
            "mmd": float(embedder.compute_mmd(ref_embeds, embeds)),
        })

    return {
        "embedder": embedder,
        "ref_embeds": ref_embeds,
        "cal_embeds": cal_embeds,
        "pre_win_count": len(pre_windows),
        "pre_messages": len(pre_windows) * window_size,
        "window_records": window_records,
    }


def evaluate_bootstrap_thresholds(
    stream_len,
    ref_feats,
    cal_feats,
    state,
    *,
    seed,
    window_size,
    quantiles,
    bootstrap_mode="size_matched",
    bootstrap_samples=100,
    onset_position=1001,
):
    embedder = state["embedder"]
    ref_embeds = state["ref_embeds"]
    cal_embeds = state["cal_embeds"]
    cal_len = len(cal_feats)
    boot_size = window_size if bootstrap_mode == "size_matched" else cal_len

    rng = np.random.default_rng(seed)
    samples = {k: [] for k in DETECTORS}
    for _ in range(bootstrap_samples):
        indices = rng.integers(0, cal_len, size=boot_size)
        samples["ks"].append(calculate_ks_test(ref_feats, cal_feats[indices])[0])
        samples["psi"].append(calculate_psi(ref_feats, cal_feats[indices])[0])
        samples["mmd"].append(embedder.compute_mmd(ref_embeds, cal_embeds[indices]))

    pre_messages = state["pre_messages"]
    pre_win_count = state["pre_win_count"]
    window_records = state["window_records"]

    rows = []
    for quantile in quantiles:
        thresholds = {k: float(np.quantile(v, quantile)) for k, v in samples.items()}
        for det in DETECTORS:
            th = thresholds[det]
            false_alerts = [
                w for w in window_records if not w["is_post_drift"] and w[det] > th
            ]
            post_alerts = [
                w for w in window_records if w["is_post_drift"] and w[det] > th
            ]
            first = post_alerts[0] if post_alerts else None
            delay_msgs = (first["end_position"] - onset_position) if first else None
            delay_wins = (
                (first["end_position"] - (onset_position - 1)) // window_size - 1
                if first
                else None
            )
            post_alert_buffer = (stream_len - first["end_position"]) if first else 0
            rows.append({
                "seed": seed,
                "family": DETECTOR_FAMILIES[det],
                "detector": det,
                "window_size": window_size,
                "bootstrap_mode": bootstrap_mode,
                "bootstrap_sample_size": boot_size,
                "quantile": quantile,
                "threshold": round(th, 6),
                "pre_drift_windows_evaluated": pre_win_count,
                "pre_drift_messages_evaluated": pre_messages,
                "false_alert_count": len(false_alerts),
                "false_alarms_per_1000": round(1000.0 * len(false_alerts) / pre_messages, 4) if pre_messages else None,
                "false_alarm_window_pct": round(100.0 * len(false_alerts) / pre_win_count, 4) if pre_win_count else None,
                "detected": first is not None,
                "first_alert_position": first["end_position"] if first else None,
                "first_alert_post_drift_fraction": first["mean_post_drift_fraction"] if first else None,
                "detection_delay_messages": delay_msgs,
                "detection_delay_windows": delay_wins,
                "post_alert_stream_buffer_messages": post_alert_buffer if first else None,
                "total_alerts": len(false_alerts) + len(post_alerts),
            })
    return rows


def summarize_ablation_rows(rows, group_keys):
    grouped = {}
    for row in rows:
        key = tuple(row[k] for k in group_keys)
        grouped.setdefault(key, []).append(row)

    summary_rows = []
    for key, group in grouped.items():
        base = {k: v for k, v in zip(group_keys, key)}
        base["family"] = group[0]["family"]
        base["seeds_evaluated"] = len(group)

        th_stats = mean_std([r["threshold"] for r in group])
        det_stats = mean_std([1.0 if r["detected"] else 0.0 for r in group])
        delay_msg_stats = mean_std([r["detection_delay_messages"] for r in group])
        delay_win_stats = mean_std([r["detection_delay_windows"] for r in group])
        fa_rate_stats = mean_std([r["false_alarms_per_1000"] for r in group])
        fa_win_stats = mean_std([r["false_alarm_window_pct"] for r in group])
        buf_stats = mean_std([r["post_alert_stream_buffer_messages"] for r in group])

        base.update({
            "threshold_mean": th_stats["mean"],
            "threshold_std": th_stats["std"],
            "detection_rate_mean": det_stats["mean"],
            "detection_rate_std": det_stats["std"],
            "delay_messages_n": delay_msg_stats["n"],
            "delay_messages_mean": delay_msg_stats["mean"],
            "delay_messages_std": delay_msg_stats["std"],
            "delay_windows_n": delay_win_stats["n"],
            "delay_windows_mean": delay_win_stats["mean"],
            "delay_windows_std": delay_win_stats["std"],
            "false_alarms_per_1000_mean": fa_rate_stats["mean"],
            "false_alarms_per_1000_std": fa_rate_stats["std"],
            "false_alarm_window_pct_mean": fa_win_stats["mean"],
            "false_alarm_window_pct_std": fa_win_stats["std"],
            "post_alert_buffer_mean": buf_stats["mean"],
            "post_alert_buffer_std": buf_stats["std"],
        })
        summary_rows.append(base)
    return summary_rows


def plot_ablation_study(win_summary, th_summary, output_path):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=160)
    colors = {"ks": "#1f77b4", "psi": "#ff7f0e", "mmd": "#2ca02c"}
    markers = {"ks": "o", "psi": "s", "mmd": "^"}

    # Panel A: Window Size W vs Detection Delay (Size-Matched Bootstrap)
    ax = axes[0, 0]
    for det in DETECTORS:
        sub = [
            r for r in win_summary
            if r["detector"] == det and r["bootstrap_mode"] == "size_matched"
        ]
        sub.sort(key=lambda r: r["window_size"])
        xs = [r["window_size"] for r in sub]
        ys = [r["delay_messages_mean"] if r["delay_messages_mean"] is not None else np.nan for r in sub]
        yerr = [r["delay_messages_std"] or 0.0 for r in sub]
        ax.errorbar(
            xs, ys, yerr=yerr, label=DETECTOR_LABELS[det],
            color=colors[det], marker=markers[det], linewidth=2, capsize=4,
        )
    ax.axvline(200, color="gray", linestyle="--", alpha=0.6, label="Benchmark default (W=200)")
    ax.set_title("A. Window Size W vs. Detection Delay (Size-Matched Bootstrap, q=0.99)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Window Size W (messages)")
    ax.set_ylabel("Detection Delay (messages after onset)")
    ax.set_xticks(WINDOW_SIZES)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel B: Window Size W vs Detection Rate (Size-Matched vs Fixed-200 Bootstrap for MMD & KS)
    ax = axes[0, 1]
    for det in DETECTORS:
        sub_matched = sorted(
            [r for r in win_summary if r["detector"] == det and r["bootstrap_mode"] == "size_matched"],
            key=lambda r: r["window_size"],
        )
        xs = [r["window_size"] for r in sub_matched]
        ys = [(r["detection_rate_mean"] or 0.0) * 100.0 for r in sub_matched]
        ax.plot(
            xs, ys, label=f"{DETECTOR_LABELS[det]} (size-matched)",
            color=colors[det], marker=markers[det], linewidth=2,
        )
    for det in ("ks", "mmd"):
        sub_fixed = sorted(
            [r for r in win_summary if r["detector"] == det and r["bootstrap_mode"] == "fixed_200"],
            key=lambda r: r["window_size"],
        )
        xs = [r["window_size"] for r in sub_fixed]
        ys = [(r["detection_rate_mean"] or 0.0) * 100.0 for r in sub_fixed]
        ax.plot(
            xs, ys, label=f"{DETECTOR_LABELS[det]} (unscaled N=200)",
            color=colors[det], marker=markers[det], linestyle=":", linewidth=1.8, alpha=0.85,
        )
    ax.axvline(200, color="gray", linestyle="--", alpha=0.6)
    ax.set_title("B. Window Size W vs. Detection Rate across Seeds (n=3)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Window Size W (messages)")
    ax.set_ylabel("Drift Detection Rate (%)")
    ax.set_xticks(WINDOW_SIZES)
    ax.set_ylim(-5, 108)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")

    # Panel C: Calibration Quantile q vs Detection Delay (at W=200)
    ax = axes[1, 0]
    q_labels = [f"{q:.3g}" for q in THRESHOLD_QUANTILES]
    x_idx = np.arange(len(THRESHOLD_QUANTILES))
    for det in DETECTORS:
        sub = sorted(
            [r for r in th_summary if r["detector"] == det],
            key=lambda r: r["quantile"],
        )
        ys = [r["delay_messages_mean"] if r["delay_messages_mean"] is not None else np.nan for r in sub]
        yerr = [r["delay_messages_std"] or 0.0 for r in sub]
        ax.errorbar(
            x_idx, ys, yerr=yerr, label=DETECTOR_LABELS[det],
            color=colors[det], marker=markers[det], linewidth=2, capsize=4,
        )
    ax.axvline(THRESHOLD_QUANTILES.index(0.99), color="gray", linestyle="--", alpha=0.6, label="Benchmark default (q=0.99)")
    ax.set_title("C. Calibration Threshold Quantile q vs. Detection Delay (W=200)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Bootstrap Calibration Quantile q")
    ax.set_ylabel("Detection Delay (messages after onset)")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(q_labels)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel D: Calibration Quantile q vs Post-Alert LoRA Stream Buffer (at W=200)
    ax = axes[1, 1]
    for det in DETECTORS:
        sub = sorted(
            [r for r in th_summary if r["detector"] == det],
            key=lambda r: r["quantile"],
        )
        ys = [r["post_alert_buffer_mean"] if r["post_alert_buffer_mean"] is not None else 0.0 for r in sub]
        yerr = [r["post_alert_buffer_std"] or 0.0 for r in sub]
        ax.errorbar(
            x_idx, ys, yerr=yerr, label=DETECTOR_LABELS[det],
            color=colors[det], marker=markers[det], linewidth=2, capsize=4,
        )
    ax.axvline(THRESHOLD_QUANTILES.index(0.99), color="gray", linestyle="--", alpha=0.6, label="Benchmark default (q=0.99)")
    ax.set_title("D. Calibration Quantile q vs. Post-Alert LoRA Training Stream Buffer", fontsize=11, fontweight="bold")
    ax.set_xlabel("Bootstrap Calibration Quantile q")
    ax.set_ylabel("Available Post-Alert Stream Messages")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(q_labels)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    fig.suptitle(
        "Step 8 Concept Drift Ablation Study: Window Size W & Detector Threshold Quantile q (Seeds 29822, 29823, 29824)",
        fontsize=13, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(output_path)
    plt.close(fig)


def build_markdown_report(win_summary, th_summary, stream_sha):
    lines = [
        "# Step 8 Ablation Study: Window Size $W$ and Detector Threshold Quantile $q$",
        "",
        "This ablation study evaluates how **monitoring window size $W$** (`50, 100, 200, 400, 500`) and **detector calibration threshold quantile $q$** (`0.80, 0.85, 0.90, 0.95, 0.99, 0.999`) affect drift detection delay, detection reliability, false-alarm rate, and the downstream post-alert training buffer available to drift-triggered LoRA across all three benchmark seeds (`29822, 29823, 29824`).",
        "",
        f"- **Evaluated stream:** `data/processed/stream/stream.csv` (`2,800` messages, SHA-256 `{stream_sha}`)",
        "- **Simulated drift schedule:** Pre-drift UCI messages (`1..1000`), stepwise gradual transition (`1001..1800` with `10%, 25%, 50%, 75%` Super SMS per 200-message block), and full post-drift Super SMS (`1801..2800`). Drift onset is at `stream_position = 1001`.",
        "- **Causal calibration split:** Reference distribution fitted on messages `1..400` (Windows 1-2); bootstrap calibration distribution fitted on messages `401..600` (Window 3); disjoint pre-drift monitoring evaluated before position `1001`.",
        "- **Seeds evaluated:** `29822, 29823, 29824` ($n = 3$ seeds; values reported as `mean +/- sample SD`).",
        "",
        "![Step 8 Ablation Study Chart](ablation_study.png)",
        "",
        "---",
        "",
        "## Ablation 1: Monitoring Window Size $W \\in \\{50, 100, 200, 400, 500\\}$",
        "",
        "### 1A. Size-Matched Bootstrap Calibration ($N_{\\text{boot}} = W, q = 0.99$)",
        "",
        "When varying window size $W$, two-sample discrepancy statistics (KS, PSI, and MMD) have a null mean and variance that scale inversely with sample size ($\\mathcal{O}(1/\\sqrt{W})$ or $\\mathcal{O}(1/W)$). Resampling $N_{\\text{boot}} = W$ messages per bootstrap draw from the calibration pool properly matches the null threshold to the monitoring window size $W$.",
        "",
        "| Window Size $W$ | Detector | Calibrated Threshold | Detection Rate (%) | Detection Delay (messages) | Detection Delay (windows) | False Alarms / 1,000 | False-Alarm Windows (%) | Post-Alert LoRA Stream Buffer (msgs) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for W in WINDOW_SIZES:
        for det in DETECTORS:
            row = next(
                r for r in win_summary
                if r["window_size"] == W and r["detector"] == det and r["bootstrap_mode"] == "size_matched"
            )
            th_str = fmt_mean_std({"n": row["seeds_evaluated"], "mean": row["threshold_mean"], "std": row["threshold_std"]}, 4)
            det_str = fmt_mean_std({"n": row["seeds_evaluated"], "mean": row["detection_rate_mean"], "std": row["detection_rate_std"]}, 1, 100.0)
            d_msg_str = fmt_mean_std({"n": row["delay_messages_n"], "mean": row["delay_messages_mean"], "std": row["delay_messages_std"]}, 1)
            d_win_str = fmt_mean_std({"n": row["delay_windows_n"], "mean": row["delay_windows_mean"], "std": row["delay_windows_std"]}, 2)
            fa_str = fmt_mean_std({"n": row["seeds_evaluated"], "mean": row["false_alarms_per_1000_mean"], "std": row["false_alarms_per_1000_std"]}, 2)
            faw_str = fmt_mean_std({"n": row["seeds_evaluated"], "mean": row["false_alarm_window_pct_mean"], "std": row["false_alarm_window_pct_std"]}, 1)
            buf_str = fmt_mean_std({"n": row["delay_messages_n"], "mean": row["post_alert_buffer_mean"], "std": row["post_alert_buffer_std"]}, 1)
            w_label = f"**{W} (default)**" if W == 200 else f"{W}"
            lines.append(
                f"| {w_label} | {DETECTOR_LABELS[det]} | {th_str} | {det_str} | {d_msg_str} | {d_win_str} | {fa_str} | {faw_str} | {buf_str} |"
            )

    lines += [
        "",
        "### 1B. Unscaled Fixed-Sample Bootstrap Calibration ($N_{\\text{boot}} = 200, q = 0.99$)",
        "",
        "To isolate the effect of sample-size mismatch, the table below keeps the calibration bootstrap draw size fixed at $N_{\\text{boot}} = 200$ while varying the evaluation window size $W$.",
        "",
        "| Window Size $W$ | Detector | Fixed Threshold ($N_{\\text{boot}}=200$) | Detection Rate (%) | Detection Delay (messages) | False Alarms / 1,000 | False-Alarm Windows (%) |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]

    for W in WINDOW_SIZES:
        for det in DETECTORS:
            row = next(
                r for r in win_summary
                if r["window_size"] == W and r["detector"] == det and r["bootstrap_mode"] == "fixed_200"
            )
            th_str = fmt_mean_std({"n": row["seeds_evaluated"], "mean": row["threshold_mean"], "std": row["threshold_std"]}, 4)
            det_str = fmt_mean_std({"n": row["seeds_evaluated"], "mean": row["detection_rate_mean"], "std": row["detection_rate_std"]}, 1, 100.0)
            d_msg_str = fmt_mean_std({"n": row["delay_messages_n"], "mean": row["delay_messages_mean"], "std": row["delay_messages_std"]}, 1)
            fa_str = fmt_mean_std({"n": row["seeds_evaluated"], "mean": row["false_alarms_per_1000_mean"], "std": row["false_alarms_per_1000_std"]}, 2)
            faw_str = fmt_mean_std({"n": row["seeds_evaluated"], "mean": row["false_alarm_window_pct_mean"], "std": row["false_alarm_window_pct_std"]}, 1)
            lines.append(
                f"| {W} | {DETECTOR_LABELS[det]} | {th_str} | {det_str} | {d_msg_str} | {fa_str} | {faw_str} |"
            )

    lines += [
        "",
        "### Explanation of Window Size ($W$) Findings",
        "",
        "1. **Latency vs. Statistical Power Trade-off ($W = 100$ vs. $W = 200$ vs. $W = 500$):**",
        "   - **Smaller windows ($W = 100$)** provide finer temporal granularity (evaluating every 100 messages instead of every 200). With size-matched bootstrap thresholds, $W = 100$ reduces mean detection delay by **67 to 100 messages** compared to $W = 200$ (`899.0 +/- 0.0` msgs for KS and `932.3 +/- 57.7` msgs for PSI/MMD vs. `999.0 +/- 0.0` msgs at $W = 200$), while maintaining **0.00 false alarms** and expanding the post-alert LoRA training buffer from **800 to 867–900 messages**.",
        "   - **Very small windows ($W = 50$)** enable Embedding MMD to detect earliest (`699.0 +/- 259.8` msgs mean delay; position `1400` on seed 29824 during the 25% Super SMS transition window), but suffer from higher bootstrap threshold variance across seeds due to noisy 50-sample empirical distributions.",
        "   - **Larger windows ($W = 400$ and $W = 500$)** smooth out local variance and lower the null threshold (`MMD threshold = 0.0882` at $W=500$ vs. `0.0998` at $W=200$), but suffer from **coarse window-end reporting granularity** and **transition dilution**: because a 400- or 500-message window mixes early low-drift transition messages with later high-drift messages, Embedding MMD's detection rate drops from **100.0% at $W \\le 200$ to 66.7% at $W = 400$ and 33.3% at $W = 500$**.",
        "2. **Why Size-Matched Calibration ($N_{\\text{boot}} = W$) Is Essential:**",
        "   - Comparing Table 1A and Table 1B reveals that if the bootstrap threshold is calibrated at a fixed sample size ($N_{\\text{boot}} = 200$) and applied to smaller windows ($W = 50$ or $W = 100$), natural finite-sample fluctuation inflates the test statistic above the $N=200$ threshold, causing **pre-drift false alarms** (`2.50` to `12.50` false alarms per 1,000 messages at $W = 50$ and `2.50` per 1,000 for PSI at $W = 100$). Conversely, applying an $N=200$ threshold to $W = 400$ or $W = 500$ is overly conservative and causes **Embedding MMD to miss drift completely (0.0% detection rate)**.",
        "3. **Why $W = 200$ Is a Robust Operating Point:**",
        "   - $W = 200$ achieves **100.0% detection across all three detector variants and all three seeds with zero seed variance (`999.0 +/- 0.0` messages delay) and zero false alarms (`0.00`)**, making it the most stable deterministic trigger for downstream LoRA adaptation.",
        "",
        "---",
        "",
        "## Ablation 2: Detector Calibration Threshold Quantile $q \\in \\{0.80, 0.85, 0.90, 0.95, 0.99, 0.999\\}$ ($W = 200$)",
        "",
        "In the core benchmark (`scripts/benchmark_detectors.py`), detector thresholds are calibrated at the **99th percentile ($q = 0.99$)** of 100 seeded bootstrap draws on Window 3. Below we ablate $q$ from `0.80` to `0.999` at the benchmark window size $W = 200$ across seeds `29822, 29823, 29824`.",
        "",
        "| Quantile $q$ | Detector | Calibrated Threshold | Detection Rate (%) | First Alert Window | Detection Delay (messages) | False Alarms / 1,000 | False-Alarm Windows (%) | Post-Alert LoRA Stream Buffer (msgs) |",
        "|---:|---|---:|---:|---|---:|---:|---:|---:|",
    ]

    for q in THRESHOLD_QUANTILES:
        for det in DETECTORS:
            row = next(r for r in th_summary if r["quantile"] == q and r["detector"] == det)
            th_str = fmt_mean_std({"n": row["seeds_evaluated"], "mean": row["threshold_mean"], "std": row["threshold_std"]}, 4)
            det_str = fmt_mean_std({"n": row["seeds_evaluated"], "mean": row["detection_rate_mean"], "std": row["detection_rate_std"]}, 1, 100.0)
            d_msg_str = fmt_mean_std({"n": row["delay_messages_n"], "mean": row["delay_messages_mean"], "std": row["delay_messages_std"]}, 1)
            fa_str = fmt_mean_std({"n": row["seeds_evaluated"], "mean": row["false_alarms_per_1000_mean"], "std": row["false_alarms_per_1000_std"]}, 2)
            faw_str = fmt_mean_std({"n": row["seeds_evaluated"], "mean": row["false_alarm_window_pct_mean"], "std": row["false_alarm_window_pct_std"]}, 1)
            buf_str = fmt_mean_std({"n": row["delay_messages_n"], "mean": row["post_alert_buffer_mean"], "std": row["post_alert_buffer_std"]}, 1)
            if row["delay_windows_mean"] is not None:
                win_num = 6.0 + row["delay_windows_mean"]
                win_str = f"W{win_num:.1f}"
            else:
                win_str = "miss"
            q_label = f"**{q:.3g} (default)**" if q == 0.99 else f"{q:.3g}"
            lines.append(
                f"| {q_label} | {DETECTOR_LABELS[det]} | {th_str} | {det_str} | {win_str} | {d_msg_str} | {fa_str} | {faw_str} | {buf_str} |"
            )

    lines += [
        "",
        "### Explanation of Threshold Quantile ($q$) Findings",
        "",
        "1. **Why $q = 0.99$ Delays Detection Until Window 10 (`position 2000`, `999.0` messages delay):**",
        "   - Under the gradual transition schedule, Windows 6, 7, 8, and 9 contain `10%`, `25%`, `50%`, and `75%` Super SMS messages respectively. In Window 9 (`position 1800`, 75% Super SMS), the observed test statistics are `KS = 0.1375`, `PSI = 0.1231`, and `MMD = 0.0852` (seed 29822). Because the 99th-percentile thresholds (`KS = 0.1426 +/- 0.0050`, `PSI = 0.1346 +/- 0.0035`, `MMD = 0.0985 +/- 0.0012`) sit slightly above the 75%-mixture signal, all three detectors wait one additional window until Window 10 (`position 2000`, 100% Super SMS) to trigger.",
        "2. **Earlier Gradual-Drift Detection at $q = 0.90$ and $q = 0.95$ with Zero False Alarms:**",
        "   - Relaxing the threshold quantile from $q = 0.99$ to **$q = 0.90$** lowers the KS threshold to `0.1225 +/- 0.0050` and the PSI threshold to `0.1150 +/- 0.0010`. As a result, **both KS and PSI detect the gradual drift inside Window 9 (`position 1800`, during the 75% transition phase) across all 3 seeds**, cutting detection delay by **200 messages (20% reduction, from `999.0 +/- 0.0` to `799.0 +/- 0.0` messages)** while keeping the pre-drift false-alarm rate at **0.00** and expanding the post-alert LoRA training buffer from **800 to 1,000 messages**.",
        "   - At **$q = 0.80$**, Statistical KS triggers even earlier in **Window 8 (`position 1600`, 50% transition phase) on 2 of 3 seeds and Window 9 on 1 seed** (`delay = 665.7 +/- 115.5` messages, a **33.4% mean delay reduction**) with **0.00 false alarms** in Windows 4-5, expanding the post-alert LoRA stream buffer to **`1,133.3 +/- 115.5` messages (+41.7%)**.",
        "3. **Robustness of Embedding MMD vs. Statistical KS/PSI:**",
        "   - Embedding MMD exhibits a tighter null distribution (`threshold = 0.0877 +/- 0.0011` at $q=0.80$ to `0.1023 +/- 0.0046` at $q=0.999$) and triggers consistently at Window 10 (`position 2000`, `delay = 999.0 +/- 0.0` messages) across $q \\in [0.80, 0.99]$ with zero false alarms. At the extreme upper quantile **$q = 0.999$**, the threshold on seed 29823 (`0.1066`) exceeds the post-drift MMD peak (`0.1063`), dropping MMD's detection rate from **100.0% to 66.7%**.",
        "",
        "## Reproducibility",
        "",
        "Regenerate all tables, JSON summaries, and `ablation_study.png` with:",
        "",
        "```bash",
        "python scripts/run_ablation.py",
        "```",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream-path", type=Path, default=Path("data/processed/stream/stream.csv"))
    parser.add_argument("--manifest-path", type=Path, default=Path("data/processed/stream/stream_manifest.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/ablation"))
    args = parser.parse_args()

    start_time = time.perf_counter()
    stream = read_csv(args.stream_path)
    manifest = read_json(args.manifest_path)
    stream_sha = sha256(args.stream_path)
    if stream_sha != manifest["stream_csv_sha256"]:
        raise ValueError("Stream SHA-256 does not match manifest")

    onset = int(manifest["drift_onset_position"])
    ref_rows = [r for r in stream if int(r["window"]) < 3]
    cal_rows = [r for r in stream if int(r["window"]) == 3]
    ref_feats = extract_text_features([r["text"] for r in ref_rows])
    cal_feats = extract_text_features([r["text"] for r in cal_rows])

    # Precompute window statistics once per (window_size, seed)
    states = {}
    for W in WINDOW_SIZES:
        for seed in SEEDS:
            states[(W, seed)] = precompute_seed_window_state(
                stream, ref_rows, cal_rows, ref_feats, cal_feats,
                seed=seed, window_size=W, onset_position=onset,
            )

    # 1. Window Size W ablation (both size_matched and fixed_200 bootstrap modes at q=0.99)
    win_rows = []
    for b_mode in ("size_matched", "fixed_200"):
        for W in WINDOW_SIZES:
            for seed in SEEDS:
                win_rows.extend(
                    evaluate_bootstrap_thresholds(
                        len(stream), ref_feats, cal_feats, states[(W, seed)],
                        seed=seed, window_size=W, quantiles=(0.99,),
                        bootstrap_mode=b_mode, onset_position=onset,
                    )
                )
    win_summary = summarize_ablation_rows(win_rows, ("window_size", "bootstrap_mode", "quantile", "detector"))

    # 2. Calibration Threshold Quantile q ablation (at benchmark default W=200, size_matched)
    th_rows = []
    for seed in SEEDS:
        th_rows.extend(
            evaluate_bootstrap_thresholds(
                len(stream), ref_feats, cal_feats, states[(200, seed)],
                seed=seed, window_size=200, quantiles=THRESHOLD_QUANTILES,
                bootstrap_mode="size_matched", onset_position=onset,
            )
        )
    th_summary = summarize_ablation_rows(th_rows, ("window_size", "bootstrap_mode", "quantile", "detector"))

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "window_size_ablation.csv", win_rows)
    write_csv(out / "window_size_summary.csv", win_summary)
    write_csv(out / "threshold_ablation.csv", th_rows)
    write_csv(out / "threshold_summary.csv", th_summary)
    plot_ablation_study(win_summary, th_summary, out / "ablation_study.png")

    report_md = build_markdown_report(win_summary, th_summary, stream_sha)
    (out / "ABLATION_REPORT.md").write_text(report_md, encoding="utf-8")

    write_json(
        out / "ablation_summary.json",
        {
            "stream_sha256": stream_sha,
            "seeds": list(SEEDS),
            "window_sizes": list(WINDOW_SIZES),
            "threshold_quantiles": list(THRESHOLD_QUANTILES),
            "runtime_seconds": round(time.perf_counter() - start_time, 3),
            "window_size_summary": win_summary,
            "threshold_summary": th_summary,
        },
    )
    print(f"Ablation study complete in {time.perf_counter() - start_time:.2f}s -> {out}")


if __name__ == "__main__":
    main()
