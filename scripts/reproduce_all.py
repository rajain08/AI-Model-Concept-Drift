"""Run reproduction steps 2-10 and compare the results with the committed ones.

Usage (from the repository root, with the virtual environment active):

    python scripts/reproduce_all.py                  # everything (~1.5 hours)
    python scripts/reproduce_all.py --skip lora benchmark   # no GPU needed
    python scripts/reproduce_all.py --only drift ablation   # rerun some steps

Outputs go to results/reproduction/, so committed results are never
overwritten. The script ends with a PASS/FAIL table, also saved as
results/reproduction/REPORT.md together with the computer, Python, package
and Ollama versions used.
"""

import argparse
import csv
import json
import os
import platform
import shutil
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3.2:3b"
OLLAMA_VERSION = "0.40.19"  # version of the verified 34/34 run
HF_REVISION = "d4446454d87d51aa42e1fb174f25acc5f8762331"
RELEASES = "https://github.com/rajain08/AI-Model-Concept-Drift/releases/download"
BENCH_SEEDS = (29822, 29823, 29824)

# SHA-256 of adapter_model.pt inside each release ZIP (from the release notes).
ADAPTER_SHA256 = {
    "v1.0": "1059cab2c560a7033f1b98b564aed9e285daf6468b5a52bbdebde8b848f7ab47",
    29822: "2d2072d8a3c3c675ddb71eb7b1e42af4d17398a43680449c70e2935a261eeba5",
    29823: "f0f12163cbc1b56b1ecccc9e99ff34ea64086c6569ae08582268497c54a9de27",
    29824: "9086d8fd836cad6a3c46ed4bfa33ad8db0b7663dafd9378e6dd03b7dd96fc280",
}

# SHA-256 of the v1.2-failure-analysis-data release files (from the release notes).
FAILURE_DATA_SHA256 = {
    "processed.zip": "2559e54b2fdc32031bf36e78210b074a25a7b0594250faba9c4644410a2fcdc1",
    "predictions_data.zip": "110b10ac4eef2a6521774c06c96e99476718ddd85a5202848aa497cf2305009d",
}

# Model outputs vary slightly across hardware; deterministic steps must match exactly.
F1_TOLERANCE = 0.01  # 1 percentage point
SSL_TIP = ('Python could not verify the SSL certificate. If you installed Python from python.org '
           'on a Mac, run: open "/Applications/Python 3.12/Install Certificates.command"')

STEPS = ("env", "data", "baseline", "windows", "drift", "lora", "benchmark", "ablation", "failure")
STEP_TITLES = {
    "env": "0. Environment",
    "data": "2. Data",
    "baseline": "4. Baseline",
    "windows": "5. Window baseline",
    "drift": "6. Drift detection",
    "lora": "7. LoRA adapter",
    "benchmark": "8. Benchmark adapters",
    "ablation": "9. Ablation study",
    "failure": "10. Failure analysis",
}


class Reproduction:
    def __init__(self, out_dir: Path):
        self.out = out_dir
        self.out.mkdir(parents=True, exist_ok=True)
        self.log = (self.out / "run.log").open("w", encoding="utf-8")
        self.checks: list[dict] = []
        self.durations: dict[str, float] = {}
        self.environment: dict = {}

    # ---------- helpers ----------
    def say(self, text: str = "") -> None:
        print(text, flush=True)
        self.log.write(text + "\n")
        self.log.flush()

    def check(self, step: str, name: str, got, expected, status: str) -> None:
        if isinstance(got, tuple):
            got, expected = " / ".join(map(str, got)), " / ".join(map(str, expected))
        self.checks.append({"step": STEP_TITLES[step], "check": name, "got": str(got),
                            "expected": str(expected), "status": status})
        self.say(f"  [{status}] {name}: got {got} (expected {expected})")

    def close_check(self, step: str, name: str, got: float, expected: float, tolerance: float = F1_TOLERANCE) -> None:
        diff = abs(got - expected)
        status = "PASS" if diff <= tolerance else "FAIL"
        got_text, expected_text = f"{got:.2%}", f"{expected:.2%}"
        if got_text != expected_text:
            expected_text += f", off by {diff * 100:.2f} points, limit {tolerance * 100:.1f}"
        self.check(step, name, got_text, expected_text, status)

    def run_script(self, *args: str) -> None:
        command = [sys.executable, *args]
        self.say(f"$ python {' '.join(args)}")
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            self.log.write(line)
        if process.wait() != 0:
            raise RuntimeError(f"command failed with exit code {process.returncode}: python {' '.join(args)}")

    @staticmethod
    def read_json(path: Path):
        with path.open(encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def read_rows(path: Path) -> list[dict]:
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    @staticmethod
    def ollama(path: str, payload: dict | None = None, timeout: float | None = 10):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(OLLAMA_URL + path, data=data,
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)

    def download(self, url: str, target: Path) -> Path:
        if target.exists():
            self.say(f"Using existing {target.relative_to(ROOT)}")
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        self.say(f"Downloading {url}")
        partial = target.with_suffix(".part")
        try:
            urllib.request.urlretrieve(url, partial)
        except urllib.error.URLError as error:
            if not isinstance(error.reason, ssl.SSLCertVerificationError):
                raise
            # Python from python.org on macOS has no certificates until
            # "Install Certificates.command" is run; curl uses the system ones.
            self.say(f"  {SSL_TIP}")
            curl = shutil.which("curl")
            if curl is None:
                raise RuntimeError(f"Download failed (SSL certificate). {SSL_TIP}") from error
            self.say("  Retrying the download with curl...")
            subprocess.run([curl, "-fsSL", "-o", str(partial), url], check=True)
        partial.replace(target)
        return target

    # ---------- steps ----------
    def step_env(self, args) -> None:
        env = {
            "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "os": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor() or "unknown",
            "python": platform.python_version(),
        }
        try:
            import psutil
            env["ram_gb"] = round(psutil.virtual_memory().total / 1024**3, 1)
        except ImportError:
            pass
        try:
            import torch
            env["torch"] = torch.__version__
            if torch.cuda.is_available():
                env["accelerator"] = f"cuda ({torch.cuda.get_device_name(0)})"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                env["accelerator"] = "mps (Apple Silicon)"
            else:
                env["accelerator"] = "cpu"
        except ImportError:
            env["accelerator"] = "unknown (torch not installed)"
        self.environment = env
        for key, value in env.items():
            self.say(f"  {key}: {value}")

        mismatches = []
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
            line = line.split("#")[0].strip()
            if "==" not in line:
                continue
            name, pinned = (part.strip() for part in line.split("=="))
            try:
                installed = metadata.version(name)
            except metadata.PackageNotFoundError:
                installed = "missing"
            if installed.split("+")[0] != pinned:
                mismatches.append(f"{name} {installed} (pinned {pinned})")
        self.check("env", "Packages match requirements.txt",
                   "all match" if not mismatches else "; ".join(mismatches), "all match",
                   "PASS" if not mismatches else "WARN")
        if "torch" in "".join(mismatches) and env.get("accelerator", "").startswith("cuda"):
            self.say("  (A CUDA build of torch is expected to differ from the Mac pin.)")
        (self.out / "environment.json").write_text(json.dumps(env, indent=2) + "\n", encoding="utf-8")

    def step_data(self, args) -> None:
        self.run_script("scripts/run_data_pipeline.py")
        processed = ROOT / "data" / "processed"
        for name, file, expected in (("UCI", "uci_messages.csv", (3096, 1031, 1031)),
                                     ("Super SMS", "super_messages.csv", (6000, 2000, 2000))):
            rows = self.read_rows(processed / file)
            got = tuple(sum(r["split"] == s for r in rows) for s in ("train", "val", "test"))
            self.check("data", f"{name} train/val/test rows", got, expected,
                       "PASS" if got == expected else "FAIL")
        from benchmark_common import sha256
        expected_hash = self.read_json(RESULTS / "lora_fine_tuning" / "metrics.json")["stream_sha256"]
        got_hash = sha256(processed / "stream" / "stream.csv")
        self.check("data", "Stream SHA-256", got_hash[:12] + "...", expected_hash[:12] + "...",
                   "PASS" if got_hash == expected_hash else "FAIL")

    def ensure_ollama(self) -> None:
        try:
            version = self.ollama("/api/version")["version"]
        except OSError as error:
            raise RuntimeError("Ollama is not running. Open the Ollama app (or run `ollama serve`) "
                               "and try again.") from error
        models = {m["name"]: m for m in self.ollama("/api/tags")["models"]}
        if OLLAMA_MODEL not in models:
            self.say(f"Pulling {OLLAMA_MODEL} (2.0 GB)...")
            self.ollama("/api/pull", {"model": OLLAMA_MODEL, "stream": False}, timeout=None)
            models = {m["name"]: m for m in self.ollama("/api/tags")["models"]}
        digest = models[OLLAMA_MODEL]["digest"]
        first_check = "ollama" not in self.environment
        self.environment.update({"ollama": version, "ollama_model_digest": digest})
        (self.out / "environment.json").write_text(json.dumps(self.environment, indent=2) + "\n", encoding="utf-8")
        self.say(f"  Ollama {version}, {OLLAMA_MODEL} digest {digest[:12]}")
        if first_check and version != OLLAMA_VERSION:
            self.say(f"  NOTE: the verified run used Ollama {OLLAMA_VERSION}. Other versions can give "
                     "slightly different baseline results. To install it: "
                     f"https://github.com/ollama/ollama/releases/tag/v{OLLAMA_VERSION}")

    def step_baseline(self, args) -> None:
        self.ensure_ollama()
        out = self.out / "baseline"
        self.run_script("scripts/evaluate_baseline.py", "--output-dir", str(out))
        got = self.read_json(out / "metrics.json")["results"]
        expected = self.read_json(RESULTS / "baseline_full" / "metrics.json")["results"]
        for key, label in (("uci", "UCI"), ("super_sms", "Super SMS")):
            self.close_check("baseline", f"{label} spam F1", got[key]["f1"], expected[key]["f1"])
            self.close_check("baseline", f"{label} accuracy", got[key]["accuracy"], expected[key]["accuracy"])

    def step_windows(self, args) -> None:
        self.ensure_ollama()
        out = self.out / "window_baseline"
        self.run_script("scripts/evaluate_windows.py", "--output-dir", str(out))
        got = self.read_rows(out / "window_metrics.csv")
        expected = self.read_rows(RESULTS / "window_baseline" / "window_metrics.csv")
        scored = sum(int(r["messages_scored"]) for r in got)
        self.check("windows", "Messages scored", scored, 2788, "PASS" if scored == 2788 else "FAIL")
        worst = max(abs(float(g["f1"]) - float(e["f1"])) for g, e in zip(got, expected))
        self.check("windows", "Largest per-window F1 difference", f"{worst * 100:.2f} points",
                   f"at most {F1_TOLERANCE * 100:.1f}",
                   "PASS" if len(got) == len(expected) == 14 and worst <= F1_TOLERANCE else "FAIL")

    def step_drift(self, args) -> None:
        predictions = self.out / "window_baseline" / "predictions.csv"
        if not predictions.exists():
            raise RuntimeError("Run the 'windows' step first (drift detection uses its predictions).")
        out = self.out / "drift_detection"
        self.run_script("scripts/detect_drift.py", "--predictions-path", str(predictions), "--output-dir", str(out))
        got = self.read_json(out / "summary.json")
        expected = self.read_json(RESULTS / "drift_detection" / "summary.json")
        def describe(result: dict) -> str:
            window = result["first_alert_window"]
            first = f"window {window}" if window is not None else "no alert"
            return f"{first}, {result['false_alarms_per_1000']} false alarms, {result['total_alerts']} alerts"

        for key in ("adwin", "ks", "psi", "mmd"):
            g, e = describe(got[key]), describe(expected[key])
            self.check("drift", expected[key]["detector"], g, e, "PASS" if g == e else "FAIL")

    def has_gpu(self, args, step: str) -> bool:
        accelerator = self.environment.get("accelerator", "cpu")
        if accelerator.startswith("unknown"):
            self.check(step, "Skipped: PyTorch not installed", "-", "-", "SKIP")
            self.say("  (Install requirements.txt with a native Python: on an Apple Silicon Mac, "
                     "`python -c \"import platform; print(platform.machine())\"` must print arm64. "
                     "Intel Macs cannot run the LoRA steps; see README step 1.)")
            return False
        if args.allow_cpu or not accelerator.startswith("cpu"):
            return True
        self.check(step, "Skipped: no GPU found", "-", "-", "SKIP")
        self.say("  (Use --allow-cpu to run on the CPU: needs ~16 GB free RAM and takes hours.)")
        return False

    def evaluate_adapter(self, step: str, zip_path: Path, out: Path, expected_sha: str,
                         expected_uci: float, expected_super: float, label: str) -> None:
        self.run_script("scripts/evaluate_lora_adapter.py", "--eval-only", "--adapter-path", str(zip_path),
                        "--model-revision", HF_REVISION, "--output-dir", str(out))
        got = self.read_json(out / "metrics.json")
        self.check(step, f"{label} adapter SHA-256", got["adapter_sha256"][:12] + "...", expected_sha[:12] + "...",
                   "PASS" if got["adapter_sha256"] == expected_sha else "FAIL")
        self.close_check(step, f"{label} UCI spam F1", got["results"]["uci_test"]["f1"], expected_uci)
        self.close_check(step, f"{label} Super SMS spam F1", got["results"]["super_sms_test"]["f1"], expected_super)

    def step_lora(self, args) -> None:
        if not self.has_gpu(args, "lora"):
            return
        zip_path = self.download(f"{RELEASES}/v1.0-lora-adapter/lora_adapter_seed29822.zip",
                                 ROOT / "lora_adapter_seed29822.zip")
        expected = self.read_json(RESULTS / "lora_fine_tuning" / "metrics.json")["evaluation"]
        self.evaluate_adapter("lora", zip_path, self.out / "lora_eval_seed29822", ADAPTER_SHA256["v1.0"],
                              expected["pre_drift_uci_test"]["f1"], expected["post_drift_super_sms_test"]["f1"],
                              "v1.0")

    def step_benchmark(self, args) -> None:
        if not self.has_gpu(args, "benchmark"):
            return
        expected = {(r["seed"], r["population"]): float(r["f1"])
                    for r in self.read_rows(RESULTS / "benchmark" / "per_seed_metrics.csv")
                    if r["method"] == "drift_triggered_lora"}
        for seed in BENCH_SEEDS:
            zip_path = self.download(f"{RELEASES}/v1.1-benchmark-adapters/lora_adapter_seed{seed}.zip",
                                     ROOT / "benchmark_adapters" / f"lora_adapter_seed{seed}.zip")
            self.evaluate_adapter("benchmark", zip_path, self.out / f"lora_eval_bench_{seed}", ADAPTER_SHA256[seed],
                                  expected[(str(seed), "uci_test")], expected[(str(seed), "super_sms_test")],
                                  f"Seed {seed}")

    def step_ablation(self, args) -> None:
        out = self.out / "ablation"
        self.run_script("scripts/run_ablation.py", "--output-dir", str(out))
        for name in ("window_size_ablation.csv", "window_size_summary.csv",
                     "threshold_ablation.csv", "threshold_summary.csv"):
            same = self.read_rows(out / name) == self.read_rows(RESULTS / "ablation" / name)
            self.check("ablation", name, "identical" if same else "different", "identical",
                       "PASS" if same else "FAIL")

    def step_failure(self, args) -> None:
        from benchmark_common import sha256
        for name, expected_sha in FAILURE_DATA_SHA256.items():
            path = self.download(f"{RELEASES}/v1.2-failure-analysis-data/{name}", ROOT / name)
            got_sha = sha256(path)
            self.check("failure", f"{name} SHA-256", got_sha[:12] + "...", expected_sha[:12] + "...",
                       "PASS" if got_sha == expected_sha else "FAIL")
        out = self.out / "failure_analysis"
        self.run_script("scripts/failure_analysis.py", "--input-dir", str(ROOT), "--output-dir", str(out))
        for name in ("model_error_summary.csv", "failure_category_distribution.csv"):
            same = self.read_rows(out / name) == self.read_rows(RESULTS / "failure_analysis" / name)
            self.check("failure", name, "identical" if same else "different", "identical",
                       "PASS" if same else "FAIL")

    # ---------- report ----------
    @staticmethod
    def detail(c: dict) -> str:
        if c["got"] == c["expected"] or c["got"] == "-":
            return c["got"] if c["got"] in ("all match", "identical", "-") else f"{c['got']}  (matches)"
        return f"{c['got']}  (expected {c['expected']})"

    def report(self) -> int:
        counts = {s: sum(c["status"] == s for c in self.checks) for s in ("PASS", "WARN", "FAIL", "SKIP", "ERROR")}
        use_color = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
        if use_color and os.name == "nt":
            os.system("")  # turn on colour codes in the Windows console
        colors = {"PASS": "32", "WARN": "33", "SKIP": "36", "FAIL": "31", "ERROR": "31"}

        def paint(status: str) -> str:
            text = status.ljust(5)
            return f"\033[{colors[status]}m{text}\033[0m" if use_color else text

        totals = ", ".join(f"{n} {s.lower() if s != 'PASS' else 'passed'}" for s, n in counts.items() if n)
        width = max([len(c["check"]) for c in self.checks] + [10])
        self.say("\n" + "=" * 72 + f"\nREPRODUCTION SUMMARY: {totals}\n" + "=" * 72)
        for step in dict.fromkeys(c["step"] for c in self.checks):
            key = next(k for k, v in STEP_TITLES.items() if v == step)
            minutes = self.durations.get(key)
            self.say(f"\n{step}" + (f" ({minutes / 60:.1f} min)" if minutes is not None else ""))
            for c in (c for c in self.checks if c["step"] == step):
                line = f"  {paint(c['status'])}  {c['check'].ljust(width)}  {self.detail(c)}"
                print(line, flush=True)
                self.log.write(line.replace(paint(c["status"]), c["status"].ljust(5)) + "\n")
        self.say("")

        lines = ["# Reproduction report", "",
                 f"Generated by `scripts/reproduce_all.py` on {self.environment.get('date_utc', '')}.", "",
                 "## Environment", ""]
        lines += [f"- {k}: {v}" for k, v in self.environment.items()]
        lines += ["", "## Checks", "", "| Step | Check | Got | Expected | Status |", "|---|---|---|---|---|"]
        lines += [f"| {c['step']} | {c['check']} | {c['got']} | {c['expected']} | {c['status']} |" for c in self.checks]
        lines += ["", "## Step times", ""]
        lines += [f"- {STEP_TITLES[s]}: {d / 60:.1f} min" for s, d in self.durations.items()]
        (self.out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (self.out / "summary.json").write_text(json.dumps(
            {"environment": self.environment, "checks": self.checks, "step_minutes":
             {s: round(d / 60, 2) for s, d in self.durations.items()}}, indent=2) + "\n", encoding="utf-8")
        self.say(f"Report saved to {(self.out / 'REPORT.md').relative_to(ROOT)}")
        return 1 if counts["FAIL"] or counts["ERROR"] else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    names = [s for s in STEPS if s != "env"]
    parser.add_argument("--only", nargs="+", choices=names, help="Run only these steps.")
    parser.add_argument("--skip", nargs="+", choices=names, default=[], help="Skip these steps.")
    parser.add_argument("--allow-cpu", action="store_true", help="Run the LoRA steps even without a GPU.")
    parser.add_argument("--output-dir", type=Path, default=RESULTS / "reproduction")
    args = parser.parse_args()

    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "scripts"))
    selected = ["env"] + [s for s in names if (args.only is None or s in args.only) and s not in args.skip]
    repro = Reproduction(args.output_dir.resolve())
    repro.say(f"Running: {', '.join(STEP_TITLES[s] for s in selected)}")

    for step in selected:
        repro.say(f"\n===== {STEP_TITLES[step]} =====")
        start = time.monotonic()
        try:
            getattr(repro, f"step_{step}")(args)
        except Exception as error:  # report and continue with the other steps
            repro.check(step, "Step did not finish", str(error), "no error", "ERROR")
            if step == "data":
                repro.say("Stopping: every later step needs the data.")
                break
        finally:
            repro.durations[step] = time.monotonic() - start
    return repro.report()


if __name__ == "__main__":
    sys.exit(main())
