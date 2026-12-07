# AI-Model-Concept-Drift

## Reproduce the results

**You need:** Python 3.12 or newer (tested on 3.12 and 3.14), [Ollama](https://ollama.com) 0.40.19 (see step 3), about 12 GB of free
disk space, and about 1.5 hours (times below are from an Apple M4 Mac).

Commands are for macOS / Linux. On Windows, use PowerShell: steps 2–6 and 9
work as written, and steps 1, 7, 8 and 10 have a Windows version below them.

> [!TIP]
> **Two ways to run it:** follow steps 1–10 one at a time, or do step 1 and then
> run everything else with one command. See
> [Shortcut](#shortcut-run-steps-2-to-10-with-one-command).

### 1. Set up (~5 min)

Open a terminal in the folder where you want the project, for example your
home folder (a new terminal starts there). The commands below create an
`AI-Model-Concept-Drift` folder inside it (pick another folder if one with that
name already exists) and move into it. Run every later step from inside
`AI-Model-Concept-Drift`, all in the same terminal.

```bash
git clone https://github.com/rajain08/AI-Model-Concept-Drift.git
cd AI-Model-Concept-Drift
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Intel Mac: PyTorch no longer supports Intel Macs (the last version is 2.2.2),
so the install above fails. Replace the last line with this one, which installs
everything except the three PyTorch packages, and skip steps 7–8:

```bash
grep -v -E '^(torch|transformers|accelerate)==' requirements.txt | python -m pip install -r /dev/stdin
```

Two Mac problems and their fixes:

- **Apple Silicon Mac, but torch does not install:** your Python is an Intel
  build (common with old Anaconda installs). `python -c "import platform;
  print(platform.machine())"` must print `arm64`. If it prints `x86_64`,
  install Python 3.12 from [python.org](https://www.python.org/downloads/macos/),
  delete `.venv` and run the commands above again with `python3.12`.
- **`CERTIFICATE_VERIFY_FAILED` when downloading:** Python from python.org needs
  its certificates installed once:
  `open "/Applications/Python 3.12/Install Certificates.command"`

Windows (PowerShell):

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned -Force   # allows the activate script
git clone https://github.com/rajain08/AI-Model-Concept-Drift.git
cd AI-Model-Concept-Drift
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If you open a new terminal later, `cd` into the folder and activate the
environment again (`source .venv/bin/activate`, or
`.\.venv\Scripts\Activate.ps1` on Windows).

### Shortcut: run steps 2 to 10 with one command

> [!TIP]
> After step 1, open the Ollama app, then run (same command on macOS and Windows):
>
> ```bash
> python scripts/reproduce_all.py
> ```
>
> It runs steps 2–10, compares every result with the committed one, and ends
> with a PASS/FAIL table. The table is also saved to
> `results/reproduction/REPORT.md` with your computer, package and Ollama
> versions. Your results go to `results/reproduction/`, so the committed files
> are not changed.
>
> - No GPU, or an Intel Mac: `python scripts/reproduce_all.py --skip lora benchmark`
> - Rerun only some steps: `python scripts/reproduce_all.py --only drift ablation`

Or follow steps 2–10 one at a time below.

Each step saves its output in `results/reproduction/` (not tracked by git), so
the official results in `results/` are never changed.

### 2. Build the data (~5 s)

```bash
python scripts/run_data_pipeline.py
```

> **Expected last line:** `Pipeline succeeded: {'messages': 15158, 'stream_messages': 2800, 'stream_windows': 14}`

### 3. Download the Ollama model (~1 min)

Open the Ollama app first and keep it open for steps 3–5.

```bash
ollama pull llama3.2:3b
```

> [!NOTE]
> Use the same Ollama version as our verified run, **0.40.19**, to get the
> closest results. Check yours with `ollama --version`; if it differs, install
> [Ollama 0.40.19](https://github.com/ollama/ollama/releases/tag/v0.40.19).

### 4. Baseline (~15 min)

```bash
python scripts/evaluate_baseline.py --output-dir results/reproduction/baseline
```

> **Expected:** spam `f1` of about **0.49** for UCI and **0.875** for Super SMS.
> Results can differ by up to 0.01 from the official ones because Ollama varies
> slightly between machines (see `BASELINE_README.md`).

### 5. Window baseline (~11 min)

```bash
python scripts/evaluate_windows.py --output-dir results/reproduction/window_baseline
```

> **Expected last window:** `Window 14 (post_drift): n=200, accuracy=80.50%, F1=66.67%`

### 6. Drift detection (~5 s)

```bash
python scripts/detect_drift.py --predictions-path results/reproduction/window_baseline/predictions.csv --output-dir results/reproduction/drift_detection
```

> **Expected summary table:** ADWIN `None`, KS window `8`, PSI window `9`, MMD window `7`,
> all with `0` false alarms.

### 7. LoRA adapter (~10 min)

```bash
curl -L -o lora_adapter_seed29822.zip \
  https://github.com/rajain08/AI-Model-Concept-Drift/releases/download/v1.0-lora-adapter/lora_adapter_seed29822.zip

python scripts/evaluate_lora_adapter.py \
  --eval-only \
  --adapter-path lora_adapter_seed29822.zip \
  --model-revision d4446454d87d51aa42e1fb174f25acc5f8762331 \
  --output-dir results/reproduction/lora_eval_seed29822
```

Windows (PowerShell):

```powershell
curl.exe -L -o lora_adapter_seed29822.zip https://github.com/rajain08/AI-Model-Concept-Drift/releases/download/v1.0-lora-adapter/lora_adapter_seed29822.zip
python scripts\evaluate_lora_adapter.py --eval-only --adapter-path lora_adapter_seed29822.zip --model-revision d4446454d87d51aa42e1fb174f25acc5f8762331 --output-dir results\reproduction\lora_eval_seed29822
```

Steps 7–8 need a GPU (Apple Silicon or NVIDIA). On Windows, pip installs a
CPU-only PyTorch: with an NVIDIA GPU, first install the CUDA build of PyTorch
(see [pytorch.org](https://pytorch.org/get-started/locally/)). Without a GPU,
the model runs on the CPU, needs about 16 GB of free RAM, and takes hours.
Steps 7–8 do not run on Intel Macs (see step 1); the other steps do.

The first run downloads the Llama model (6.5 GB). The `unauthenticated
requests` warning and the `score.weight | MISSING` message are normal.

> **Expected:** `[uci_test] ... F1=93.98%` and `[super_sms_test] ... F1=98.63%`

### 8. Benchmark LoRA adapters, 3 seeds (~20 min)

```bash
mkdir -p benchmark_adapters
for seed in 29822 29823 29824; do
  curl -L -o benchmark_adapters/lora_adapter_seed$seed.zip \
    https://github.com/rajain08/AI-Model-Concept-Drift/releases/download/v1.1-benchmark-adapters/lora_adapter_seed$seed.zip
  python scripts/evaluate_lora_adapter.py \
    --eval-only \
    --adapter-path benchmark_adapters/lora_adapter_seed$seed.zip \
    --model-revision d4446454d87d51aa42e1fb174f25acc5f8762331 \
    --output-dir results/reproduction/lora_eval_bench_$seed
done
```

Windows (PowerShell):

```powershell
mkdir benchmark_adapters
foreach ($seed in 29822, 29823, 29824) {
  curl.exe -L -o "benchmark_adapters\lora_adapter_seed$seed.zip" "https://github.com/rajain08/AI-Model-Concept-Drift/releases/download/v1.1-benchmark-adapters/lora_adapter_seed$seed.zip"
  python scripts\evaluate_lora_adapter.py --eval-only --adapter-path "benchmark_adapters\lora_adapter_seed$seed.zip" --model-revision d4446454d87d51aa42e1fb174f25acc5f8762331 --output-dir "results\reproduction\lora_eval_bench_$seed"
}
```

> **Expected spam F1:**
>
> | Seed | UCI | Super SMS |
> |---|---|---|
> | 29822 | 94.21% | 98.70% |
> | 29823 | 92.25% | 98.55% |
> | 29824 | 93.50% | 98.38% |
>
> On a Mac, a seed can be off by one message (up to ~0.4 points). That is normal.

### 9. Ablation study (~1 min)

```bash
python scripts/run_ablation.py --output-dir results/reproduction/ablation
```

> **Expected:** `git diff --no-index --ignore-cr-at-eol results/ablation results/reproduction/ablation`
> shows only the `runtime_seconds` line changing.

### 10. Failure analysis (~10 s)

Uses the saved predictions from the
[v1.2-failure-analysis-data release](https://github.com/rajain08/AI-Model-Concept-Drift/releases/tag/v1.2-failure-analysis-data)
(no model needed):

```bash
for f in processed.zip predictions_data.zip; do
  curl -L -o $f https://github.com/rajain08/AI-Model-Concept-Drift/releases/download/v1.2-failure-analysis-data/$f
done
python scripts/failure_analysis.py --output-dir results/reproduction/failure_analysis
```

Windows (PowerShell):

```powershell
foreach ($f in "processed.zip", "predictions_data.zip") {
  curl.exe -L -o $f "https://github.com/rajain08/AI-Model-Concept-Drift/releases/download/v1.2-failure-analysis-data/$f"
}
python scripts\failure_analysis.py --output-dir results\reproduction\failure_analysis
```

> **Expected:** `DONE. All message IDs and labels matched.` Total errors:
> Baseline 537, LOMO 660, LoRA 42. `git diff --no-index --ignore-cr-at-eol --stat
> results/failure_analysis results/reproduction/failure_analysis` lists only the
> two charts (they may differ slightly in font rendering).

### Notes

- Steps 4–10 save their output in `results/reproduction/`, which git ignores,
  so the committed results are not changed.
- The data step writes a local SQLite warehouse and log to `warehouse/`.
  Generated data is not committed; the raw-data hashes in
  `data/raw/manifest.json` are checked on every run.
- Environment files:
  - `requirements.txt`: the direct dependencies, pinned (used in step 1).
  - `requirements-lock.txt`: lockfile with every package, including
    dependencies, at the exact version of the verified run. For an identical
    environment, install it instead in step 1:
    `python -m pip install -r requirements-lock.txt`
  - `requirements-lora.txt`: the RunPod CUDA setup used to train the benchmark
    adapters.
- A complete passing run (34 of 34 checks, Apple M4 Mac) is saved in
  [docs/reproduction/](docs/reproduction/REPORT_2026-12-06_apple-m4.md).

## Running the cloud prototype (optional)

The prototype serves predictions and online drift checks over HTTP. It uses
Ollama with `llama3.2:3b` by default, so start Ollama and pull the model as
described in step 3 above.

In one terminal, start the service from the repository root:

```bash
python scripts/cloud_prototype.py
```

Windows (PowerShell):

```powershell
python scripts\cloud_prototype.py
```

The service listens on port `8080`. In another terminal, check that it is
ready:

```bash
curl http://localhost:8080/health
```

Windows (PowerShell):

```powershell
Invoke-RestMethod http://localhost:8080/health
```

Then submit the full stream to the running service:

```bash
python scripts/run_cloud_pipeline.py --output-dir results/reproduction/cloud_pipeline
```

Windows (PowerShell):

```powershell
python scripts\run_cloud_pipeline.py --output-dir results\reproduction\cloud_pipeline
```

This sends the 2,800 stream messages, saves predictions and window metrics,
and runs the repository drift detectors. For a 100-message smoke test, add
`--limit 100 --skip-detectors`. The built-in online detector is a simple
text-feature check; the pipeline's benchmark detectors run separately. Add
`--run-adaptation` to run the optional offline adaptation stage after the
full-stream detector stage. Stop the service with `Ctrl+C`.

The service database defaults to `results/cloud_prototype.db` and persists
between runs. For an isolated run, set `PROTOTYPE_DB` when starting the service
and pass the same path with `--db-path` to `run_cloud_pipeline.py`.


## Concept drift benchmark

See [BENCHMARK_README.md](BENCHMARK_README.md) for the benchmark protocol,
adapted-model artifact format, and validation commands. Generate a readiness
report from existing artifacts without running model inference:

```bash
python scripts/run_benchmark.py
```

The default configuration compares the 15-shot baseline with drift-triggered
LoRA across seeds 29822, 29823, and 29824, with spam F1 primary. It separates
held-out tests from stream diagnostics and marks missing, incomplete, or
verification-pending runs. Columns include spam F1, accuracy, precision, spam
recall, all-actual-ham FPR, and continuous-score PR-AUC (N/A for label-only runs).
Seed 29822's complete D-drive stream is reused read-only; held-out results are
resolved separately. ADWIN, statistical KS/PSI, and embedding MMD are the three
detector families. Reports include mean/sample-SD tables and an F1 comparison plot.
Full inference requires the explicit `--run-baseline` flag.

The team's pinned LoRA trainer is integrated through `scripts/run_step7_lora.py`.
See [LORA_README.md](LORA_README.md) for CPU preparation, recorded per-seed MMD
triggers, portable plans, and the GPU command. Training requires explicit `--run`.

As of 2026-11-20, all three baseline and LoRA seeds are complete and locally
validated. LoRA runs were executed on RunPod; the resulting predictions and
adapters match the frozen plans. See the generated [benchmark report](results/benchmark/BENCHMARK_REPORT.md)
and [validation record](results/benchmark/VALIDATION.md). The evaluated stream
already contains a stepwise gradual transition: Super SMS represents 10%, 25%,
50%, and 75% of windows 6-9, followed by 100% in windows 10-14. An explicit
transition-width parameter or comparison across different widths has not been
evaluated. No additional run is required for the existing gradual schedule.

## Step 8 ablation study & pretrained LoRA adapter

- **Ablation study (window size $W$ & detector threshold quantile $q$):** Run `python scripts/run_ablation.py` or see [results/ablation/ABLATION_REPORT.md](results/ablation/ABLATION_REPORT.md).
- **Failure analysis:** See [FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md).
- **Trained LoRA adapter (Seed 29822):** Download `lora_adapter_seed29822.zip` from GitHub Releases at [v1.0-lora-adapter](https://github.com/rajain08/AI-Model-Concept-Drift/releases/tag/v1.0-lora-adapter) and evaluate on held-out UCI (`1,031` rows) and Super SMS (`2,000` rows) without retraining:

```bash
python scripts/evaluate_lora_adapter.py \
  --eval-only \
  --adapter-path lora_adapter_seed29822.zip \
  --model-revision d4446454d87d51aa42e1fb174f25acc5f8762331 \
  --output-dir results/reproduction/lora_eval_seed29822
```

*(Works natively on **Apple Silicon Mac MPS**, **NVIDIA CUDA**, or **CPU** via `--device auto|mps|cuda|cpu` in `bfloat16`; accepts the downloaded `.zip` directly, an extracted adapter directory, or `adapter_model.pt`; automatically reuses any saved decision threshold or defaults to `0.50`; add `--limit 16` for a quick smoke check.)*
