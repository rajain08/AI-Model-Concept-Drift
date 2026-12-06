"""Step 9 failure analysis from saved predictions (no model inference).

Inputs are processed.zip and predictions_data.zip from the
v1.2-failure-analysis-data GitHub release, placed in the repository root
by default.

    python scripts/failure_analysis.py
"""

import argparse
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import re
import matplotlib
matplotlib.use("Agg")
import pandas as pd
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--input-dir", type=Path, default=REPO,
                    help="Folder containing processed.zip and predictions_data.zip")
parser.add_argument("--output-dir", type=Path, default=REPO / "results" / "failure_analysis")
args = parser.parse_args()

ROOT = args.input_dir
OUT = args.output_dir
OUT.mkdir(parents=True, exist_ok=True)

# Read saved predictions and cleaned datasets.
# No model training or inference is required.

with ZipFile(ROOT / "processed.zip") as data_zip, ZipFile(
    ROOT / "predictions_data.zip"
) as pred_zip:

    errors = []
    summary = []

    for model in ["baseline", "lomo", "lora"]:
        for dataset, prefix in [
            ("UCI", "uci"),
            ("Super SMS", "super_sms"),
        ]:
            data_name = "uci" if dataset == "UCI" else "super"

            original = pd.read_csv(
                BytesIO(
                    data_zip.read(
                        f"processed/{data_name}_messages.csv"
                    )
                ),
                keep_default_na=False,
            )

            original = original.loc[
                original["split"].eq("test"),
                ["message_id", "label", "text"],
            ]

            suffix = (
                "predictions.csv"
                if model == "baseline"
                else "test_predictions.csv"
            )

            filename = (
                f"predictions_data/{model}/{prefix}_{suffix}"
            )

            pred = pd.read_csv(
                BytesIO(pred_zip.read(filename)),
                keep_default_na=False,
            )

            # Verify prediction rows and message IDs.
            assert len(original) == len(pred)
            assert original["message_id"].is_unique
            assert pred["message_id"].is_unique

            joined = pred.merge(
                original,
                on="message_id",
                how="left",
                validate="one_to_one",
                suffixes=("_true", "_data"),
                indicator=True,
            )

            assert joined["_merge"].eq("both").all()
            assert joined["label_true"].eq(
                joined["label_data"]
            ).all()

            joined["model"] = (
                "Baseline"
                if model == "baseline"
                else model.upper()
            )
            joined["dataset"] = dataset
            joined["error_type"] = "Correct"

            # False positive: ham incorrectly called spam.
            joined.loc[
                joined["label_true"].eq("ham")
                & joined["prediction"].eq("spam"),
                "error_type",
            ] = "False positive"

            # False negative: spam incorrectly called ham.
            joined.loc[
                joined["label_true"].eq("spam")
                & joined["prediction"].eq("ham"),
                "error_type",
            ] = "False negative"

            # Predictions that were neither ham nor spam.
            joined.loc[
                ~joined["prediction"].isin(["spam", "ham"]),
                "error_type",
            ] = "Invalid output"

            bad = joined[
                joined["error_type"].ne("Correct")
            ].copy()

            errors.append(bad)
            counts = bad["error_type"].value_counts()

            summary.append({
                "model": joined["model"].iloc[0],
                "dataset": dataset,
                "test_messages": len(joined),
                "false_positives": int(
                    counts.get("False positive", 0)
                ),
                "false_negatives": int(
                    counts.get("False negative", 0)
                ),
                "invalid_outputs": int(
                    counts.get("Invalid output", 0)
                ),
                "total_errors": len(bad),
            })

all_errors = pd.concat(errors, ignore_index=True)
summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUT / "model_error_summary.csv",
    index=False,
)

# Categorize observable characteristics of failed messages.
# These are descriptive features, not proven causes.

def category(text):
    t = str(text).lower()

    if re.search(
        r"https?://|www\.|\b[a-z0-9-]+\."
        r"(?:com|net|org|co|io|ly|uk)\b",
        t,
    ):
        return "URL or web link"

    if re.search(
        r"\b(?:call|reply|text|sms|whatsapp|dial)\b"
        r"|\+?\d[\d ()-]{7,}\d",
        t,
    ):
        return "Phone or response request"

    if re.search(
        r"\b(?:free|prize|win|won|claim|offer|"
        r"discount|cash|bank|credit|urgent|reward|"
        r"voucher|lottery|payment)\b",
        t,
    ):
        return "Promotional or financial wording"

    if (
        re.search(
            r"\b(?:ur|u|r|gr8|txt|plz|pls|cud|"
            r"frm|dis|dat|btw|thx|b4|tmr|wat|luv)\b",
            t,
        )
        or any(ord(c) > 127 for c in t)
    ):
        return "Informal or unusual spelling"

    if len(t.split()) <= 8:
        return "Short or incomplete message"

    return "Conversational or context-dependent"


all_errors["primary_category"] = (
    all_errors["text"].map(category)
)

all_errors.to_csv(
    OUT / "all_verified_errors.csv",
    index=False,
    encoding="utf-8-sig",
)

# Select 100 verified errors for detailed review:
# all 42 LoRA errors and 58 baseline errors.

lora = all_errors[all_errors["model"].eq("LORA")]
baseline = all_errors[
    all_errors["model"].eq("Baseline")
]

need = max(0, 100 - len(lora))

selected = pd.concat([
    lora,
    baseline.sample(n=need, random_state=29822),
], ignore_index=True)

assert len(selected) >= 50
assert selected["error_type"].ne("Correct").all()

selected = selected.sort_values(
    ["model", "dataset", "message_id"]
)

columns = [
    "model",
    "dataset",
    "message_id",
    "label_true",
    "prediction",
    "error_type",
    "primary_category",
    "text",
]

selected[columns].to_csv(
    OUT / "100_verified_error_examples.csv",
    index=False,
    encoding="utf-8-sig",
)

# Create failure category distribution.

counts = selected["primary_category"].value_counts()

counts.rename_axis("category").reset_index(
    name="selected_errors"
).to_csv(
    OUT / "failure_category_distribution.csv",
    index=False,
)

# Chart 1: Message characteristics of 100 errors.

ax = counts.sort_values().plot.barh(
    figsize=(11, 5.5)
)

ax.set_title(
    f"Observed features in {len(selected)} "
    "verified incorrect predictions"
)
ax.set_xlabel("Number of selected errors")
ax.set_ylabel("Primary observed feature")

plt.tight_layout()
plt.savefig(
    OUT / "failure_category_chart.png",
    dpi=180,
)
plt.close()

# Chart 2: False positives and false negatives by model.

model_counts = summary_df.groupby("model")[
    [
        "false_positives",
        "false_negatives",
        "invalid_outputs",
    ]
].sum()

ax = model_counts.plot.bar(figsize=(9, 5))
ax.set_ylabel("Incorrect predictions across UCI + Super SMS")
ax.set_title("Errors by model and type")
ax.tick_params(axis="x", rotation=0)

plt.tight_layout()
plt.savefig(
    OUT / "error_types_by_model.png",
    dpi=180,
)
plt.close()

print("\nDONE. All message IDs and labels matched.")
print("\nMODEL ERROR SUMMARY")
print(summary_df.to_string(index=False))
print("\nCATEGORY DISTRIBUTION")
print(counts.to_string())
print("\nFiles saved to:", OUT)
