# Step 9: SMS Classification Failure Analysis

## Objective and Method

We analyzed incorrect predictions from three SMS classification approaches: the unadapted Llama 3.2 3B baseline, the LOMO full fine-tuned model, and the LoRA fine-tuned model.

Using saved prediction CSVs and cleaned UCI and Super SMS test datasets, we matched predictions to their original SMS messages using message IDs. All prediction IDs and ground-truth labels were verified.

Each model was evaluated on 1,031 UCI and 2,000 Super SMS test messages, resulting in 9,093 predictions across the three models.

## Model Error Comparison

| Model | False Positives | False Negatives | Invalid Outputs | Total Errors |
|---|---:|---:|---:|---:|
| Baseline | 506 | 29 | 2 | 537 |
| LOMO | 271 | 389 | 0 | 660 |
| LoRA | 5 | 37 | 0 | 42 |

The baseline produced many false positives, incorrectly classifying legitimate messages as spam. LOMO reduced false positives but missed substantially more actual spam messages. LoRA produced the fewest errors overall, with 42 errors compared with 537 for the baseline and 660 for LOMO.

![Model error comparison](results/failure_analysis/error_types_by_model.png)

## Detailed Failure Categories

We selected 100 verified incorrect predictions for detailed analysis, including all 42 LoRA errors and 58 randomly sampled baseline errors.

Each message was assigned a primary category using reproducible keyword and text-format rules.

| Primary Message Characteristic | Number of Errors |
|---|---:|
| Conversational or context-dependent | 50 |
| Informal or unusual spelling | 17 |
| Phone or response request | 15 |
| URL or web link | 8 |
| Promotional or financial wording | 6 |
| Short or incomplete message | 4 |
| **Total** | **100** |

![Failure category distribution](results/failure_analysis/failure_category_chart.png)

The selected messages exhibit a variety of characteristics, including conversational wording, informal spelling, response requests, URLs, and promotional language. These characteristics may complicate spam classification, although their presence alone does not establish why a prediction was incorrect.

## Findings and Recommendations

The models demonstrated different error patterns. The baseline frequently marked legitimate messages as spam, while LOMO missed many actual spam messages. LoRA substantially reduced the number of incorrect predictions on both test datasets.

Future work should examine the spam messages LoRA failed to detect and investigate whether improved training data, alternative decision thresholds, or additional adaptation techniques could increase recall without substantially increasing false positives.

## Limitations

The detailed category distribution is based on a selected sample of 100 errors, not all observed failures. Because this sample includes every LoRA error but only a subset of baseline errors, the distribution should not be interpreted as representative of all model failures.

Categories were assigned automatically using keyword and text-format rules. In particular, "Conversational or context-dependent" is the default category for messages that did not match other rules. These categories describe observable message characteristics, not confirmed causes of misclassification.

The analysis covers the supplied prediction CSVs rather than every random-seed run. The full three-seed benchmark should be consulted separately for run-to-run variability.

The analysis script requires the cleaned-data and prediction ZIP files to be available locally. Individual SMS records are not committed to the public repository because they may contain personal information.

## Reproducibility

The analysis can be reproduced with `scripts/failure_analysis.py`, using the cleaned test datasets and the saved predictions for baseline, LOMO, and LoRA. The script verifies message IDs and labels before generating the error summaries and charts.

The input files (`processed.zip` and `predictions_data.zip`) are published in the [v1.2-failure-analysis-data release](https://github.com/rajain08/AI-Model-Concept-Drift/releases/tag/v1.2-failure-analysis-data) with their SHA-256 checksums. Download both into the repository root and run `python scripts/failure_analysis.py` (step 10 of the README). The regenerated `model_error_summary.csv` and `failure_category_distribution.csv` match the committed files exactly. The files listing individual messages are written locally and are not committed.