# Portion compression in calorie estimation with vision–language models

Code, model outputs and result tables of the paper

> Systematic Portion Compression in Calorie Estimation with Vision–Language Models: Reliability Signals and Few-Label Calibration. ICIDST 2026.

Nine vision–language models estimated the energy and the mass of a meal from a single photograph on Nutrition5k, FPB and OmniFood8K. Every model call of the study is stored here with its parsed output, so the tables and figures of the paper can be recomputed without calling a model.

## Contents

| Path | Content |
|---|---|
| `analysis/` | Analysis scripts and `config.yaml` (seeds, sample sizes, generation settings) |
| `outputs/` | Model outputs, one JSON line per call |
| `tables/` | Result tables written by the scripts (CSV) |
| `figures/` | Fig. 2 and Fig. 3 of the paper |
| `ids/` | Sample identifiers of every split and subset |
| `prompts/` | Template of the shared prompt, the short prompt and the mass sentence |
| `schema/` | JSON schema of the structured output |
| `MODELS.md` | Model identifiers, digests of the local models and generation settings |

The images and labels of the three datasets are not redistributed.

## Running the analyses

Python 3.10 or later is needed.

```
pip install -r requirements.txt
cd analysis
python3 download_nutrition5k.py          # metadata, splits and overhead images into data/nutrition5k/
python3 download_nutrition5k.py --calib  # images of the calibration sample
python3 evaluate.py
python3 evaluate_rev.py
python3 evaluate_x.py --dataset fpb
python3 evaluate_x.py --dataset omni
python3 evaluate_prompt.py
python3 evaluate_notes.py
python3 depth_portion.py                 # needs download_n5k_depth.py first
python3 make_figures.py
```

The Nutrition5k scripts read only the dish metadata and the split files. The images are needed for the list of available dishes and for the depth experiment. For FPB, the test labels are placed under `data/fpb/FPB_Dataset/RGB/test/labels/`. For OmniFood8K, the label table is saved as `data/omnifood8k/8k-result.csv` and the dataset archive as given in `analysis/xdata.py`.

All samples and resampling steps use fixed seeds, so a rerun reproduces the committed tables. `evaluate.py` takes about two minutes, the other scripts a few seconds each.

## Where the results of the paper come from

| Paper | Script | Table |
|---|---|---|
| Table 2, accuracy | `evaluate.py`, `evaluate_rev.py` | `accuracy`, `accuracy_failure_aware` |
| Table 3, error decomposition | `evaluate.py` | `error_decomposition` |
| Sect. 4.2, mass slope | `evaluate.py`, `evaluate_rev.py` | `mass_slope`, `mass_slope_fixed_effects` |
| Sect. 4.2, within-food slope on FPB | `evaluate_x.py` | `fpb/mass_slope` |
| Sect. 4.2, repeated runs | `evaluate.py` | `systematic_stochastic`, `repeated_runs` |
| Sect. 4.2, prompt variants | `evaluate_prompt.py` | `prompt_variants`, `prompt_variants_three`, `prompt_variants_fpb` |
| Sect. 3.5, notes wording | `evaluate_notes.py` | `notes_wording`, `notes_wording_calls` |
| Table 4, selective prediction | `evaluate.py` | `selective_prediction` |
| Table 5, calibration and conformal intervals | `evaluate.py`, `evaluate_rev.py` | `calibration`, `conformal_intervals`, `conformal_draws`, `calibration_methods` |
| Fig. 3, label budget | `evaluate.py`, `make_figures.py` | `label_budget` |
| Sect. 4.4, food-group shift and transfer | `evaluate_rev.py`, `evaluate_x.py` | `food_group_shift`, `fpb/calibration_transfer`, `omni/calibration_transfer` |
| Sect. 4.5, external portion information | `evaluate.py`, `depth_portion.py` | `compose_vs_prompt`, `portion_noise_breakeven`, `depth_mass_regressor` |
| Latency, cost and output limit | `evaluate.py`, `evaluate_rev.py` | `latency_cost`, `output_limit` |

`tables/view_gated/` is written when `EVAL_VIEW=gated` is set. In that view an output counts only if it passes the Atwater consistency gate.

## Model outputs

Each line of `outputs/runs_*.jsonl` is one call.

| Field | Meaning |
|---|---|
| `key` | `model|prompt|repeat|sample`. The prompt id is `shared`, `shared_mass`, `shared_en` or `minimal_en` |
| `ts` | Local time of the call |
| `ok`, `error` | `ok` is false when the output could not be parsed. Calls that failed for infrastructure reasons are marked in `error` and skipped by the scripts |
| `raw` | Parsed output |
| `kcal_raw`, `mass_g`, `protein_g`, `carb_g`, `fat_g` | Totals reported by the model |
| `kcal_final`, `atwater_decision` | Energy after the Atwater gate and the decision of the gate |
| `prompt_tokens`, `completion_tokens`, `latency_s` | As reported by the provider |

| File | Runs |
|---|---|
| `runs_cloud*.jsonl`, `runs_local.jsonl` | Nutrition5k test split: main runs, repeated runs, mass prompt and prompt variants |
| `runs_calib.jsonl` | Nutrition5k calibration sample |
| `runs_fpb_*.jsonl` | FPB |
| `runs_omni_*.jsonl` | OmniFood8K test and calibration samples |
| `aux_notes_rerun.jsonl` | Reruns of 57 Gemma 4 8B dishes with the current notes wording |

Three points need attention when the outputs are read.

- Gemini 3.5 Flash-Lite appears under two ids. `gemini-3.5-flash-lite` is the run with the 2,048-token output limit and `gemini-3.5-flash-lite@8k` the run with the 8,192-token limit that is reported in the paper.
- The first test run (repeat 0) of Gemini 2.5 Flash, Gemini 2.5 Flash-Lite, Gemma 3 4B and Gemma 4 8B used an earlier wording of the notes instructions. These calls have 66 fewer prompt tokens than later calls of the same model. `evaluate_notes.py` lists them and measures the effect.
- Four local models that are not reported in the paper are included (see `MODELS.md`).

## Prompt

The shared prompt of the main runs is a Turkish prompt of about 1,300 words. Its structure is described section by section in `prompts/shared_prompt_template.md`. The short English prompt and the sentence of the mass-prompt experiment are given in full. Cloud models received the prompt as a single user message with one image and the JSON schema as the output format. Local models were called through the Ollama chat endpoint as in `analysis/ollama_client.py`.

## Datasets

- Nutrition5k: Thames et al., CVPR 2021.
- FPB (Food Portion Benchmark): Sanatbyek et al., IEEE Access 2025.
- OmniFood8K: Yu et al., CVPR 2026.
