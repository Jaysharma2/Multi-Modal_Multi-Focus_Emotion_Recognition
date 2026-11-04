# Multi-Modal Multi-Focus Emotion Recognition (IEMOCAP, speech + text)

Four-class utterance-level emotion recognition (angry, happy+excited, neutral, sad) on IEMOCAP from two modalities:

* **acoustic** — openSMILE ComParE_2016 low-level descriptors (65 values per 10 ms frame);
* **lexical** — last-layer token embeddings of a **frozen** `bert-base-uncased` run on the **ground-truth**
  (forced-alignment) transcripts.

Each modality goes through a 2-layer BiLSTM (128 units per direction) and is pooled over time (final state, masked
mean, or masked context attention). Two fusion models sit on top of unimodal encoders pretrained on the same data:
**B-MM** (concatenation → linear, initialised so that it starts as the sum of the two unimodal logits) and **MMMLA**
("multimodal multi-level attention": per-modality attention + a Gated Multimodal Unit, Arevalo et al. 2017).
"Multi-focus" = attention over time inside each modality + a gate between modalities.

**Origin.** This started as a **CS772 course project at IIT Bombay**. The original notebooks are kept unchanged in
[`notebooks_original/`](notebooks_original/). The code in `src/emotion/` is a refactor of those notebooks with the bugs
listed below fixed and a speaker-independent evaluation added.

## What this repository is / is not

| It is | It is not |
|---|---|
| A reusable package (`src/emotion`) + CLIs for features, training and evaluation | A model release: no checkpoints, no IEMOCAP data or derived features are included |
| Leave-one-session-out (LOSO) evaluation with a separate validation split | A source of LOSO numbers: **LOSO results have not been measured** (IEMOCAP is not available in this environment) |
| Tested end to end on synthetic data (CPU, seconds to minutes) | A deployable system: the text branch uses human transcripts, not ASR |
| The original notebooks, byte-identical, for reference | A fine-tuned BERT model (BERT is frozen) |

## Credits and provenance

* CS772 course project, IIT Bombay. **TODO(you): list the team members and who did what** (the notebooks were run in
  at least two environments — a local Mac and Google Colab — so do not assume a single author).
* TODO(you): cite the "reference studies" the project followed (notebook 1 cell 32 mentions them without naming them).
* Gated Multimodal Unit: J. Arevalo, T. Solorio, M. Montes-y-Gómez, F. A. González, *Gated Multimodal Units for
  Information Fusion*, ICLR 2017 workshop (arXiv:1702.01992) — cited in `3_MMClassifiers.ipynb` cell 56.
* IEMOCAP: C. Busso et al., *IEMOCAP: Interactive emotional dyadic motion capture database*, Language Resources and
  Evaluation 42(4), 2008. Cite it if you use the data.
* openSMILE / ComParE_2016 features: audEERING's `opensmile` Python package; BERT: Devlin et al. 2019
  (`bert-base-uncased` via Hugging Face `transformers`).

## Dataset access and licence steps

IEMOCAP **cannot be redistributed**; nothing derived from it (audio, transcripts, features, pickles) is part of this
repository.

1. Request IEMOCAP from SAIL/USC: <https://sail.usc.edu/iemocap/> (release form; follow its terms of use).
2. Unpack it somewhere outside the repository or under `IEMOCAP_full_release/` (git-ignored). Expected layout:
   ```
   IEMOCAP_full_release/Session{1..5}/
       dialog/EmoEvaluation/<dialog>.txt                  # categorical labels (used by default)
       sentences/wav/<dialog>/<utterance>.wav             # audio
       sentences/ForcedAlignment/<dialog>/<utterance>.wdseg  # word alignments = transcripts
   ```
3. openSMILE (the `opensmile` package) is distributed under the audEERING Research License: non-commercial use
   (teaching, academic research, personal experimentation); other commercial use needs a licence from audEERING.
   `bert-base-uncased` is Apache-2.0.

Earlier versions of this README linked a public Google Drive copy of `data_processed.pkl` (IEMOCAP transcripts +
openSMILE features). That link has been removed because redistributing IEMOCAP-derived data conflicts with the
statement above; see "TODO(you)" at the end.

## Label mapping (exact)

Identical to `notebooks_original/1_DataProcessing.ipynb` (cells 32–35, 55), implemented in
[`src/emotion/labels.py`](src/emotion/labels.py):

| Raw IEMOCAP label | Class (index) |
|---|---|
| `ang` | **ang (0)** angry |
| `hap`, **`exc` (merged into hap)** | **hap (1)** happy + excited |
| `neu` | **neu (2)** neutral |
| `sad` | **sad (3)** sad |
| `xxx` (no majority), `fru`, `sur`, `fea`, `oth`, `dis` | dropped |

Also dropped: utterances without a `.wdseg` transcript (2 in the notebooks' run) and utterances whose whole
transcript is `<s> ++GARBAGE++ </s>` or `<s> ++BREATHING++ </s>`. Class indices follow the alphabetical
`LabelEncoder` order used by the notebooks. Any other label raises an error.

Counts recorded in the original notebooks (labels from the `iemocap_full_dataset.csv` table they used):
10,039 utterances → 10,037 with transcripts (raw: xxx 2506, fru 1849, neu 1708, ang 1103, sad 1084, exc 1040,
hap 595, sur 107, fea 40, oth 3, dis 2; nb1 cell 29) → **5,530** after mapping (neu 1708, hap 1635, ang 1103,
sad 1084; nb1 cell 34) → **5,520** after removing GARBAGE/BREATHING-only transcripts (nb1 cell 45 → nb2 cell 3).
Building the table from the official `EmoEvaluation` files (the default here) has not been checked against these
counts — `python -m emotion.features metadata` writes a `*.report.json` with the counts it finds.

Speakers are taken from the utterance id (`Ses01F_impro01_M000` is spoken by the **male** actor of session 1).

## Installation

Python ≥ 3.10. Tested here with Python 3.14.4 and the versions in [`requirements-tested.txt`](requirements-tested.txt).

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build of torch
pip install -e ".[features,dev]"   # core + openSMILE/transformers/contractions + pytest/ruff
```

`requirements.txt` (core), `requirements-features.txt` (feature extraction) and `requirements-notebooks.txt`
(environment of the original notebooks, including the previously missing `transformers`, `contractions`, `librosa`,
`torchaudio`) are provided for non-editable installs.

## Running on IEMOCAP

These commands were exercised only on a small synthetic IEMOCAP-shaped directory tree (`tests/test_features.py`:
generated WAVs, made-up transcripts, a tiny random BERT); they have **not** been run on IEMOCAP itself.

```bash
# 1. utterance table (labels, speakers, sessions, transcripts) + report of what was dropped
python -m emotion.features metadata --iemocap-root IEMOCAP_full_release --out data/metadata.csv
# 2. openSMILE ComParE_2016 LLDs, cached once (memory-mapped store)
python -m emotion.features acoustic --iemocap-root IEMOCAP_full_release --metadata data/metadata.csv \
    --out data/features/acoustic
# 3. frozen BERT embeddings, cached once (downloads bert-base-uncased on first use)
python -m emotion.features lexical --metadata data/metadata.csv --out data/features/bert
# 4. leave-one-session-out training/evaluation (one run per model; --seeds for mean ± std over seeds too)
for model in acoustic lexical bmm mmmla; do
  python -m emotion.train --metadata data/metadata.csv --acoustic data/features/acoustic \
      --lexical data/features/bert --model $model --protocol loso --seeds 0 1 2 --out runs/${model}_loso
done
# 5. re-score any run from its saved per-fold predictions
python -m emotion.evaluate --run-dir runs/mmmla_loso
```

Useful options: `--pooling {final,mean,attention}` (unimodal models), `--val-mode speaker` (validate on one speaker
instead of a whole session), `--class-weighted` (inverse-frequency class-weighted cross-entropy), `--select-metric`,
`--patience`, `--epochs`/`--pretrain-epochs`, `--save-checkpoints` (state dicts), `--protocol random` (the notebooks'
random split, for comparison only; it reproduces their split indices only when the metadata rows are in the notebooks'
order, i.e. built with `--labels-csv iemocap_full_dataset.csv`, the label table the notebooks used).

### Quick check without IEMOCAP (synthetic data)

Tested in this repository (the printed metrics only show that the pipeline runs; they are meaningless for emotion
recognition):

```bash
python -m emotion.synthetic --out runs/synthetic_data
python -m emotion.train --metadata runs/synthetic_data/metadata.csv --acoustic runs/synthetic_data/acoustic \
    --lexical runs/synthetic_data/lexical --model mmmla --protocol loso --epochs 2 --pretrain-epochs 2 \
    --hidden-dim 16 --attention-dim 8 --gmu-dim 8 --batch-size 8 --lr 5e-3 --num-threads 1 \
    --out runs/synthetic_mmmla
python -m emotion.evaluate --run-dir runs/synthetic_mmmla
pytest -q && ruff check . && ruff format --check .
```

`notebooks/demo_pipeline.ipynb` is a thin, output-free demo of the same calls (synthetic by default).

## Evaluation protocol

* **LOSO (default):** 5 folds; fold *k* tests session *k*. Validation = session *k+1* (cyclic) — or one speaker of
  it with `--val-mode speaker` — and is used for epoch selection / early stopping (UA by default, patience 5).
  Training = the remaining sessions. The test session is predicted **once**, after all selection; a test logs every
  dataset access to check that no test utterance is read earlier (`tests/test_pipeline_smoke.py`).
* Acoustic z-normalisation statistics are computed on the training utterances of each fold only.
* B-MM / MMMLA: their unimodal encoders are pretrained **inside the same fold** (same train/validation split), then
  fused and fine-tuned.
* **Metrics:** WA (accuracy), UA (balanced accuracy = mean per-class recall), macro-F1, confusion matrix; mean ± sample
  standard deviation over folds (and per seed). Per-fold `predictions.csv`, `result.json` (training curves, selected
  epochs) and `summary.{json,md}` are written to the run directory.
* Note that IEMOCAP's scripted dialogues reuse the same scripts in every session, so even LOSO leaves *textual* overlap
  between train and test for scripted utterances (speaker overlap is removed).

## Results

### LOSO results: not measured — requires IEMOCAP

No speaker-independent numbers exist yet. Run the commands above and report `runs/*/summary.md`
(mean ± std over the 5 folds). TODO(you): add the table once the runs exist, with the command and commit used.

| Model | WA | UA | macro-F1 |
|---|---|---|---|
| acoustic (attention) | not measured | not measured | not measured |
| lexical (attention) | not measured | not measured | not measured |
| B-MM | not measured | not measured | not measured |
| MMMLA (GMU) | not measured | not measured | not measured |

### Random split, saved notebook outputs (not speaker-independent)

Test-set numbers as saved in the original notebooks. They come from the **original code** (unmasked pooling and
attention), a **random 80/20 utterance split** (1,104 test utterances; speakers and scripts shared with training), a
single seed, and an **epoch chosen on the test set** — so they are optimistic and not comparable with LOSO results in
the literature. With 1,104 test utterances the 95 % binomial interval half-width near 73 % accuracy is about ±2.6
points.

| Model | Test WA (%) | Test UA (%) | Source (notebooks_original/…) |
|---|---|---|---|
| Acoustic, last step | 49.82 | 50.03 | `2_UnimodalClassifiers` cell 34 (markdown table, epoch 15) |
| Acoustic, mean pooling | 54.98 | 54.45 | `2_UnimodalClassifiers` cell 34 (markdown table, epoch 15) |
| Acoustic, attention | 60.05 | 60.89 | `2_UnimodalClassifiers` cell 32 (printed epoch-9 log) and cell 34 |
| Lexical, last step | 65.04 | 64.03 | `2_UnimodalClassifiers` cell 67 (markdown table, epoch 8/10) |
| Lexical, first step ("CLS") | 63.13 | 63.18 | `2_UnimodalClassifiers` cell 65 (printed output) |
| Lexical, mean pooling | 62.68 | 60.56 | `2_UnimodalClassifiers` cell 67 (markdown table, epoch 9/10) |
| Lexical, attention | 63.59 | 61.59 | `2_UnimodalClassifiers` cell 67 (markdown table, epoch 7/10) |
| B-MM | 72.46 | 72.24 | `3_MMClassifiers` cell 55 (markdown table, "epochs: 7") |
| MMMLA (GMU) | 73.10 | 74.36 | `3_MMClassifiers` cell 66 (markdown table, epoch 2) |

The committed `3_MMClassifiers.ipynb` cannot run as saved (see bugs below), so the fusion rows were produced by a
different, uncommitted code state. Earlier README versions reported B-MM 75.72 / 75.99, MMMLA 77.72 / 78.31, lexical
attention 63.13 / 64.83 and lexical last-step 63.04 / 61.50 (plus train-set tables); none of these appear in any
notebook, so they were removed until the run that produced them is available.

### About "acoustic ≈ 45 %, lexical ≈ 55 %"

Earlier versions stated that acoustic attention contributes ~45 % and lexical ~55 %. That figure is the mean of the
128-dimensional GMU gate for **one test utterance** (`4_Analysis.ipynb` cell 13, `idx = 0`: 0.45218852), and the
"lexical" value is defined as 1 − that number. It is an illustration of one sample, not a dataset-level property, and
a gate value is not a calibrated modality contribution. `python -m emotion.train --model mmmla` now reports the mean
gate over all test utterances of each fold (with that caveat); a modality-ablation study would be the better measure
(not implemented).

## Bugs fixed relative to the notebooks

| Issue in the original code | Where | Fix | Test |
|---|---|---|---|
| Mean pooling divided by the batch's longest length (output depended on batch-mates) | nb2 cell 9, nb3 cells 11/46 | masked mean over each utterance's own length | `test_masked_mean_*`, `test_*_batch_invariance` |
| Attention softmax included padded steps (in a randomly initialised toy batch, 65 % of a short sequence's weight fell on padding) | nb2 cell 11, nb3 cell 58 | scores of padding set to −∞ before the softmax | `test_masked_attention_*` |
| "Last block" = `x[:, len-1]`: the backward direction had run a single step; "CLS block" = mirror image | nb2 cells 6–7 | `final` pooling = `h_n` of both directions | `test_final_pooling_is_h_n_of_each_direction` |
| `seq_size` computed before truncation to 512 tokens | nb2 cell 48 | truncate first; length = rows actually embedded | `test_long_transcript_length_equals_embedded_rows`, `test_feature_clis_end_to_end` |
| `LL_attention_a.load_state_dict` without `self.` (NameError) | nb3 cell 58 | `GMUFusion.from_unimodal` copies both attention modules | `test_gmu_fusion_copies_both_pretrained_attention_modules` |
| Training loops iterated the un-batched `Subset` instead of the `DataLoader` | nb3 cells 43/54/64 | single training loop that only accepts DataLoaders | `test_fit_rejects_unbatched_subset` |
| Analysis dict missing commas (SyntaxError); `analysis_data` used before definition | nb3 cells 74–75 | `predict(..., keep_attention=True)` returns attention trimmed by true length, aligned via dataset indices | smoke tests |
| Random utterance split; epoch/model selection on the test set | nb2 cell 20, nb2/nb3 training loops | LOSO + separate validation split | `test_loso_*`, `test_loso_pipeline_never_touches_the_test_fold_*` |
| BERT recomputed in every `__getitem__` of every epoch | nb2 cell 48, nb3 cell 38 | embeddings cached once to a memory-mapped store | `test_feature_clis_end_to_end` |
| Unpinned `requirements.txt` missing `transformers`, `contractions`, `librosa`, `torchaudio` | `requirements.txt` | bounded requirements files + tested pins | CI |

Architectures and parameter counts are unchanged (acoustic attention model 612,484; lexical attention model
1,332,356; B-MM 1,911,812; MMMLA 2,074,756 — asserted in `tests/test_models.py`), and module names match the notebook
classes so their state-dict keys line up.

## Limitations

* **Ground-truth transcripts, not ASR**: the lexical branch reads human forced-alignment transcripts, so text results
  are an upper bound for a deployed system.
* **Frozen BERT**; the added tokens `<sil>`, `++laughter++`, `++breathing++` get randomly initialised, never-trained
  embeddings (seeded for reproducibility; the initialisation scheme differs between `transformers` versions).
* **No missing-modality handling**: both modalities are required at training and test time.
* IEMOCAP is acted, English, studio-recorded, 10 speakers; the 4-class setup discards about 45 % of the utterances
  (frustration, no-majority, rare classes). Scripted sessions share scripts across sessions (see above).
* Hyper-parameters are the notebooks' (Adam 1e-4, batch 32, BiLSTM 2×128, attention 64, GMU 128); no search was done.
* Attention weights and gate values are descriptive, not explanations.

## Repository layout

```
src/emotion/           package: labels, data, text, features, models, splits, metrics, train, evaluate, synthetic
tests/                 pytest suite (synthetic data only; no IEMOCAP, no GPU, no downloads)
notebooks/             thin demo notebook (committed without outputs)
notebooks_original/    the four original CS772 notebooks, unchanged (they expect notebook 1's data_processed.pickle
                       and Colab/Google-Drive paths)
requirements*.txt      core / features / original-notebook / exact tested versions
.github/workflows/     CI: ruff + pytest on CPU (Python 3.10 and 3.12)
```

## License

MIT — see [LICENSE](LICENSE). IEMOCAP, openSMILE and BERT are subject to their own licences.

## TODO(you)

* Team members and individual contributions for the CS772 project.
* The run (notebook/commit/log) behind the former README numbers 75.72/75.99 (B-MM) and 77.72/78.31 (MMMLA), if it
  exists; otherwise keep them out.
* Whether the public Google Drive copy of `data_processed.pkl` should stay shared, given IEMOCAP's terms.
* LOSO results on IEMOCAP (commands above).
