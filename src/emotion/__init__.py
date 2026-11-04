"""Multi-modal (speech + text) emotion recognition on IEMOCAP.

Refactored from the CS772 (IIT Bombay) course-project notebooks kept in ``notebooks_original/``.

Modules
-------
labels     label set and IEMOCAP label mapping (exc -> hap, dropped classes)
data       metadata building, ragged on-disk feature store, dataset/collate, normalisation stats
text       transcript normalisation and BERT token encoding (truncation-safe)
features   CLI: metadata table, openSMILE LLD cache, frozen-BERT embedding cache
models     BiLSTM encoders with masked pooling, B-MM and GMU (MMMLA) fusion
splits     leave-one-session-out folds with a separate validation split; legacy random split
metrics    WA / UA / macro-F1 / confusion matrix; mean +- std across folds
train      CLI: training with validation-based epoch selection, LOSO protocol
evaluate   CLI: recompute and summarise metrics from saved fold predictions
synthetic  tiny synthetic dataset for tests and smoke runs (no IEMOCAP needed)
"""

__version__ = "0.2.0"
