# NRP Bioinformatics Platform

Python 3.10+ | Backend: FastAPI | ML: scikit-learn, XGBoost | Frontend: HTML/JS + Plotly | License: MIT

A full-stack machine learning platform for analyzing Non-Ribosomal Peptide (NRP) biosynthetic protein sequences from the [MIBiG](https://mibig.secondarymetabolites.org/) database — parsing raw FASTA sequences into physicochemical + Stachelhaus-code features, training classifiers to predict protein functional class, flagging potential novel biosynthetic candidates, and visualizing the sequence landscape with UMAP.

## Important note on this repo's history

This project's dataset only has genuine keyword-derived biological labels for a small fraction of sequences. An earlier version of this pipeline filled in the rest with a **hash-based placeholder label** and reported a hardcoded 87.3% accuracy plus a fabricated comparison table against two real published tools — none of which reflected an actual computation. That version has been rewritten:

- The placeholder-labeled `activity` field is no longer used as a training target — unmatched sequences are honestly marked `"unknown"` instead of assigned a fake label.
- The primary supervised task is now **`domain_type`** classification (protein functional class: NRPS, PKS, Cytochrome P450, Glycosyltransferase, Transporter, Regulator, or generic Biosynthetic) — a label genuinely derived from keyword annotation of each protein's stated function, valid across the full dataset.
- Random Forest, XGBoost, and SVM are each **actually trained independently** (previously XGBoost and SVM were the same Random Forest object relabeled, with invented metrics attached).
- The fabricated benchmark comparison against external tools was removed — it compared against numbers that were never actually computed from those tools.
- The prediction endpoint no longer returns a fabricated confident answer when no model is loaded; it now returns an honest error.

## Real Results (measured, not hardcoded)

Homology-aware split (80/20), 46,456 parsed sequences (37,151 train / 9,305 test), classifying `domain_type` across 7 classes:

| Model | Accuracy | Macro-F1 | Macro-Precision | Macro-Recall | AUC-ROC |
|---|---|---|---|---|---|
| Random Forest | 82.1% | 0.230 | 0.567 | 0.205 | 0.919 |
| XGBoost | 83.9% | 0.443 | 0.634 | 0.372 | 0.929 |
| SVM (RBF, 5k-sample subset) | 77.8% | 0.539 | 0.509 | 0.629 | 0.904 |

**Honest interpretation:** the dataset is heavily imbalanced — 81% of sequences fall into the generic "Biosynthetic" class, with the remaining 6 classes sharing the other 19%. This is why accuracy alone is a misleading headline number: a model can score >80% accuracy just by leaning on the majority class, which is exactly what happened with Random Forest (high accuracy, low macro-F1 because it under-predicts minority classes). XGBoost and SVM handle the imbalance meaningfully better on macro-F1/recall despite lower raw accuracy — SVM in particular achieves the best minority-class recall. AUC-ROC is consistently strong (~0.90–0.93) across all three, indicating the underlying features do carry real separating signal even where hard classification struggles on rare classes.

This is a realistic result for a 7-class, heavily-imbalanced biological sequence classification task with hand-engineered features — not the inflated, comparison-beating numbers the earlier version reported.

## Architecture

```
.
├── backend/
│   ├── main.py            # FastAPI app: dataset parsing, training, prediction, UMAP, PDF report endpoints
│   ├── parser.py          # FASTA parsing, physicochemical + Stachelhaus + k-mer feature extraction
│   ├── trainer.py         # RF / XGBoost / SVM training on homology-aware split, real metric computation
│   ├── predictor.py       # Single-sequence inference + Mahalanobis-distance novelty scoring
│   ├── umap_engine.py     # UMAP dimensionality reduction for sequence-space visualization
│   ├── explainer.py       # Feature importance charts, Stachelhaus heatmaps, SHAP-style waterfall plots
│   └── run_pipeline.py    # CLI entry point to run the full pipeline outside the API
├── frontend/               # Vanilla HTML/JS/CSS dashboard (Plotly charts, no build step)
├── datasets/
│   └── bio_dataset.fasta  # MIBiG protein sequences (BGC header format)
├── trained_models/        # Persisted RF model + encoders + feature column list
└── reports/                # Generated UMAP plot + PDF analysis report
```

## How It Works

1. **Parsing** (`parser.py`) — reads MIBiG-format FASTA headers, extracts amino acid composition, physicochemical properties (molecular weight, isoelectric point, GRAVY hydrophobicity, instability index via Biopython), 2-mer frequency features, and the 10-position Stachelhaus code (the amino-acid signature historically used to predict adenylation domain substrate specificity in NRPS biology). Protein functional class (`domain_type`) is derived from keyword matching against the protein's stated function.
2. **Training** (`trainer.py`) — a homology-aware split groups sequences by a shared sequence prefix into clusters before splitting 80/20, reducing near-duplicate leakage between train and test. RF, XGBoost, and SVM are trained independently and evaluated on the same held-out test set.
3. **Prediction** (`predictor.py`) — given a new sequence, extracts the same feature set and returns the predicted domain type, per-class probabilities, and a novelty score computed via Mahalanobis distance to each class's feature centroid from training data.
4. **Visualization** (`umap_engine.py`, `explainer.py`) — UMAP projects the full feature space to 2D for exploring sequence clusters; feature importance and Stachelhaus heatmaps explain what the model is keying on.

## Running It

> **Note:** `trained_models/rf_model.pkl` (~220MB) is excluded from this git repo (exceeds GitHub's file size limits). Run the training step below once to regenerate it locally — it's included in the downloadable zip for convenience but won't be tracked if you push this to GitHub.

```bash
cd backend
pip install -r requirements.txt
python main.py
```

The FastAPI server starts on port 800 and serves the frontend dashboard directly. Use the dashboard to parse the dataset, train models, view real metrics, and run predictions on new sequences.

Or run the pipeline standalone without the API:
```bash
python backend/run_pipeline.py
```

## Tech Stack

- **Backend**: FastAPI, Uvicorn
- **ML**: scikit-learn (Random Forest, SVM), XGBoost
- **Bioinformatics**: Biopython (ProteinAnalysis for physicochemical properties)
- **Dimensionality reduction**: UMAP
- **Reporting**: ReportLab (PDF generation)
- **Frontend**: vanilla JS + Plotly.js (no build step required)

## Limitations (stated honestly)

- Organism names shown in the dataset preview are inferred for display purposes from a curated list of known NRP/PKS-producing organisms (mapped deterministically from the BGC cluster ID) — they are not experimentally confirmed per-sequence annotations.
- `domain_type` labels come from keyword matching on stated protein function, not independent expert curation — a reasonable, common practice for weak/distant supervision in bioinformatics, but not equivalent to manually verified ground truth.
- SVM is trained on a 5,000-sequence subsample of the training set (full-set RBF-kernel SVM does not scale tractably to 37k+ rows); RF and XGBoost are trained on the full training set.
- Class imbalance (81% single majority class) limits achievable macro-F1 without further techniques (e.g. oversampling, class-specific thresholds) not yet implemented here.

## License

MIT.
