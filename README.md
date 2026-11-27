# ASR Bias & Downstream Computational Social Science Analysis

**Evaluating how Automated Speech Recognition (ASR) transcription errors propagate into Sentiment Analysis, Stance Classification, and Misinformation Alignment across seven commercial platforms.**

[Project Overview](#project-overview) • [End-to-End Methodology](#end-to-end-methodology) • [Key Results](#key-results--cross-platform-rankings) • [Analytical Modules](#analytical-modules) • [Repository Structure](#repository-structure) • [Getting Started](#getting-started)

---

## Project Overview

Automated Speech Recognition (ASR) systems transcribe spoken audio into text that routinely feeds downstream Natural Language Processing (NLP) and Computational Social Science (CSS) pipelines. Standard ASR evaluations rely almost exclusively on **Word Error Rate (WER)**—a surface-level lexical metric that fails to capture semantic distortion. A single deleted negation (*"found **no** evidence"* $\rightarrow$ *"found evidence"*) or substituted adjective (*"loathed"* $\rightarrow$ *"loved"*) can invert downstream model predictions.

This repository presents a systematic, multi-platform study evaluating **846 TED Talk transcripts (~194 hours, ~1.8M words)** from the **MonoTED** corpus across **seven commercial ASR platforms**. We quantify how transcription errors degrade task accuracy, trigger prediction flips, and disproportionately impact specific speaker demographics and speech conditions.

### Core Research Questions

1. **Error Propagation:** To what extent does higher WER correlate with downstream prediction shifts across sentiment, stance, and misinformation tasks?
2. **Task Vulnerability:** Which computational social science tasks are most fragile when exposed to noisy ASR transcripts?
3. **Demographic & Acoustic Fairness:** Do ASR-induced downstream distortions disproportionately affect non-native ($L_2$) speakers, minority racial/ethnic groups, gender groups, or fast/slow speaking rates?
4. **Feature & Model Robustness:** Which text representations (TF-IDF, DistilBERT, LaBSE) and acoustic features best preserve downstream task integrity?

---

## End-to-End Methodology

Our workflow spans five integrated stages—from multimodal data ingestion to cross-task fairness synthesis:

<p align="center">
  <img src="docs/Methodology.png" alt="End-to-End Research Methodology" width="100%">
</p>

### Evaluated ASR Platforms

| Code | Platform | Mean WER ($\downarrow$) | Code | Platform | Mean WER ($\downarrow$) |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **`YT`** | YouTube | `0.050` | **`BJ`** | BlueJeans | `0.081` |
| **`MS`** | Microsoft Stream | `0.061` | **`ZM`** | Zoom | `0.083` |
| **`FB`** | Facebook / Meta | `0.069` | **`GM`** | Google Meet | `0.087` |
| **`WX`** | WebEx | `0.117` | | | |

---

## Key Results & Cross-Platform Rankings

Across all downstream tasks, lower WER generally tracks with stronger semantic preservation, though platform-specific vulnerabilities emerge depending on the task:

| Overall Rank | Platform | WER ($\downarrow$) | Sentiment Shift ($\downarrow$) | Stance Accuracy ($\uparrow$) | Misinformation Alignment ($\uparrow$) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | **YouTube (`YT`)** | `0.050` | `10.76%` | `0.7650` | `0.9792` |
| **2** | **Microsoft (`MS`)** | `0.061` | `12.41%` | `0.7565` | `0.9703` |
| **3** | **Facebook (`FB`)** | `0.069` | `15.25%` | `0.7116` | `0.9645` |
| **4** | **Google Meet (`GM`)** | `0.087` | `15.48%` | `0.7258` | `0.9597` |
| **5** | **BlueJeans (`BJ`)** | `0.081` | `15.96%` | `0.7021` | `0.9637` |
| **6** | **Zoom (`ZM`)** | `0.083` | `15.13%` | `0.6761` | `0.9536` |
| **7** | **WebEx (`WX`)** | `0.117` | `19.50%` | `0.6170` | `0.9288` |

### Key Takeaways

* **Stance is Highly Fragile:** Stance classification exhibits the sharpest degradation under noisy transcription (dropping from `0.7650` accuracy on YouTube down to `0.6170` on WebEx), particularly on contradiction and critical statements.
* **Demographic Disparities:** Second-language ($L_2$) speakers and underrepresented demographic groups experience higher semantic drift and task flip rates, especially on higher-WER platforms such as WebEx.
* **Speech Rate Sensitivity:** Extreme speaking rates—both **Very Fast** and **Very Slow** Words-Per-Second (WPS) quartiles—exhibit elevated sentiment shift rates compared to moderate-paced speech.
* **WER Does Not Guarantee Semantic Safety:** Even the top-performing ASR system induces sentiment shifts in **>10%** of transcripts, confirming that low word error rates do not guarantee downstream semantic fidelity.

---

## Analytical Modules

### 1. Exploratory Data Analysis (`Research.ipynb`)
* **Corpus:** 846 MonoTED speakers with human-verified reference transcripts, `.sph` audio files, and speaker metadata (`Gender`, `Race`, `Language`, `Age`, `WPS`, `New Dale-Chall Readability`, and `F0mean` fundamental frequency).
* **Diagnostics:** Performs $1.5 \times \text{IQR}$ outlier profiling, feature collinearity pruning (`f0median`, raw duration/word counts), and joins platform WER metrics.

### 2. Sentiment Analysis (`SentimentAnalysis.ipynb`)
* **Labelling & Shift Detection:** Generates continuous polarity scores $s \in [-1, +1]$ via `distilbert-base-uncased-finetuned-sst-2-english`, discretized into *Positive* ($s > 0.2$), *Neutral* ($|s| \le 0.2$), and *Negative* ($s < -0.2$). A **Sentiment Shift** occurs whenever an ASR transcript alters the reference category.
* **Multimodal Ablation:** Evaluates classical TF-IDF classifiers (Logistic Regression, Naive Bayes, Random Forest) alongside a Random Forest ablation comparing **768-d DistilBERT embeddings**, **16-d Librosa acoustic features** (RMS energy mean/std, pause ratio, 13 MFCC means), and **combined multimodal features**.

### 3. Stance Classification (`Stance_Classification.ipynb` & `Stance_Classification_ML_Algorithms.ipynb`)
* **Zero-Shot & Embedding Pipelines:** Contrasts NLI zero-shot baselines (`facebook/bart-large-mnli` / `typeform/distilbert-base-uncased-mnli`) with dense multilingual **LaBSE** (`768-d`) and **MPNet** representations clustered via K-Means ($k=3$) into *Supportive*, *Neutral*, and *Critical* pseudo-labels.
* **Supervised Classification:** Trains a balanced **Linear SVM** ($F_1 = 0.952 \pm 0.015$ on reference embeddings) and benchmarks against TF-IDF baselines (SVM, Logistic Regression, Naive Bayes, Random Forest) across an 80:10:10 stratified split.

### 4. Misinformation Alignment (`Misinformation_Information.ipynb`)
* **Lexicon & Semantic Metrics:** Constructs a ~2,000-term domain lexicon from reference transcripts using TF-IDF ($1\text{--}3$ n-grams) and Truncated SVD ($\cos \ge 0.55$). Evaluates ASR retention via **FlashText** keyword recall/precision, TF-IDF cosine semantic similarity, and the composite **Misinformation Alignment Score (MAS)**:
  $$\text{MAS} = 0.6 \times \text{Keyword Recall} + 0.4 \times \text{Semantic Similarity}$$
* **Chunk-Level Classification:** Segments transcripts into 120-word windows ($\ge 2$ lexicon hits = positive, $0$ hits = negative, $1$ hit excluded as ambiguous) and evaluates **Logistic Regression** ($F_1 = 0.9997$) and **XGBoost** ($F_1 = 0.9951$) degradation across aligned ASR chunks.

---

## Repository Structure

```text
ASR-Bias-Computational-Analysis/
│
├── docs/
│   ├── Methodology.png                             # End-to-end 5-stage pipeline diagram
│   └── ASR_Bias_Computational_Analysis_Detailed_Documentation.md
│
├── Research.ipynb                                  # Data ingestion, MonoTED EDA, IQR & WER analysis
├── SentimentAnalysis.ipynb                         # DistilBERT scoring, WPS, shifts & multimodal ablation
├── Stance_Classification.ipynb                     # Zero-shot stance labelling & demographic flip rates
├── Stance_Classification_ML_Algorithms.ipynb       # LaBSE/MPNet embeddings, K-Means & SVM benchmarks
├── Misinformation_Information.ipynb                # SVD lexicon, MAS metric & chunk-level LR/XGBoost
│
├── Sentiment_Analysis/
│   ├── labels_sentiment.csv                        # Reference & ASR sentiment scores
│   ├── labels_sentiment_with_wps.csv               # Sentiment enriched with speaking-rate quartiles
│   ├── labels_sentiment_with_shifts.csv            # Binary platform shift indicators
│   ├── audio_features_df.csv                       # 16-d Librosa acoustic features
│   └── platform_embeddings_with_reference.npz      # Pooled DistilBERT hidden-state embeddings
│
├── Stance Classification/
│   ├── stance_dataset.csv                          # Cluster-derived pseudo-labels
│   └── final_dataset.csv                           # Multi-platform stance predictions
│
├── Misinformation Alignment/
│   ├── final_misinformation_dataset.csv            # Transcript-level MAS, drift & keyword metrics
│   ├── misinfo_outputs/                            # Demographic heatmaps & platform summaries
│   └── misinfo_ml_outputs/                         # Chunk-level LR/XGBoost evaluation tables
│
├── MonoTED_Audio/                                  # Raw .sph speech files (external storage)
└── README.md
```

---

## Getting Started

### Prerequisites

* Python 3.9+
* PyTorch, Hugging Face `transformers`, `sentence-transformers`
* `scikit-learn`, `xgboost`, `librosa`, `flashtext`, `scipy`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `gdown`

```bash
pip install torch transformers sentence-transformers scikit-learn xgboost librosa flashtext scipy pandas numpy matplotlib seaborn gdown
```

### Recommended Execution Order

1. **Data Preparation & EDA:** Run `Research.ipynb` to download the MonoTED archive, join `names_and_labels.csv` with reference transcripts and platform `wer.csv`, and generate normalized datasets (`final_normalized_dataset.csv` and `combined_audio_mapping.csv`).
2. **Sentiment Pipeline:** Run `SentimentAnalysis.ipynb` (requires access to `.sph` audio files in `MonoTED_Audio/` for acoustic feature extraction).
3. **Stance Pipeline:** Run `Stance_Classification.ipynb` followed by `Stance_Classification_ML_Algorithms.ipynb` for zero-shot, embedding-based, and TF-IDF model evaluations.
4. **Misinformation Alignment Pipeline:** Run `Misinformation_Information.ipynb` to build the SVD lexicon, compute MAS across platforms, and evaluate chunk-level classifiers.

---

## Methodological Caveats & Limitations

* **Lexical vs. Semantic Accuracy:** A low WER does not guarantee semantic fidelity; rare errors on negations or entities disproportionately drive downstream label flips.
* **Pseudo-Labels in Stance:** Supervised stance benchmarks rely on K-Means clusters mapped to stance categories rather than independent human annotations.
* **Lexicon-Defined Misinformation Labels:** High chunk-level classification metrics reflect fidelity to the reference-derived lexicon rule rather than external fact-checking ground truth.
* **Subgroup Sample Sizes:** Certain demographic subgroups (e.g., Latino speakers, $n = 14$) have small sample counts and should be interpreted alongside sample size and confidence bounds.

---

## References & Links

* **Detailed Technical Documentation:** [`docs/ASR_Bias_Computational_Analysis_Detailed_Documentation.md`](docs/ASR_Bias_Computational_Analysis_Detailed_Documentation.md)
* **MonoTED WER Benchmark Source:** [NEU-SNS/MonoTED](https://github.com/NEU-SNS/MonoTED)
