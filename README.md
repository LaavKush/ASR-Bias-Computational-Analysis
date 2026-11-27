<div align="center">

# ASR Bias & Downstream Computational Social Science Analysis

**A Multi-Platform Empirical Investigation into How Automated Speech Recognition Errors Propagate into Sentiment Analysis, Stance Classification, and Misinformation Alignment**

<p align="center">
  <img src="https://img.shields.io/badge/Corpus-MonoTED_(846_Speakers_%7C_194h)-1b365d?style=for-the-badge" alt="Corpus">
  <img src="https://img.shields.io/badge/ASR_Platforms-7_Commercial_Systems-244c7a?style=for-the-badge" alt="ASR Systems">
  <img src="https://img.shields.io/badge/Downstream_Tasks-Sentiment_%7C_Stance_%7C_Misinformation-2e6396?style=for-the-badge" alt="Downstream Tasks">
  <img src="https://img.shields.io/badge/Fairness_Audit-Gender_%7C_Race_%7C_L1%2FL2_%7C_WPS-387ab3?style=for-the-badge" alt="Fairness Audit">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Transformers-DistilBERT_%7C_BART-ff6f00?style=flat-square&logo=huggingface&logoColor=white" alt="Transformers">
  <img src="https://img.shields.io/badge/Embeddings-LaBSE_%7C_MPNet-4a5568?style=flat-square" alt="Embeddings">
  <img src="https://img.shields.io/badge/ML_Stack-Scikit--Learn_%7C_XGBoost-2b6cb0?style=flat-square&logo=scikitlearn&logoColor=white" alt="ML Stack">
  <img src="https://img.shields.io/badge/Audio_Processing-Librosa_(16--d_Acoustic)-008080?style=flat-square" alt="Audio">
  <img src="https://img.shields.io/badge/Lexical_Engine-FlashText_%7C_SVD-553c9a?style=flat-square" alt="Lexical">
</p>

<br>

[Overview](#1-project-overview) • [Methodology](#2-end-to-end-methodology) • [Cross-Platform Results](#3-key-results--cross-platform-rankings) • [Analytical Pipelines](#4-analytical-pipelines) • [Repository Structure](#5-repository-structure) • [Reproducibility](#6-getting-started--reproducibility)

</div>

---

## 1. Project Overview

Automated Speech Recognition (ASR) systems transcribe spoken audio into text that routinely feeds downstream Natural Language Processing (NLP) and Computational Social Science (CSS) pipelines. Standard ASR benchmarks rely almost exclusively on **Word Error Rate (WER)**—a surface-level lexical metric that treats all word substitutions, insertions, and deletions equally.

> **Core Thesis:** Lexical accuracy does not guarantee semantic fidelity. A single deleted negation (*"found **no** evidence"* $\rightarrow$ *"found evidence"*) or substituted adjective (*"loathed"* $\rightarrow$ *"loved"*) barely alters WER while completely inverting downstream predictions.

This repository presents a systematic, cross-platform audit of **846 TED Talk transcripts ($\approx 194\text{ hours}$, $\approx 1.8\text{M words}$)** from the **MonoTED** corpus across **seven commercial ASR platforms**. We quantify how transcription errors degrade downstream model performance, trigger prediction flips, and disproportionately impact specific demographic and acoustic subgroups.

### Research Questions

| Dimension | Investigative Focus |
| :--- | :--- |
| **Error Propagation** | To what extent does higher WER correlate with downstream prediction shifts across sentiment, stance, and misinformation tasks? |
| **Task Vulnerability** | Which computational social science tasks exhibit the sharpest degradation when exposed to noisy ASR transcripts? |
| **Demographic & Acoustic Fairness** | Do ASR-induced distortions disproportionately affect second-language ($L_2$) speakers, minority racial/ethnic groups, gender groups, or extreme speaking rates? |
| **Representation Robustness** | Which text representations (TF-IDF, DistilBERT, LaBSE) and acoustic features best preserve downstream task integrity under transcription noise? |

---

## 2. End-to-End Methodology

The analytical workflow spans five integrated stages—from multimodal data ingestion and task-specific labeling to demographic fairness auditing and cross-task synthesis.

<div align="center">
  <br>
  <img src="Methodology.png" alt="End-to-End Methodology Diagram" width="100%">
  <p><em>Figure 1: Five-stage analytical pipeline covering multi-source ingestion, task-specific labeling, demographic/acoustic bias analysis, multimodal and classical modeling, and cross-platform synthesis.</em></p>
  <br>
</div>

### Evaluated ASR Systems

| Identifier | Commercial Platform | Mean Corpus WER ($\downarrow$) | Identifier | Commercial Platform | Mean Corpus WER ($\downarrow$) |
| :--- | :--- | :---: | :--- | :--- | :---: |
| **`YT`** | YouTube | `0.050` | **`BJ`** | BlueJeans | `0.081` |
| **`MS`** | Microsoft Stream | `0.061` | **`ZM`** | Zoom | `0.083` |
| **`FB`** | Facebook / Meta | `0.069` | **`GM`** | Google Meet | `0.087` |
| **`WX`** | WebEx | `0.117` | — | — | — |

---

## 3. Key Results & Cross-Platform Rankings

Across all three downstream tasks, lower WER generally aligns with stronger semantic preservation, though task-specific vulnerabilities diverge across platforms:

| Composite Rank | Platform | WER ($\downarrow$) | Sentiment Shift ($\downarrow$) | Stance Accuracy ($\uparrow$) | Misinformation Alignment ($\uparrow$) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | **YouTube (`YT`)** | `0.050` | `10.76%` | `0.7650` | `0.9792` |
| **2** | **Microsoft (`MS`)** | `0.061` | `12.41%` | `0.7565` | `0.9703` |
| **3** | **Facebook (`FB`)** | `0.069` | `15.25%` | `0.7116` | `0.9645` |
| **4** | **Google Meet (`GM`)** | `0.087` | `15.48%` | `0.7258` | `0.9597` |
| **5** | **BlueJeans (`BJ`)** | `0.081` | `15.96%` | `0.7021` | `0.9637` |
| **6** | **Zoom (`ZM`)** | `0.083` | `15.13%` | `0.6761` | `0.9536` |
| **7** | **WebEx (`WX`)** | `0.117` | `19.50%` | `0.6170` | `0.9288` |

### Principal Findings

* **Stance Classification is Most Fragile:** Stance predictions suffer the sharpest degradation under noisy transcription—dropping from `0.7650` accuracy on YouTube down to `0.6170` on WebEx—with contradiction and critical statements exhibiting the highest flip rates.
* **Persistent Semantic Drift at Low WER:** Even the top-performing ASR platform (`YT`, $\text{WER} = 0.050$) induces discrete sentiment label shifts in **`10.76%`** of transcripts, confirming that low word error rates do not guarantee downstream semantic safety.
* **Demographic Disparities:** Second-language ($L_2$) speakers and underrepresented racial/ethnic subgroups experience elevated semantic drift and prediction flip rates, most visibly on higher-WER platforms such as WebEx.
* **Non-Linear Speech Rate Sensitivity:** Extreme speaking rates—both **Very Fast** and **Very Slow** Words-Per-Second (WPS) quartiles—incur substantially higher sentiment shift rates than moderate-paced speech.

---

## 4. Analytical Pipelines

### 4.1 Exploratory Data Analysis & Corpus Profiling (`Research.ipynb`)
* **Dataset Architecture:** Integrates 846 MonoTED speakers with human-verified reference transcripts, `.sph` audio recordings, platform WER tables, and speaker metadata (`Gender`, `Race`, `Language`, `Age`, `WPS`, `New Dale-Chall Readability`, and `F0mean` fundamental frequency).
* **Statistical Diagnostics:** Conducts $1.5 \times \text{IQR}$ outlier profiling, removes collinear acoustic/length variables (`f0median`, raw duration, and raw word counts), and exports normalized text (`final_normalized_dataset.csv`) and multimodal (`combined_audio_mapping.csv`) datasets.

### 4.2 Sentiment Analysis & Multimodal Ablation (`SentimentAnalysis.ipynb`)
* **Polarity Scoring & Discretization:** Computes continuous polarity scores $s \in [-1, +1]$ via `distilbert-base-uncased-finetuned-sst-2-english`, mapped into *Positive* ($s > 0.2$), *Neutral* ($\lvert s \rvert \le 0.2$), and *Negative* ($s < -0.2$). A **Sentiment Shift** is recorded whenever an ASR transcript alters the reference label.
* **Acoustic-Text Ablation:** Evaluates classical TF-IDF baselines (Logistic Regression, Multinomial Naive Bayes, Random Forest) alongside a Random Forest ablation contrasting **768-d DistilBERT embeddings**, **16-d Librosa acoustic features** (RMS energy mean/std, pause ratio, 13 MFCC means), and **concatenated multimodal vectors**.

### 4.3 Stance Classification (`Stance_Classification.ipynb` & `Stance_Classification_ML_Algorithms.ipynb`)
* **Zero-Shot vs. Dense Multilingual Embeddings:** Contrasts NLI zero-shot baselines (`facebook/bart-large-mnli` and `typeform/distilbert-base-uncased-mnli`) against dense **LaBSE** (`768-d`) and **MPNet** sentence embeddings clustered via K-Means ($k=3$) into *Supportive*, *Neutral*, and *Critical* pseudo-labels.
* **Supervised Benchmarking:** Evaluates a class-balanced **Linear SVM** ($F_1 = 0.952 \pm 0.015$ on reference embeddings) against TF-IDF baselines (SVM, Logistic Regression, Naive Bayes, Random Forest) using a stratified `80:10:10` train/validation/test split.

### 4.4 Misinformation Alignment (`Misinformation_Information.ipynb`)
* **SVD Lexicon & Alignment Metric:** Builds a $\approx 2{,}000$-term reference lexicon using TF-IDF ($1\text{--}3$ n-grams) and Truncated SVD ($\cos \ge 0.55$). Evaluates ASR lexical retention via **FlashText** keyword recall/precision, TF-IDF cosine semantic similarity, and the composite **Misinformation Alignment Score (MAS)**:
  $$\text{MAS} = 0.6 \times \text{Keyword Recall} + 0.4 \times \text{Semantic Similarity}$$
* **Chunk-Level Classification:** Segments transcripts into 120-word windows ($\ge 2$ lexicon hits = positive, $0$ hits = negative, $1$ hit excluded as ambiguous) and measures degradation for **Logistic Regression** ($F_1 = 0.9997$) and **XGBoost** ($F_1 = 0.9951$) across aligned ASR chunks.

<details>
<summary><strong>View Optimal Model Configurations & Reference Benchmarks</strong></summary>
<br>

| Task | Representation / Feature Set | Optimal Classifier | Key Hyperparameters | Reference Performance |
| :--- | :--- | :--- | :--- | :---: |
| **Sentiment** | TF-IDF (`5,000` features, `1-2` n-grams) | Logistic Regression | `C=1`, `solver=lbfgs`, `class_weight=balanced` | Macro-$F_1 = 0.4170$ |
| **Stance** | `sentence-transformers/LaBSE` (`768-d`) | Linear SVM | `kernel=linear`, `C=1`, `gamma=scale` | $F_1 = 0.952 \pm 0.015$ |
| **Misinformation** | TF-IDF (`50,000` features, sublinear TF) | Logistic Regression | `C=100`, L2 penalty, `class_weight=balanced` | $F_1 = 0.9997$ |
| **Misinformation** | TF-IDF (`50,000` features, sublinear TF) | XGBoost | `n_estimators=400`, `max_depth=6`, `lr=0.05` | $F_1 = 0.9951$ |

</details>

---

## 5. Repository Structure

```text
ASR-Bias-Computational-Analysis/
├── Methodology.png                              # End-to-end 5-stage pipeline architecture diagram
├── Research.ipynb                               # Data ingestion, MonoTED EDA, IQR & WER profiling
├── SentimentAnalysis.ipynb                      # DistilBERT scoring, WPS, shifts & multimodal ablation
├── Stance_Classification.ipynb                  # Zero-shot stance labelling & demographic flip rates
├── Stance_Classification_ML_Algorithms.ipynb    # LaBSE/MPNet embeddings, K-Means & SVM benchmarks
├── Misinformation_Information.ipynb             # SVD lexicon, MAS metric & chunk-level LR/XGBoost
└── README.md                                    # Project overview, methodology & empirical findings
```

> **Note on Data & Artifacts:** Raw MonoTED `.sph` audio files, merged datasets (`combined_audio_mapping.csv`, `final_normalized_dataset.csv`), and intermediate CSV/NPZ outputs are generated dynamically at runtime or fetched from external storage within the notebooks.

---

## 6. Getting Started & Reproducibility

### Environment Setup

Install the required Python (`3.9+`) dependencies for transformer inference, sentence embeddings, audio processing, and classical machine learning:

```bash
pip install torch transformers sentence-transformers scikit-learn xgboost librosa flashtext scipy pandas numpy matplotlib seaborn gdown
```

### Execution Pipeline

Run the notebooks sequentially in the root directory to reproduce intermediate artifacts and downstream evaluation tables:

1. **Corpus Assembly & EDA (`Research.ipynb`):** Downloads the MonoTED archive, joins `names_and_labels.csv` with reference transcripts and platform `wer.csv`, and generates `final_normalized_dataset.csv` and `combined_audio_mapping.csv`.
2. **Sentiment Analysis (`SentimentAnalysis.ipynb`):** Computes reference/ASR sentiment labels, calculates speaking-rate quartiles, runs demographic shift analyses, and executes the multimodal audio-text ablation *(requires `.sph` audio files)*.
3. **Stance Classification (`Stance_Classification.ipynb` $\rightarrow$ `Stance_Classification_ML_Algorithms.ipynb`):** Generates zero-shot and LaBSE/MPNet embedding-based stance predictions, computes group-wise flip rates, and benchmarks classical vs. embedding classifiers.
4. **Misinformation Alignment (`Misinformation_Information.ipynb`):** Constructs the SVD-expanded domain lexicon, computes transcript-level MAS and meaning drift, and evaluates chunk-level Logistic Regression and XGBoost classifiers.

---

## 7. Methodological Caveats & Reporting Scope

* **Lexical vs. Semantic Fidelity:** A low WER does not guarantee meaning preservation; infrequent errors on negations, modals, or named entities disproportionately drive downstream label flips.
* **Pseudo-Labels in Stance Modeling:** Supervised stance benchmarks rely on K-Means clusters mapped to stance categories rather than independent human annotations.
* **Lexicon-Defined Misinformation Labels:** High chunk-level classification metrics reflect model fidelity to the reference-derived lexicon rule rather than external fact-checking ground truth.
* **Subgroup Sample Sizes:** Certain demographic subgroups (e.g., Latino speakers, $n = 14$) contain small sample sizes and should be interpreted alongside sample counts and confidence intervals.

---

## 8. References

* **MonoTED Benchmark Repository:** [NEU-SNS/MonoTED](https://github.com/NEU-SNS/MonoTED)
