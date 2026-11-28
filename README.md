# Publisher-Invariant Fake News Detection under Cross-Source Distribution Shift

## Project Overview

This project investigates whether fake news detection models rely on publisher-specific patterns rather than actual article content. It evaluates model performance under random splits and publisher-held-out splits to study generalization to unseen publishers.

The project uses articles from FakeNewsNet, covering GossipCop and PolitiFact, and compares different machine learning models and evaluation approaches.

## Project Structure

```text
Project/
├──phase1.ipynb
├──phase2.ipynb
├──phase3.ipynb
├── Phase4.ipynb
├── Phase5.ipynb
├── fakenewsnet_cleaned_final.csv
│
├── phase4_all_runs.csv
├── phase4_summary.csv
├── phase4_drop_table.csv
├── phase4_publisher_shortcut.csv
├── phase4_publisher_bias.csv
├── phase4_chart_models.png
├── phase4_chart_publishers.png
│
└── results/
    ├── phase5_all_runs.csv
    ├── phase5_drop_table.csv
    ├── phase5_publisher_shortcut.csv
    ├── phase5_purity.csv
    ├── phase5_cross_source.csv
    ├── phase5_publisher_errors.csv
    ├── phase5_source_errors.csv
    ├── phase5_threshold.csv
    └── phase5_top_features.csv
```

## Requirements

* Python 3.9 or later
* Jupyter Notebook
* pandas
* numpy
* matplotlib
* scikit-learn
* scipy

## Setup Instructions

### 1. Clone the repository

```bash
git clone <repository-url>
cd <repository-folder>
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows**

```bash
venv\Scripts\activate
```

**macOS / Linux**

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install pandas numpy matplotlib scikit-learn scipy jupyter
```

### 4. Add the dataset

Place the cleaned dataset file in the same directory as the notebooks:

```text
fakenewsnet_cleaned_final.csv
```

The dataset is used by both Phase 4 and Phase 5 notebooks.

## Usage

### Phase 4 — Evaluation and Comparative Analysis

Open and run:

```bash
jupyter notebook Phase4.ipynb
```

Phase 4 evaluates multiple machine learning models using random and publisher-held-out splits. It also investigates publisher-related bias and model performance across publishers and sources.

The notebook includes:

* Data cleaning and preprocessing
* Random and publisher-held-out evaluation
* Logistic Regression, Linear SVM, Naive Bayes, and Majority Baseline
* Accuracy, balanced accuracy, precision, recall, F1-score, and ROC-AUC
* Comparison of performance across different splits
* Publisher shortcut analysis
* Publisher bias analysis
* Feature analysis

The notebook generates CSV tables and figures for further analysis.

### Phase 5 — Output and Analysis

Open and run:

```bash
jupyter notebook Phase5.ipynb
```

Phase 5 performs deeper analysis using masked article text and 20 different seeds.

It includes:

* Random split vs publisher-held-out split
* Bootstrap confidence intervals and Wilcoxon statistical testing
* Publisher-only shortcut experiment
* Publisher label purity analysis
* Cross-source testing between GossipCop and PolitiFact
* Error analysis by publisher and source
* Threshold tuning
* PolitiFact sample weighting
* Top feature analysis
* Figures and summary of findings

Generated outputs are saved inside the `results/` directory.

## Evaluation Approach

### Random Split

Articles are randomly divided into training and testing sets while maintaining the class distribution. Articles from the same publisher may appear in both sets.

### Publisher-Held-Out Split

The data is split based on publisher groups. Publishers in the testing set are not present in the training set.

This approach evaluates whether the model can generalize to publishers it has not previously seen.

### Cross-Source Evaluation

The model is trained on one source and tested on the other:

* GossipCop → PolitiFact
* PolitiFact → GossipCop

This evaluates performance when the source of the articles changes.

## Results

The notebooks generate performance tables, statistical comparisons, publisher-related analysis, error analysis, and visualizations.

The generated outputs are used for the Phase 6 report and to analyze the effect of publisher distribution shift on fake news detection.

## Notes

* The dataset file is required before running either notebook.
* Run the notebooks from the project directory so the dataset and output paths resolve correctly.
* Phase 5 creates the `results/` directory automatically.
* Phase 4 outputs are saved in the current working directory.
* Running all cells in order is recommended.
