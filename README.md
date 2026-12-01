# Publisher-Invariant Fake News Detection under Cross-Source Distribution Shift

**Group F26-08** — Sanan Zahid (24L-2580), Noyan Siddiqui (24L-2593), Munam Ansari (24L-2525)

## Project Overview

This project investigates whether fake news detection models rely on publisher-specific patterns rather than actual article content. It evaluates model performance under random splits and publisher-held-out splits to study generalization to unseen publishers, and under cross-source splits (GossipCop and PolitiFact) to study generalization to an unseen source.

The project uses articles from FakeNewsNet (GossipCop and PolitiFact). Models are TF-IDF + Logistic Regression and Linear SVM, compared with a majority baseline (Naive Bayes was tested in Phases 3 and 4). Phase 5 adds a frozen sentence-embedding baseline (all-MiniLM-L6-v2 + Logistic Regression) and an adversarial publisher-invariant MLP (gradient reversal layer, lambda = 0, 0.5, 1.0). The encoder is not fine-tuned.

A Streamlit web app (`app.py`) lets you check an article with the saved model and browse the results.

**Main findings**

| Question | Result |
| --- | --- |
| Unseen publishers (Logistic Regression F1, 20 seeds) | 0.631 random vs 0.614 held-out; drop 0.017, 95% CI -0.023 to 0.057 |
| Is the publisher name a shortcut? | Publisher-only model: balanced accuracy 0.636 (random) falls to 0.500 (held-out); the text model does not depend mainly on it |
| Sentence embeddings (MiniLM + LR) | F1 0.583 random vs 0.599 held-out; same picture as TF-IDF |
| Does adversarial training help? | No measurable gain: held-out F1 0.589 / 0.593 / 0.587 for lambda = 0 / 0.5 / 1.0 |
| Unseen source | GossipCop to PolitiFact: recall 0.122, ROC-AUC 0.386 (below chance); the MiniLM and adversarial models are also at or below chance |
| Main error | Missed fake news; threshold tuning raises recall 0.541 to 0.649 but roughly doubles false alarms (GossipCop false positive rate 0.090 to 0.169) |

Conclusion: robust to unseen publishers inside one source, not robust to an unseen source; a publisher adversary does not help with either. Full details are in `report/`.

## Project Structure

```text
.
├── README.md
├── app.py                          Streamlit web app (GUI)
├── requirements.txt                packages for the web app only
├── requirements-notebooks.txt      packages for the notebooks (includes PyTorch and Jupyter)
├── predict.py                      command-line demo: classify a new article with the saved model
├── notebooks/
│   ├── Phase2.ipynb                Phase 2: data collection and cleaning
│   ├── Phase3.ipynb                Phase 3: model development
│   ├── Phase4.ipynb                Phase 4: evaluation and comparative analysis
│   └── Phase5.ipynb                Phase 5: 20-seed analysis, MiniLM baseline, adversarial training (writes results/)
├── datasets/
│   └── fakenewsnet_cleaned_final.csv   (and the other dataset files)
├── models/
│   └── tfidf_logreg.pkl            final TF-IDF + Logistic Regression pipeline
├── results/                        tables, figures and embeddings written by Phase5.ipynb
├── reports/                        earlier phase reports (Phase 1 to Phase 4)
└── report/
    └── F26-08_Final_Report.pdf     final report
```

## Requirements

* Python 3.11 or later (tested in Google Colab, CPU only)
* **Web app and `predict.py`:** `requirements.txt` (streamlit, scikit-learn 1.6.1, numpy, pandas, joblib)
* **Notebooks:** `requirements-notebooks.txt` (numpy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, scipy 1.16.3, matplotlib 3.10.0, sentence-transformers 5.7.0, torch 2.14.1 (CPU build), joblib, jupyter)
* Internet access the first time Phase 5 runs, to download the all-MiniLM-L6-v2 weights from Hugging Face

The saved model was created with scikit-learn 1.6.1. Use that version to load it without warnings.

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/noyansiddiqui99-maker/Publisher-Invariant-Fake-News-Detection-under-Cross-Source-Distribution-Shift-.git
cd Publisher-Invariant-Fake-News-Detection-under-Cross-Source-Distribution-Shift-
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

For the web app and `predict.py`:

```bash
pip install -r requirements.txt
```

For the notebooks (Phase 4 and Phase 5):

```bash
pip install -r requirements-notebooks.txt
```

### 4. Add the dataset (notebooks only)

The notebooks read `fakenewsnet_cleaned_final.csv` from the folder they are run in. Copy it next to the notebooks:

```bash
cp datasets/fakenewsnet_cleaned_final.csv notebooks/
```

On Windows, use `copy datasets\fakenewsnet_cleaned_final.csv notebooks\`.

The file is used by both the Phase 4 and Phase 5 notebooks.

## Web App (GUI)

The app is built with Streamlit. Run it from the repository root:

```bash
streamlit run app.py
```

It opens in your browser at `http://localhost:8501`. Press `Ctrl+C` in the terminal to stop it.

The app has three tabs:

* **Check article:** paste an article (or load a sample), click *Check article* and get FAKE or REAL with the model score. A sidebar slider sets the decision threshold, with buttons for the default (0) and the tuned value (-0.162). A "Why this prediction?" section shows the words that pushed the score toward fake or real, and the result can be downloaded as a CSV.
* **Results:** the tables and figures saved in `results/` by the Phase 5 notebook.
* **About:** project summary, main findings and limitations.

The app uses the saved TF-IDF + Logistic Regression model only. It applies the same masking rule as the notebooks (through `predict.py`), and the score is not a probability. It gives a model prediction based on writing style and is not a fact check.

A hosted copy can be deployed on Streamlit Community Cloud: choose `app.py` as the main file and Python 3.12.

## Usage (Notebooks)

### Phase 4 — Evaluation and Comparative Analysis

```bash
cd notebooks
jupyter notebook Phase4.ipynb
```

Phase 4 evaluates multiple machine learning models using random and publisher-held-out splits (5 seeds). It also investigates publisher-related bias and model performance across publishers and sources. Runtime is about 80 seconds.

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

```bash
cd notebooks
jupyter notebook Phase5.ipynb
```

Phase 5 performs deeper analysis using masked article text and 20 different seeds (0 to 19). The TF-IDF part (sections 1 to 15) takes about 3 minutes. The MiniLM and adversarial parts (sections 16 and 17) were not timed.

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
* Near-duplicate check (repeated stories between train and test)
* Sentence-embedding baseline (all-MiniLM-L6-v2, frozen, + Logistic Regression): random vs held-out split and cross-source test
* Adversarial publisher-invariant training (MLP with a gradient reversal layer, lambda = 0, 0.5, 1.0): random vs held-out split and cross-source test (one seed)

Section 16 installs sentence-transformers with `%pip install -q sentence-transformers` if it is not already installed.

Generated outputs are saved inside the `results/` directory, including `phase5_*.csv` tables (for example `phase5_near_duplicates.csv`, `phase5_transformer_*.csv`, `phase5_adversarial_*.csv`) and the embeddings file `embeddings_minilm.npy`. The model-saving cell (section 14) fits the final TF-IDF + Logistic Regression model on all 2,095 articles and saves it to `models/tfidf_logreg.pkl`. The MiniLM and adversarial models are only evaluated in the notebook and are not saved.

## Using the Trained Model (Command Line)

`predict.py` loads the saved model, applies the same masking rule as the notebooks and prints FAKE or REAL with the model score.

```bash
python predict.py "paste the full article text here"
python predict.py --file article.txt
python predict.py --file article.txt --threshold -0.17
```

The last command uses a tuned threshold (about -0.17; the final 20-seed run chose -0.162 on average, see report Section 5.3), which finds more fake articles but gives more false alarms. Articles should have at least 50 words.

The model is trained mostly on GossipCop (entertainment) articles and is not reliable on other sources (see report, Section 5.2).

## Evaluation Approach

### Random Split

Articles are randomly divided into training and testing sets (80% / 20%) while maintaining the class distribution. Articles from the same publisher may appear in both sets.

### Publisher-Held-Out Split

The data is split based on publisher groups. Publishers in the testing set are not present in the training set.

This approach evaluates whether the model can generalize to publishers it has not previously seen.

### Cross-Source Evaluation

The model is trained on one source and tested on the other:

* GossipCop → PolitiFact
* PolitiFact → GossipCop

This evaluates performance when the source of the articles changes.

## Results

The notebooks generate performance tables, statistical comparisons, publisher-related analysis, error analysis, and visualizations in `results/`. These outputs are used in the final report (`report/F26-08_Final_Report.pdf`) and shown in the web app's Results tab.

## Reproducibility

* All splits use fixed seeds (Phase 5: 0 to 19; Phase 4: 5 seeds), and the adversarial network sets the PyTorch seed for each run, so a re-run with the versions in `requirements-notebooks.txt` gives the same numbers.
* Other scikit-learn versions can change how publishers are assigned to cross-validation folds, which slightly shifts the grouped cross-validation tables (for example, the Daily Mail false negative rate was 0.40 and became 0.47 on one re-run). The conclusions do not change.

## Data Note

FakeNewsNet provides only article URLs and titles. The article text was crawled by us (requests + BeautifulSoup): 2,549 of 6,000 attempted links returned text, and 2,095 articles remained after cleaning (548 fake, 1,547 real; 1,951 GossipCop, 144 PolitiFact; 385 publishers). The dataset file is for coursework use only.

## Notes

* The dataset file is required before running either notebook.
* Run the notebooks from the folder that contains the dataset so the file and output paths resolve correctly.
* Phase 5 creates the `results/` directory automatically.
* Phase 4 outputs are saved in the current working directory.
* Running all cells in order is recommended.
* Run `streamlit run app.py` and `python predict.py` from the repository root so `models/` and `results/` are found.