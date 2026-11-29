"""Demo: classify a news article as fake or real with the saved TF-IDF + Logistic Regression model.

Usage:
    python predict.py "full article text here"
    python predict.py --file article.txt
    python predict.py --file article.txt --threshold -0.17   # tuned threshold (higher recall, more false alarms)
"""
import argparse
import re
import joblib


def mask_text(text):
    """Same masking rule as the notebooks: remove website names and a short publisher tag at the end."""
    text = str(text)
    text = re.sub(r"\b[\w-]+\.(com|net|org|co\.uk|info|tv)\b", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s[\|–—-]\s*\S+(\s\S+)?$", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("text", nargs="?", help="article text")
    p.add_argument("--file", help="path to a text file with the article")
    p.add_argument("--model", default="models/tfidf_logreg.pkl")
    p.add_argument("--threshold", type=float, default=0.0, help="decision threshold on the model score (default 0)")
    a = p.parse_args()

    text = open(a.file, encoding="utf-8").read() if a.file else a.text
    if not text:
        p.error("give the article text or --file")
    if len(text.split()) < 50:
        print("Warning: the model was trained on articles of 50+ words; short input is unreliable.")

    model = joblib.load(a.model)
    score = float(model.decision_function([mask_text(text)])[0])
    label = "FAKE" if score > a.threshold else "REAL"
    print(f"Prediction: {label}  (score {score:+.3f}, threshold {a.threshold:+.3f})")
    print("Note: trained mostly on entertainment news (GossipCop); it does not transfer to other sources.")


if __name__ == "__main__":
    main()
