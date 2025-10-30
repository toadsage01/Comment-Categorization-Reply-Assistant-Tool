import os
import sys
import joblib
import random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils import preprocess_text, postprocess_category, rule_predict

MODEL_PATH = os.path.join(ROOT, "comment_classifier.pkl")

EXAMPLES = [
    ("Praise/Support", "Amazing work! Loved the animation."),
    ("Sarcasm", "Great job ruining the layout again."),
    ("Critique", "This is so bad."),
    ("Constructive Criticism", "The pacing could be better in the middle."),
    ("Suggestion", "You should add a dark mode toggle."),
    ("Question", "How does this feature work?"),
    ("Spam/Promotion", "Buy now! 50% off — click here: http://bit.ly/deal"),
    ("Irrelevant/Spam", "Check out my channel unrelated to this topic."),
    ("Abusive/Hate/Threat", "This is trash, what a joke."),
]

def predict(text, clf=None):
    cleaned = preprocess_text(text)
    if clf is not None:
        raw = clf.predict([cleaned])[0]
    else:
        raw = rule_predict(text)
    return postprocess_category(raw, text)


def main():
    clf = None
    if os.path.exists(MODEL_PATH):
        try:
            clf = joblib.load(MODEL_PATH)
        except Exception:
            clf = None
    for expected, text in EXAMPLES:
        pred = predict(text, clf)
        print(f"{pred:>24} | expected ~ {expected:22} | {text}")

if __name__ == "__main__":
    random.seed(0)
    main()
