import os
import sys
import joblib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils import preprocess_text, postprocess_category, rule_predict

MODEL_PATH = os.path.join(ROOT, "comment_classifier.pkl")

TESTS = [
    ("You did a great job in ruining this art piece", "EXPECTED: Abusive/Hate/Threat"),
    ("This is so bad", "EXPECTED: Constructive Criticism"),
    ("You can fix this issue for enhancements.", "EXPECTED: Constructive Criticism"),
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
    for t, note in TESTS:
        pred = predict(t, clf)
        print(f"{pred:>26} | {note} | {t}")

if __name__ == "__main__":
    main()
