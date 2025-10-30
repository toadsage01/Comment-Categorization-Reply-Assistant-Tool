import os, sys, joblib
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils import preprocess_text, rule_predict, postprocess_category
MODEL_PATH = os.path.join(ROOT, 'comment_classifier.pkl')

def predict(text, clf=None):
    cleaned = preprocess_text(text)
    raw = clf.predict([cleaned])[0] if clf is not None else rule_predict(text)
    return postprocess_category(raw, text)

def main():
    clf = None
    if os.path.exists(MODEL_PATH):
        try:
            clf = joblib.load(MODEL_PATH)
        except Exception:
            clf = None
    tests = [
        ("Constructive Criticism", "You can fix this issue for enhancements."),
        ("Suggestion", "Please add a dark theme."),
        ("Constructive Criticism", "This part needs improvement; fix the timing."),
        ("Suggestion", "Could you add support for CSV export?"),
    ]
    for exp, t in tests:
        pred = predict(t, clf)
        print(f"{pred:24} | expected ~ {exp:24} | {t}")

if __name__ == '__main__':
    main()
