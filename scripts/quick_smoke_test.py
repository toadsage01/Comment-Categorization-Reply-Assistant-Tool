import joblib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils import preprocess_text, postprocess_category

MODEL_PATH = os.path.join(ROOT, "comment_classifier.pkl")

examples = {
    "Praise/Support": [
        "Amazing work! Loved the animation.",
        "Thanks a ton for this update!",
    ],
    "Constructive Criticism": [
        "The animation was okay but the voiceover felt off.",
        "Good idea, but the pacing could be better.",
    ],
    "Abusive/Hate/Threat": [
        "This is trash, quit now.",
        "Awful content, what a joke.",
    ],
    "Question/Suggestion": [
        "Can you make one on topic X?",
        "Could you explain how this works?",
    ],
}


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Model not found at {MODEL_PATH}. Run train.py first.")
        return
    clf = joblib.load(MODEL_PATH)
    for expected, texts in examples.items():
        print(f"\nExpected ~ {expected}")
        for t in texts:
            cleaned = preprocess_text(t)
            raw_pred = clf.predict([cleaned])[0]
            pred = postprocess_category(raw_pred, t)
            print(f"  {pred:>26}  |  {t}")


if __name__ == "__main__":
    main()
