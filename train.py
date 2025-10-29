import os
import pandas as pd
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
from utils import preprocess_text

# Ensure required NLTK corpora are available (utils will download to local nltk_data as needed)
for pkg in ("stopwords", "wordnet"):
    try:
        nltk.data.find(f"corpora/{pkg}")
    except LookupError:
        nltk.download(pkg)

# Resolve dataset path
CANDIDATES = [
    "new_categorized_dataset.normalized.csv",
    "new_categorized_dataset.csv",
    os.path.join("data", "new_categorized_dataset.normalized.csv"),
    os.path.join("data", "new_categorized_dataset.csv"),
]
dataset_path = next((p for p in CANDIDATES if os.path.exists(p)), None)
if not dataset_path:
    raise FileNotFoundError(
        "Could not find dataset. Expected one of: " + ", ".join(CANDIDATES) +
        "\nTip: run scripts/combine_dataset.py then scripts/refined_dataset.py to generate new_categorized_dataset.csv"
    )

print(f"Using dataset: {dataset_path}")
df = pd.read_csv(dataset_path)
if not {"text", "category"}.issubset(df.columns):
    raise ValueError("Dataset must contain 'text' and 'category' columns.")

df["cleaned_text"] = df["text"].astype(str).apply(preprocess_text)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    df["cleaned_text"], df["category"], test_size=0.2, random_state=42, stratify=df["category"]
)

# Build pipeline
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1,2), sublinear_tf=True)),
    ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", solver="saga", multi_class="multinomial"))
])

# Train
pipeline.fit(X_train, y_train)

# Evaluate
preds = pipeline.predict(X_test)
acc = accuracy_score(y_test, preds)
print(f"Accuracy: {acc:.3f}")
print(classification_report(y_test, preds, digits=3))

# Confusion matrix plot
os.makedirs("output", exist_ok=True)
labels = sorted(df["category"].unique().tolist())
cm = confusion_matrix(y_test, preds, labels=labels)
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title("Confusion Matrix")
fig.tight_layout()
fig.savefig(os.path.join("output", "confusion_matrix.png"))
plt.close(fig)

# Save model
joblib.dump(pipeline, "comment_classifier.pkl")
print("✅ Model trained & saved as comment_classifier.pkl")
