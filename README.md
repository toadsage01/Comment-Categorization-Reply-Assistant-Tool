# 💬 Comment Categorization & Reply Assistant Tool (Streamlit)

## Overview

Handling large volumes of user comments on social media or product announcements can be overwhelming. Comments may include praise, constructive criticism, abusive messages, or spam, making manual sorting time-consuming.


**Supported Categories:**
- Praise / Support  
- Constructive Criticism  
- Critique  
- Abusive / Hate / Threat  
- Irrelevant / Spam  
- Spam / Promotion  
- Emotional  
- Sarcasm  
- Question  
- Suggestion  

---

## Key Features

- Real-time classification of single comments with suggested replies  
- Batch processing of CSV files containing multiple comments  
- Visual representation of category distribution via bar charts  
- Downloadable CSV with predicted categories and reply templates  
- Multiple reply options per category (auto-rotated) for more natural responses  
- Modular and well-documented Python code  

---


## Output (Screenshot)
![Output](output/Screenshot1.png)

![Output](output/Screenshot2.png)

![Output](output/Screenshot3.png)

---


## Dataset

- Prefers `new_categorized_dataset.normalized.csv` if present; otherwise uses `new_categorized_dataset.csv` (~3,000+ labeled comments)  
- Covers all target categories, including constructive criticism  
- Columns include:  
  - `text` — the comment content  
  - `category` — target label   


---

## Classifier & Model

**Preprocessing:**
- Cleaning (removing URLs, numbers, punctuation)  
- Tokenization and lemmatization using `nltk`  
- Stopword removal  

**Feature Extraction:**  
- TF-IDF vectorization with unigrams and bigrams  

**Classifier:**  
- Logistic Regression (can be swapped with SVM or Random Forest)  

**Output:**  
- Predicts the category for each input comment  

---

## How to Run

**Clone the repository:**
```bash
git clone https://github.com/toadsage01/Comment-Categorization-Reply-Assistant-Tool
cd Projects/Comment-Categorization-Reply-Assistant-Tool
```

Recommended: create venv and install requirements

```bash
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
```

- Train the model (uses the normalized dataset if present):

```bash
python train.py
```

If the dataset is missing, generate it first:

```bash
python scripts/combine_dataset.py
python scripts/refined_dataset.py
```

- Launch Streamlit app (use the same environment):

```bash
streamlit run app.py
```

---

## Tech Stack

- Language: Python
- Libraries: pandas, scikit-learn, nltk, streamlit, matplotlib, seaborn, joblib
- Model: Logistic Regression (TF-IDF features)
- UI: Streamlit
- Extras: Reply templates, batch CSV processing, visualizations

