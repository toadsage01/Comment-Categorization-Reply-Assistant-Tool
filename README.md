# 💬 Comment Categorization & Reply Assistant Tool (Streamlit)

## Overview

Handling large volumes of user comments on social media or product announcements can be overwhelming. Comments may include praise, constructive criticism, abusive messages, or spam, making manual sorting time-consuming.

The **Comment Categorization & Reply Assistant Tool** automates this process by classifying comments into predefined categories and suggesting appropriate replies. This helps teams respond faster, more accurately, and with empathy.

**Supported Categories:**
- Praise / Support  
- Constructive Criticism  
- Abusive / Hate / Threat  
- Irrelevant / Spam  
- Emotional  
- Question / Suggestion  

---

## Key Features

- Real-time classification of single comments with suggested replies  
- Batch processing of CSV files containing multiple comments  
- Visual representation of category distribution via bar charts  
- Downloadable CSV with predicted categories and reply templates  
- Modular and well-documented Python code  

---

## Dataset

- Uses `new_categorized_dataset.csv` (~3,000+ labeled comments)  
- Covers all target categories, including constructive criticism  
- Columns include:  
  - `text` — the comment content  
  - `sentiment` — positive / negative (0/1)  
  - `category` — target label  

> **Note:** For improved real-world performance, the dataset can be expanded to 100k+ comments.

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
cd comment_categorization_streamlit
```
  
- Install dependencies: `pip install -r requirements.txt`
  
- Train the model (only once): `python train.py`
  
- Launch Streamlit app: `streamlit run app.py`

---

## Tech Stack

- Language: Python
- Libraries: pandas, scikit-learn, nltk, streamlit, matplotlib, seaborn, joblib
- Model: Logistic Regression (TF-IDF features)
- UI: Streamlit
- Extras: Reply templates, batch CSV processing, visualizations

