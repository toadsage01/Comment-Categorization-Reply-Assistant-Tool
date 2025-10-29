import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from utils import preprocess_text, load_reply_templates
import re
import os
import sys
import subprocess

#  PAGE CONFIG 
st.set_page_config(page_title="Comment Categorization Tool", layout="centered")

@st.cache_resource(show_spinner=False)
def load_model_cached(path: str = "comment_classifier.pkl"):
    if not os.path.exists(path):
        return None
    try:
        return joblib.load(path)
    except Exception:
        return None

#  LOAD MODEL (graceful) + templates
reply_templates = load_reply_templates()
model = load_model_cached()
if model is None:
    st.warning("Model unavailable: comment_classifier.pkl not found or failed to load. Running in rule-only mode.")

# Simple rule-based fallback classifier used when the ML model isn't available.
def rule_predict(raw_text: str) -> str:
    t = str(raw_text or "").strip()
    tl = t.lower()

    # greetings
    if len(tl) <= 12 and re.match(r'^(hi|hello|hey|hiya|yo|greetings|good morning|gm|good afternoon|good evening)\b', tl):
        return "Question/Suggestion"

    # thanks / praise
    if re.search(r'\b(thanks|thank you|appreciate|gracias|cheers)\b', tl):
        return "Praise/Support"

    # constructive markers
    constructive_markers = [
        'please', 'suggest', 'suggestion', 'would be', 'could you', 'consider', 'fail', 'fails to', 'disappoint', 'disappointed', 'recommend', 'improve', 'improvement', 'would like'
    ]
    for m in constructive_markers:
        if m in tl:
            return "Constructive Criticism"

    # question-like
    if '?' in t or re.match(r'^(how|what|why|when|where|can|could|is|are|do|does)\b', tl):
        return "Question/Suggestion"

    # abusive / negative heuristics
    abusive_tokens = ['waste', 'junk', 'sucks', 'terrible', 'awful', 'hate', 'useless', 'stupid', 'crap', 'worthless']
    for a in abusive_tokens:
        if a in tl:
            return "Abusive/Hate/Threat"

    # short fallback
    if len(tl) <= 40 and len(tl.split()) <= 6:
        # short neutral -> Question/Suggestion
        return "Question/Suggestion"

    # default fallback
    return "Constructive Criticism"

#  DARK THEME 
st.markdown("""
    <style>
    /* Dark space-grey background */
    .stApp {
        background-color: #1e1e2f;
        color: #f0f0f0;
    }

    /* Center headers */
    h1, h2, h3 {
        text-align: center;
        color: #f0f0f0;
    }

    /* Center text area and button */
    div[data-testid="stTextArea"] > div > div > textarea {
        text-align: center;
        background-color: #2c2c3e;
        color: #f0f0f0;
    }

    div[data-testid="stButton"] {
        display: flex;
        justify-content: center;
        margin-top: 1rem;
    }

    /* Footer */
    footer {
        text-align: center;
        color: #c0c0c0;
        font-size: 0.9em;
        margin-top: 3rem;
        padding-top: 1rem;
        border-top: 1px solid #444;
    }

    /* Remove Streamlit’s default padding for top container for cleaner look */
    .block-container {
        padding-top: 2rem;
        padding-left: 2rem;
        padding-right: 2rem;
    }
    </style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Model")
    if st.button("Train model"):
        with st.spinner("Training model…"):
            script_path = os.path.join(os.path.dirname(__file__), "train.py")
            proc = subprocess.run([sys.executable, script_path], capture_output=True, text=True)
            if proc.returncode != 0:
                st.error("Training failed:\n" + proc.stderr)
            else:
                st.success("Training completed. Reloading model…")
                st.cache_resource.clear()
                model = load_model_cached()

#  HEADER
st.markdown("<h1>💬 Comment Categorization & Reply Assistant</h1>", unsafe_allow_html=True)

#  COMMENT INPUT 
st.markdown("### ✍️ Enter a Comment")
# Provide a non-empty label for accessibility but hide it visually so the UI stays the same
user_input = st.text_area(
    "Comment",
    placeholder="Type your comment here...",
    height=100,
    key="user_input",
    label_visibility="hidden",
)

if st.button("Classify Comment"):
    if user_input.strip():
        cleaned = preprocess_text(user_input)
        if model is not None:
            category = model.predict([cleaned])[0]
        else:
            category = rule_predict(user_input)
        # Post-process to correct common model mistakes (short greetings and polite/constructive phrasing)
        def postprocess_category(pred_cat: str, raw_text: str) -> str:
            t = str(raw_text).strip()
            tl = t.lower()

            # very short greetings -> Question/Suggestion
            if len(tl) <= 10 and re.match(r'^(hi|hello|hey|hiya|yo|greetings|good morning|gm|good afternoon|good evening)\b', tl):
                return "Question/Suggestion"

            # If model predicted abusive but text contains polite/constructive hints, treat as constructive
            constructive_markers = [
                'please', 'suggest', 'suggestion', 'would be', 'could you', 'consider', 'fail', 'fails to', 'fails', 'disappoint', 'disappointed', 'recommend', 'improve', 'improvement', 'promise', 'would like'
            ]
            if pred_cat == "Abusive/Hate/Threat":
                for m in constructive_markers:
                    if m in tl:
                        return "Constructive Criticism"

            # If the text is short and polite (thanks/thanks!), map to Praise/Support
            if pred_cat == "Abusive/Hate/Threat":
                if re.search(r'\b(thanks|thank you|thankyou|appreciate)\b', tl):
                    return "Praise/Support"

            return pred_cat

        category = postprocess_category(category, user_input)
        reply = reply_templates.get(category, "Thanks for your feedback!")

        st.markdown("### 🔎 Prediction Result")
        st.success(f"**Category:** {category}")
        st.info(f"**Suggested Reply:** {reply}")

#  BATCH UPLOAD 
st.markdown("---")
st.markdown("### 📂 Batch Comment Analysis")

uploaded_file = st.file_uploader("Upload a CSV with a 'text' column", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    if "text" not in df.columns:
        st.error("CSV must have a 'text' column.")
    else:
        df["cleaned_text"] = df["text"].apply(preprocess_text)
        if model is not None:
            df["Predicted_Category"] = model.predict(df["cleaned_text"]) 
        else:
            df["Predicted_Category"] = df["text"].apply(lambda t: rule_predict(t))
        # Apply same post-processing to batch predictions to correct short greetings and constructive phrases
        def _batch_postprocess(cat, text):
            t = str(text).strip()
            tl = t.lower()
            # greetings
            if len(tl) <= 10 and re.match(r'^(hi|hello|hey|hiya|yo|greetings|good morning|gm|good afternoon|good evening)\b', tl):
                return "Question/Suggestion"

            if cat == "Abusive/Hate/Threat":
                for m in [
                    'please', 'suggest', 'suggestion', 'would be', 'could you', 'consider', 'fail', 'fails to', 'fails', 'disappoint', 'disappointed', 'recommend', 'improve', 'improvement', 'promise', 'would like'
                ]:
                    if m in tl:
                        return "Constructive Criticism"
                if re.search(r'\b(thanks|thank you|thankyou|appreciate)\b', tl):
                    return "Praise/Support"

            return cat

        df["Predicted_Category"] = [ _batch_postprocess(c,t) for c,t in zip(df["Predicted_Category"], df["text"]) ]
        df["Suggested_Reply"] = df["Predicted_Category"].map(
            lambda c: reply_templates.get(c, "Thanks for your feedback!")
        )

        st.success("✅ File processed successfully")
        st.dataframe(df[["text", "Predicted_Category", "Suggested_Reply"]])

        # Visualization
        st.markdown("### 📊 Category Distribution")
        plt.figure(figsize=(8, 5))
        sns.countplot(
            x=df["Predicted_Category"],
            order=df["Predicted_Category"].value_counts().index,
            palette="viridis"
        )
        plt.xticks(rotation=30, color='white')
        plt.yticks(color='white')
        st.pyplot(plt)

        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Categorized Comments",
            csv,
            "categorized_comments.csv",
            "text/csv"
        )

#  FOOTER 
st.markdown("""
<footer>
    💡 Categorizes comments like Praise, Support, Criticism, or Spam and suggests empathetic replies.  
    Built with ❤️ using Streamlit + NLP.
</footer>
""", unsafe_allow_html=True)
