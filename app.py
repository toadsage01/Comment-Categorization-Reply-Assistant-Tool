import os
# avoids pyarrow requirement
os.environ.setdefault("PANDAS_NO_ARROW", "1")

import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from utils import preprocess_text, load_reply_templates, rule_predict, postprocess_category
import random
import re
import sys
import subprocess

#  PAGE CONFIG 
st.set_page_config(page_title="Comment Categorization Tool", layout="centered")
# set Streamlit to legacy DataFrame serialization to avoid pyarrow
try:
    st.set_option("global.dataFrameSerialization", "legacy")
except Exception:
    pass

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

"""Rule-based fallback lives in utils.rule_predict; keep app thin."""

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
    st.caption(f"Python: {sys.executable}")
    custom_py = os.environ.get("COMMENT_TOOL_PYTHON")
    if custom_py:
        st.caption(f"Override: COMMENT_TOOL_PYTHON={custom_py}")

    if st.button("Train model"):
        with st.spinner("Training model…"):
            script_path = os.path.join(os.path.dirname(__file__), "train.py")
            py = custom_py if (custom_py and os.path.exists(custom_py)) else sys.executable
            proc = subprocess.run([py, script_path], capture_output=True, text=True)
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
# a non-empty label for accessibility but hidden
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
        category = postprocess_category(category, user_input)
        templ = reply_templates.get(category) or reply_templates.get("Constructive Criticism")
        if isinstance(templ, list):
            reply = random.choice(templ)
        else:
            reply = templ or "Thanks for your feedback!"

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
        df["Predicted_Category"] = [ postprocess_category(c,t) for c,t in zip(df["Predicted_Category"], df["text"]) ]
        def pick_reply(cat):
            templ = reply_templates.get(cat) or reply_templates.get("Constructive Criticism")
            if isinstance(templ, list):
                return random.choice(templ)
            return templ or "Thanks for your feedback!"
        df["Suggested_Reply"] = df["Predicted_Category"].map(pick_reply)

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
