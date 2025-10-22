import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from utils import preprocess_text, load_reply_templates

#  PAGE CONFIG 
st.set_page_config(page_title="Comment Categorization Tool", layout="centered")

#  LOAD MODEL 
model = joblib.load("comment_classifier.pkl")
reply_templates = load_reply_templates()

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

#  HEADER 
st.markdown("<h1>💬 Comment Categorization & Reply Assistant</h1>", unsafe_allow_html=True)

#  COMMENT INPUT 
st.markdown("### ✍️ Enter a Comment")
user_input = st.text_area("", height=100, key="user_input")

if st.button("Classify Comment"):
    if user_input.strip():
        cleaned = preprocess_text(user_input)
        category = model.predict([cleaned])[0]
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
        df["Predicted_Category"] = model.predict(df["cleaned_text"])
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
