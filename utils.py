import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import json
import os

# Ensure NLTK data is available
nltk_data_path = os.path.join(os.path.dirname(__file__), "nltk_data")
if not os.path.exists(nltk_data_path):
    os.makedirs(nltk_data_path)

nltk.data.path.append(nltk_data_path)

for pkg in ["stopwords", "wordnet"]:
    try:
        nltk.data.find(f"corpora/{pkg}")
    except LookupError:
        nltk.download(pkg, download_dir=nltk_data_path)

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)  # remove links
    text = re.sub(r"[^a-zA-Z\s]", "", text)  # remove non-letters
    text = text.strip()
    return text

def preprocess_text(text):
    text = clean_text(text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words]
    return " ".join(tokens)

# Shared lightweight heuristics to complement the ML model
def rule_predict(raw_text: str) -> str:
    t = str(raw_text or "").strip()
    tl = t.lower()

    # greetings
    if len(tl) <= 12 and re.match(r'^(hi|hello|hey|hiya|yo|greetings|good morning|gm|good afternoon|good evening)\b', tl):
        return "Question/Suggestion"

    # thanks / praise
    if re.search(r'\b(thanks|thank you|thankyou|appreciate|gracias|cheers)\b', tl):
        return "Praise/Support"

    # sarcasm detector: positive phrase followed by negative signal
    if re.search(r'\b(great|amazing|awesome|nice|well done|fantastic)\b', tl) and re.search(r'\b(ruin|ruined|ruining|but|however|not|mess|broke|breaking|awful|terrible|bad|worse)\b', tl):
        return "Abusive/Hate/Threat"

    # constructive markers
    constructive_markers = [
        'please', 'suggest', 'suggestion', 'would be', 'could you', 'consider', 'fail', 'fails to', 'disappoint', 'disappointed', 'recommend', 'improve', 'improvement', 'would like',
        'fix', 'issue', 'bug', 'enhancement', 'enhance', 'patch', 'update', 'can you', 'you can'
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

    # mild negatives -> constructive, not question
    mild_negatives = ['bad', 'not good', 'poor', 'so bad', 'could be better']
    for m in mild_negatives:
        if m in tl:
            return "Constructive Criticism"

    # short fallback
    if len(tl) <= 40 and len(tl.split()) <= 6:
        # short neutral -> Question/Suggestion
        return "Question/Suggestion"

    # default fallback
    return "Constructive Criticism"

def postprocess_category(pred_cat: str, raw_text: str) -> str:
    t = str(raw_text).strip()
    tl = t.lower()

    # sarcasm first: positive phrase + negative signal -> not praise
    if re.search(r'\b(great|amazing|awesome|nice|well done|fantastic)\b', tl) and re.search(r'\b(ruin|ruined|ruining|but|however|not|mess|broke|breaking|awful|terrible|bad|worse)\b', tl):
        return "Abusive/Hate/Threat"

    # strong abusive signals override
    abusive_tokens = ['trash', 'awful', 'hate', 'idiot', 'stupid', 'dumb', 'joke', 'sucks', 'worst', 'crap', 'pathetic']
    for a in abusive_tokens:
        if a in tl:
            return "Abusive/Hate/Threat"

    # clear questions
    if '?' in t or re.match(r'^(how|what|why|when|where|can|could|is|are|do|does|would|should)\b', tl):
        return "Question/Suggestion"

    # clear praise/thanks (but sarcasm handled above)
    if re.search(r'\b(thanks|thank you|thankyou|appreciate|great|amazing|awesome|love|loved|nice|well done|fantastic)\b', tl):
        return "Praise/Support"

    # constructive phrasing (soft negatives with suggestions)
    if any(p in tl for p in [
        'could be better', 'felt off', 'would be better', 'however', 'but ', 'needs improvement', 'improve', 'suggest', 'recommend',
        'fix', 'issue', 'bug', 'enhancement', 'enhance', 'patch', 'update'
    ]):
        return "Constructive Criticism"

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

    # soften abusive if only mild negatives are present (no insults/profanity)
    if pred_cat == "Abusive/Hate/Threat":
        mild_negatives = ['bad', 'not good', 'poor', 'so bad', 'needs work']
        strong_abusive = ['idiot', 'stupid', 'dumb', 'hate', 'trash', 'sucks', 'crap', 'pathetic', 'worst', 'die', 'kill']
        if any(m in tl for m in mild_negatives) and not any(s in tl for s in strong_abusive):
            return "Constructive Criticism"

    # If the text is short and polite (thanks/thanks!), map to Praise/Support
    if pred_cat == "Abusive/Hate/Threat":
        if re.search(r'\b(thanks|thank you|thankyou|appreciate)\b', tl):
            return "Praise/Support"

    return pred_cat

def load_reply_templates():
    here = os.path.dirname(__file__)
    path = os.path.join(here, "reply_templates.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
