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
        return "Question"

    # thanks / praise
    if re.search(r'\b(thanks|thank you|thankyou|appreciate|gracias|cheers)\b', tl):
        return "Praise/Support"

    # sarcasm detector: positive phrase followed by negative signal
    if re.search(r'\b(great|amazing|awesome|nice|well done|fantastic)\b', tl) and re.search(r'\b(ruin|ruined|ruining|but|however|not|mess|broke|breaking|awful|terrible|bad|worse)\b', tl):
        return "Sarcasm"

    # spam / promotion
    if re.search(r'(free|buy now|% off|discount|sale|limited time|click here|subscribe|followers|promo code|promo|coupon|deal|check out my channel|my channel|follow me|dm me|whatsapp|contact me|visit my profile)\b', tl) or re.search(r'(http|https)://|\b(bit\.ly|tinyurl|t\.co)\b', tl):
        return "Spam/Promotion"

    # suggestions (directive or request-like)
    suggestion_markers = [
        'you should', 'please add', 'feature request', 'add support', 'could you', 'can you', 'would you', 'it would be great if'
    ]
    for m in suggestion_markers:
        if m in tl:
            return "Suggestion"

    # constructive criticism markers (improvement oriented without direct feature request)
    constructive_markers = [
        'could be better', 'would be better', 'needs improvement', 'felt off', 'recommend', 'improve', 'improvement', 'fix', 'issue', 'bug', 'enhancement', 'enhance', 'patch', 'update', 'for enhancements'
    ]
    for m in constructive_markers:
        if m in tl:
            return "Constructive Criticism"

    # question-like
    if '?' in t or re.match(r'^(who|how|what|why|when|where|can|could|is|are|do|does|will|would|should|shall)\b', tl):
        return "Question"

    # abusive / negative heuristics
    abusive_tokens = ['waste', 'junk', 'sucks', 'terrible', 'awful', 'hate', 'useless', 'stupid', 'crap', 'worthless']
    for a in abusive_tokens:
        if a in tl:
            return "Abusive/Hate/Threat"

    # mild negatives -> constructive, not question
    mild_negatives = ['bad', 'not good', 'poor', 'so bad', 'could be better']
    for m in mild_negatives:
        if m in tl:
            return "Critique"

    # short fallback
    if len(tl) <= 40 and len(tl.split()) <= 6:
        # short neutral -> Question
        return "Question"

    # default fallback
    return "Constructive Criticism"

def postprocess_category(pred_cat: str, raw_text: str) -> str:
    t = str(raw_text).strip()
    tl = t.lower()

    # sarcasm first: positive phrase + negative signal -> not praise
    if re.search(r'\b(great|amazing|awesome|nice|well done|fantastic)\b', tl) and re.search(r'\b(ruin|ruined|ruining|but|however|not|mess|broke|breaking|awful|terrible|bad|worse)\b', tl):
        return "Sarcasm"

    # strong abusive signals override
    abusive_tokens = ['trash', 'awful', 'hate', 'idiot', 'stupid', 'dumb', 'joke', 'sucks', 'worst', 'crap', 'pathetic']
    for a in abusive_tokens:
        if a in tl:
            return "Abusive/Hate/Threat"

    # spam / promotion (keep before praise)
    if re.search(r'(free|buy now|% off|discount|sale|limited time|click here|subscribe|followers|promo code|promo|coupon|deal|check out my channel|my channel|follow me|dm me|whatsapp|contact me|visit my profile)\b', tl) or re.search(r'(http|https)://|\b(bit\.ly|tinyurl|t\.co)\b', tl):
        return "Spam/Promotion"

    # suggestion phrased as a question (treat as Suggestion)
    if any(p in tl for p in ['you should', 'please add', 'feature request', 'add support', 'could you', 'can you', 'would you', 'it would be great if']):
        return "Suggestion"

    # clear questions
    if '?' in t or re.match(r'^(who|how|what|why|when|where|can|could|is|are|do|does|will|would|should|shall)\b', tl):
        return "Question"

    # clear praise/thanks (but sarcasm handled above)
    if re.search(r'\b(thanks|thank you|thankyou|appreciate|great|amazing|awesome|love|loved|nice|well done|fantastic)\b', tl):
        return "Praise/Support"

    # suggestions (directive or request-like)
    if any(p in tl for p in [
        'you should', 'please add', 'feature request', 'add support', 'could you', 'can you', 'would you', 'it would be great if'
    ]):
        return "Suggestion"

    # constructive phrasing (soft negatives with improvements)
    if any(p in tl for p in [
        'could be better', 'felt off', 'would be better', 'however', 'but ', 'needs improvement', 'improve', 'recommend',
        'fix', 'issue', 'bug', 'enhancement', 'enhance', 'patch', 'update'
    ]):
        return "Constructive Criticism"

    # very short greetings -> Question
    if len(tl) <= 10 and re.match(r'^(hi|hello|hey|hiya|yo|greetings|good morning|gm|good afternoon|good evening)\b', tl):
        return "Question"

    # If model predicted abusive but text contains polite/constructive hints, treat as constructive
    constructive_markers = [
        'please', 'suggest', 'suggestion', 'would be', 'could you', 'consider', 'fail', 'fails to', 'fails', 'disappoint', 'disappointed', 'recommend', 'improve', 'improvement', 'promise', 'would like'
    ]
    if pred_cat == "Abusive/Hate/Threat":
        for m in ['you should', 'please add', 'feature request', 'add support', 'could you', 'can you', 'would you', 'it would be great if']:
            if m in tl:
                return "Suggestion"
        for m in ['could be better', 'felt off', 'would be better', 'needs improvement', 'improve', 'recommend', 'fix', 'issue', 'bug', 'enhancement', 'enhance', 'patch', 'update']:
            if m in tl:
                return "Constructive Criticism"

    # soften abusive if only mild negatives are present (no insults/profanity)
    if pred_cat == "Abusive/Hate/Threat":
        mild_negatives = ['bad', 'not good', 'poor', 'so bad', 'needs work']
        strong_abusive = ['idiot', 'stupid', 'dumb', 'hate', 'trash', 'sucks', 'crap', 'pathetic', 'worst', 'die', 'kill']
        if any(m in tl for m in mild_negatives) and not any(s in tl for s in strong_abusive):
            return "Critique"

    # split model's Question/Suggestion
    if pred_cat == "Question/Suggestion":
        if '?' in t or re.match(r'^(who|how|what|why|when|where|can|could|is|are|do|does|will|would|should|shall)\b', tl):
            return "Question"
        return "Suggestion"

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
