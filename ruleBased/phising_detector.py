import pandas as pd
import unicodedata
import re
from rapidfuzz import fuzz

# Load the dataset
df = pd.read_csv("emails.csv")
df = df.dropna(subset=["Email Text"])
df = df.rename(columns={"Email Text": "text", "Email Type": "label"})

# Define phishing keywords
phishing_keywords = [
    "verify", "click here", "urgent", "login", "bank", "password",
    "account", "update", "security", "suspend", "ssn", "confirm", "limited time",
    "free", "winner", "congratulations", "offer", "claim", "deposit", "lottery"
]

# List of well-known brands
brand_names = ["paypal", "google", "amazon", "microsoft", "apple", "facebook", "netflix"]

# 1. Check for suspicious Unicode characters
def has_suspicious_unicode(text):
    for ch in text:
        name = unicodedata.name(ch, "")
        if "CYRILLIC" in name or "ZERO WIDTH" in name or "ARABIC" in name:
            return True
    return False

# 2. Check for brand impersonation (typosquatting)
def is_typosquatted(text):
    words = text.lower().split()
    for word in words:
        for brand in brand_names:
            score = fuzz.ratio(word, brand)
            if score >= 80 and word != brand:
                return True
    return False

# 3. Check for suspicious URLs
def has_suspicious_url(text):
    urls = re.findall(r'https?://\S+', text.lower())
    for url in urls:
        # Check for brand name typos in URL
        for brand in brand_names:
            score = fuzz.ratio(url, brand)
            if score >= 60:
                return True
        # Check if URL is an IP address (common phishing trick)
        if re.match(r'https?://\d{1,3}(\.\d{1,3}){3}', url):
            return True
    return False

# Improved keyword check using word boundaries
def has_phishing_keyword(text):
    text_lower = text.lower()
    for keyword in phishing_keywords:
        if re.search(r'\b' + re.escape(keyword) + r'\b', text_lower):
            return True
    return False

# --- Rule-based detection function ---
def is_phishing(email_text):
    if has_phishing_keyword(email_text):
        return "Phishing"
    if has_suspicious_unicode(email_text):
        return "Phishing"
    if is_typosquatted(email_text):
        return "Phishing"
    if has_suspicious_url(email_text):
        return "Phishing"
    return "Safe"

# Apply detection
df["predicted"] = df["text"].apply(is_phishing)

# Show a few predictions
print(df[["text", "label", "predicted"]].head(10))

# Accuracy check
correct = (df["label"] == "Phishing Email") & (df["predicted"] == "Phishing")
correct |= (df["label"] == "Safe Email") & (df["predicted"] == "Safe"
)
accuracy = correct.sum() / len(df) * 100

print(f"\nImproved rule-based detector accuracy: {accuracy:.2f}%")

#check the email and see the issue
