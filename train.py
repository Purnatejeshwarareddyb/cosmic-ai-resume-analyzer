"""
===========================================================
 COSMIC AI RESUME ANALYZER — ADVANCED TRAINING PIPELINE
===========================================================
"""

import os
import re
import pickle
import warnings
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

warnings.filterwarnings("ignore")

# =========================================================
# STOPWORDS (MUST MATCH app.py)
# =========================================================
STOP_WORDS = {
    "i","me","my","myself","we","our","ours",
    "ourselves","you","your","yours","he",
    "him","his","she","her","hers","it",
    "its","they","them","their","what",
    "which","who","this","that","these",
    "those","am","is","are","was","were",
    "be","been","being","have","has","had",
    "do","does","did","a","an","the","and",
    "but","if","or","because","as","until",
    "while","of","at","by","for","with",
    "about","against","between","into",
    "through","during","before","after",
    "above","below","to","from","up","down",
    "in","out","on","off","over","under"
}

# =========================================================
# TEXT CLEANING FUNCTION
# =========================================================
def clean_text(text):
    """Clean and normalize resume text"""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"\+?\d[\d -]{8,}\d", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [word for word in text.split() if word not in STOP_WORDS and len(word) > 2]
    return " ".join(tokens)

# =========================================================
# LOAD DATASET
# =========================================================
DATASET_PATH = os.path.join("dataset", "UpdatedResumeDataSet.csv")

if not os.path.exists(DATASET_PATH):
    print(f"\n❌ ERROR: Dataset not found at {DATASET_PATH}")
    print("Please ensure you have the 'UpdatedResumeDataSet.csv' file inside a 'dataset' folder.")
    print("You can download it from: https://www.kaggle.com/datasets/gauravduttakiit/resume-dataset")
    exit(1)

print("\n[•] Loading dataset...")
df = pd.read_csv(DATASET_PATH)

# Detect correct text column
if "Text" in df.columns:
    TEXT_COL = "Text"
elif "Resume" in df.columns:
    TEXT_COL = "Resume"
else:
    raise Exception("Dataset must contain 'Text' or 'Resume' column")

print(f"[✓] Using text column: {TEXT_COL}")
print(f"[✓] Dataset size: {len(df)} rows")

# Drop missing values
df.dropna(subset=[TEXT_COL, "Category"], inplace=True)

# =========================================================
# PREPROCESS TEXT
# =========================================================
print("[•] Cleaning resume text...")
df["cleaned"] = df[TEXT_COL].apply(clean_text)

# Remove very short cleaned texts (likely errors)
initial_len = len(df)
df = df[df["cleaned"].str.len() > 30]
print(f"[✓] Removed {initial_len - len(df)} entries with insufficient content")
print(f"[✓] Final dataset size: {len(df)} entries")

# =========================================================
# ENCODE LABELS
# =========================================================
encoder = LabelEncoder()
y = encoder.fit_transform(df["Category"])
print(f"[✓] Found {len(encoder.classes_)} unique career categories:")
for i, cat in enumerate(encoder.classes_[:10]):
    print(f"    {i+1}. {cat}")
if len(encoder.classes_) > 10:
    print(f"    ... and {len(encoder.classes_)-10} more")

# =========================================================
# TF-IDF VECTORIZATION
# =========================================================
print("\n[•] Creating TF-IDF features...")
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 3),
    sublinear_tf=True,
    stop_words=None  # We already removed stopwords manually
)
X = vectorizer.fit_transform(df["cleaned"])
print(f"[✓] Feature matrix shape: {X.shape[0]} samples × {X.shape[1]} features")

# =========================================================
# TRAIN-TEST SPLIT
# =========================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"[✓] Training set: {X_train.shape[0]} samples")
print(f"[✓] Test set: {X_test.shape[0]} samples")

# =========================================================
# TRAIN MODEL
# =========================================================
print("\n[•] Training Logistic Regression model...")
model = LogisticRegression(
    max_iter=3000,
    C=10,
    solver="lbfgs",
    multi_class="multinomial",
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)
print("[✓] Model training completed")

# =========================================================
# EVALUATION
# =========================================================
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n{'='*50}")
print(f"🏆 MODEL ACCURACY: {accuracy * 100:.2f}%")
print(f"{'='*50}")

print("\n📊 CLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred, target_names=encoder.classes_, zero_division=0))

# =========================================================
# SAVE FILES
# =========================================================
print("\n[•] Saving model files...")
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(encoder, f)

print("[✓] model.pkl saved")
print("[✓] vectorizer.pkl saved")
print("[✓] label_encoder.pkl saved")

print("\n" + "="*50)
print("✨ TRAINING COMPLETED SUCCESSFULLY ✨")
print("="*50)
print("\nYou can now run the Streamlit app with: streamlit run app.py")