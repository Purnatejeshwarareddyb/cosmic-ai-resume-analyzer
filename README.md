# 🌊 AI Resume Category Predictor

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Hugging Face](https://img.shields.io/badge/HuggingFace-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/spaces)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)](LICENSE)

> **Paste your resume. Watch the ocean decide your destiny.**

A cinematic, ocean-themed AI web application that reads resume text and predicts the most suitable job category — powered by TF-IDF + Logistic Regression, wrapped in a stunning stormy sea UI with animated waves, lightning, ships, and real-time weather effects.

---

## Screenshots

| Landing View | Prediction View |
|---|---|
| Full cinematic ocean with animated ships, storm clouds, and lightning | Styled prediction card with job category + confidence score |

---

## Features

- Paste any resume text and get an instant job category prediction
- 25+ job categories supported (Data Science, Web Developer, DevOps, etc.)
- Confidence score shown as a percentage
- TF-IDF vectorization + Logistic Regression (CPU-only, fast)
- Full cinematic ocean UI with animated waves, ships, storm, lightning
- Zero GPU required — runs free on Hugging Face Spaces
- Beginner-friendly codebase with detailed comments

---

## Supported Job Categories

```
Data Science          Web Developer         HR
Advocate              Arts                  DevOps Engineer
Android Developer     SQL Developer         Python Developer
Hadoop                ETL Developer         Blockchain
Testing               Automation Testing    Network Security
SAP Developer         Civil Engineer        Electrical Engineering
Mechanical Engineer   DotNet Developer      Java Developer
Database              Health and Fitness    Operations Manager
Business Analyst      PMO
```

---

## Project Structure

```
resume-classifier/
│
├── app.py                        # Streamlit frontend + prediction logic
├── train.py                      # Model training script
├── model.pkl                     # Saved Logistic Regression model
├── vectorizer.pkl                # Saved TF-IDF vectorizer
├── label_encoder.pkl             # Saved label encoder
├── requirements.txt              # Python dependencies
├── README.md                     # This file
├── .gitignore                    # Git ignore rules
└── dataset/
    └── UpdatedResumeDataSet.csv  # Kaggle dataset (you add this)
```

---

## Quick Start (PyCharm / Local)

### Step 1 — Clone and Setup

```bash
git clone https://github.com/YOUR_USERNAME/resume-classifier.git
cd resume-classifier
```

### Step 2 — Create Virtual Environment (in PyCharm Terminal)

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux
```

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Download the Dataset

1. Go to: https://www.kaggle.com/datasets/gauravduttakiit/resume-dataset
2. Download `UpdatedResumeDataSet.csv`
3. Place it inside the `dataset/` folder

### Step 5 — Train the Model

```bash
python train.py
```

You should see output like:
```
[✓] Dataset loaded: 962 records, 25 categories
[✓] Text cleaned and preprocessed
[✓] TF-IDF vectorization complete
[✓] Model trained — Accuracy: 98.96%
[✓] model.pkl saved
[✓] vectorizer.pkl saved
[✓] label_encoder.pkl saved
```

### Step 6 — Run the App

```bash
streamlit run app.py
```

Open your browser at: `http://localhost:8501`

---

## Hugging Face Spaces Deployment

### Step 1 — Create a Space

1. Go to https://huggingface.co/spaces
2. Click **"Create new Space"**
3. Name it: `resume-category-predictor`
4. SDK: **Streamlit**
5. Hardware: **CPU Basic (Free)**
6. Visibility: Public
7. Click **Create Space**

### Step 2 — Push Your Code

```bash
# Initialize git (if not already done)
git init
git add .
git commit -m "Initial commit - AI Resume Predictor"

# Add Hugging Face remote
git remote add space https://huggingface.co/spaces/YOUR_HF_USERNAME/resume-category-predictor

# Push
git push space main
```

> **Important:** Make sure `model.pkl`, `vectorizer.pkl`, and `label_encoder.pkl` are committed — they are needed at runtime on HF Spaces.

### Step 3 — Wait for Build

Hugging Face will automatically install `requirements.txt` and launch the app. Takes ~2 minutes.

---

## PyCharm Community — Exact Steps

Open PyCharm → **File > Open** → Select the `resume-classifier` folder

In the **Terminal** tab at the bottom of PyCharm, run these commands in order:

```
1.  python -m venv venv
2.  venv\Scripts\activate
3.  pip install -r requirements.txt
4.  python train.py
5.  streamlit run app.py
```

If streamlit opens a browser automatically — you're live.

---

## Tech Stack

| Component | Technology |
|---|---|
| Frontend | Streamlit + Custom HTML/CSS/JS |
| ML Model | Scikit-learn Logistic Regression |
| Vectorizer | TF-IDF (max 1500 features) |
| Text Cleaning | Regex + NLTK stopwords |
| Model Storage | Pickle (.pkl files) |
| Deployment | Hugging Face Spaces (Free) |

---

## Suggested GitHub Description

> AI-powered resume classifier using TF-IDF + Logistic Regression. Paste your resume and get instant job category predictions. Cinematic ocean UI. Deployable free on Hugging Face Spaces.

---

## Suggested LinkedIn Description

> Built an end-to-end Machine Learning web app: AI Resume Category Predictor. Uses TF-IDF vectorization + Logistic Regression to classify resumes into 25+ job categories with ~99% accuracy. Features a cinematic ocean-storm UI built with Streamlit and custom CSS/JS animations. Deployed free on Hugging Face Spaces. Tech: Python, Scikit-learn, Streamlit, NLTK, Pickle, Hugging Face.

---

## License

MIT License — free to use, modify, and distribute.

---

*Built with Python, Scikit-learn, and the spirit of the open sea.*
