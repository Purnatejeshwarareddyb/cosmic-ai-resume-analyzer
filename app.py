import streamlit as st
import pickle
import re
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from io import StringIO
import PyPDF2
import docx
import time

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Cosmic AI Resume Analyzer",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =========================================================
# EXACT SAME STOPWORDS & CLEANING AS TRAINING
# =========================================================
STOP_WORDS = {
    "i", "me", "my", "myself", "we", "our", "ours",
    "ourselves", "you", "your", "yours", "he",
    "him", "his", "she", "her", "hers", "it",
    "its", "they", "them", "their", "what",
    "which", "who", "this", "that", "these",
    "those", "am", "is", "are", "was", "were",
    "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "a", "an", "the", "and",
    "but", "if", "or", "because", "as", "until",
    "while", "of", "at", "by", "for", "with",
    "about", "against", "between", "into",
    "through", "during", "before", "after",
    "above", "below", "to", "from", "up", "down",
    "in", "out", "on", "off", "over", "under"
}


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"\+?\d[\d -]{8,}\d", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [word for word in text.split() if word not in STOP_WORDS and len(word) > 2]
    return " ".join(tokens)


# =========================================================
# LOAD MODEL FILES
# =========================================================
@st.cache_resource
def load_models():
    try:
        with open("model.pkl", "rb") as f:
            model = pickle.load(f)
        with open("vectorizer.pkl", "rb") as f:
            vectorizer = pickle.load(f)
        with open("label_encoder.pkl", "rb") as f:
            encoder = pickle.load(f)
        return model, vectorizer, encoder
    except FileNotFoundError:
        st.error("❌ Model files not found. Please run train.py first.")
        st.stop()


model, vectorizer, encoder = load_models()


# =========================================================
# FILE READERS
# =========================================================
def read_pdf(file):
    try:
        text = ""
        pdf_reader = PyPDF2.PdfReader(file)
        for page in pdf_reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n"
        return text if text.strip() else "Could not extract text."
    except Exception as e:
        return f"Error: {str(e)}"


def read_docx(file):
    try:
        doc = docx.Document(file)
        return "\n".join([para.text for para in doc.paragraphs])
    except Exception as e:
        return f"Error: {str(e)}"


# =========================================================
# PREDICTION
# =========================================================
def predict_resume(text):
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    probs = model.predict_proba(vec)[0]
    top_indices = np.argsort(probs)[::-1][:8]
    results = [(encoder.inverse_transform([idx])[0], round(probs[idx] * 100, 2)) for idx in top_indices]
    return results


# =========================================================
# RADAR CHART
# =========================================================
def create_radar_chart(results):
    categories = [r[0] for r in results[:6]]
    scores = [r[1] for r in results[:6]]
    fig = go.Figure(data=go.Scatterpolar(
        r=scores,
        theta=categories,
        fill='toself',
        marker=dict(color='cyan', size=8),
        line=dict(color='#00d4ff', width=2),
        fillcolor='rgba(0, 212, 255, 0.2)'
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], color='white', gridcolor='rgba(255,255,255,0.2)'),
            angularaxis=dict(tickfont=dict(color='white', size=10), gridcolor='rgba(255,255,255,0.2)')
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=80, r=80, t=20, b=20),
        height=400,
        font=dict(color='white')
    )
    return fig


# =========================================================
# COSMIC UI WITH ENHANCED ANIMATIONS
# =========================================================
st.markdown("""
<style>
/* Global */
html, body, [class*="css"] {
    font-family: 'Segoe UI', 'Poppins', sans-serif;
}
.stApp {
    background: radial-gradient(circle at 0% 0%, #0a0f2a 0%, #040618 100%);
    overflow-x: hidden;
}
#MainMenu, footer, header {visibility: hidden;}

/* Canvas stars container */
#stars-canvas {
    position: fixed;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    z-index: 0;
    pointer-events: none;
}

/* Floating orbs */
.orb {
    position: fixed;
    border-radius: 50%;
    filter: blur(40px);
    opacity: 0.4;
    z-index: 0;
    pointer-events: none;
    animation: floatOrb 20s infinite alternate ease-in-out;
}
@keyframes floatOrb {
    0% { transform: translate(0, 0) scale(1); }
    100% { transform: translate(100px, 100px) scale(1.2); }
}

/* Main container */
.main-container {
    position: relative;
    z-index: 2;
    background: rgba(10, 15, 35, 0.65);
    backdrop-filter: blur(12px);
    border-radius: 40px;
    border: 1px solid rgba(0, 255, 255, 0.2);
    padding: 40px;
    margin-top: 20px;
    box-shadow: 0 20px 40px rgba(0,0,0,0.4), 0 0 30px rgba(0,212,255,0.1);
    transition: all 0.3s ease;
}

/* Animated title */
@keyframes glowPulse {
    0% { text-shadow: 0 0 5px #00d4ff, 0 0 10px #4361ee; }
    100% { text-shadow: 0 0 20px #00d4ff, 0 0 30px #7209b7; }
}
.main-title {
    font-size: 70px;
    font-weight: 900;
    text-align: center;
    background: linear-gradient(135deg, #ffffff, #00d4ff, #a855f7);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
    animation: glowPulse 2s infinite alternate;
    letter-spacing: 2px;
}
.sub-title {
    text-align: center;
    color: #b8c1ec;
    font-size: 20px;
    margin-top: 10px;
    margin-bottom: 40px;
    opacity: 0.9;
}

/* Typing effect for sub-title (via JS) */
.typing {
    overflow: hidden;
    border-right: 2px solid #00d4ff;
    white-space: nowrap;
    margin: 0 auto;
    animation: typing 3s steps(40, end), blink-caret 0.75s step-end infinite;
}
@keyframes typing {
    from { width: 0; }
    to { width: 100%; }
}
@keyframes blink-caret {
    from, to { border-color: transparent; }
    50% { border-color: #00d4ff; }
}

/* Input area */
.custom-file-upload, textarea {
    background: rgba(0,0,0,0.5) !important;
    border: 1px solid rgba(0,212,255,0.3) !important;
    border-radius: 20px !important;
    color: white !important;
    transition: 0.3s;
}
textarea:focus, .custom-file-upload:hover {
    border-color: #00d4ff !important;
    box-shadow: 0 0 15px rgba(0,212,255,0.3);
}

/* Button */
.stButton > button {
    background: linear-gradient(90deg, #00b4d8, #4361ee, #7209b7);
    background-size: 200% auto;
    animation: gradientShift 3s ease infinite;
    border: none;
    border-radius: 50px;
    height: 65px;
    font-size: 22px;
    font-weight: 800;
    transition: 0.4s;
    box-shadow: 0 0 20px rgba(67,97,238,0.6);
}
.stButton > button:hover {
    transform: scale(1.02);
    box-shadow: 0 0 35px rgba(114,9,183,0.8);
}
@keyframes gradientShift {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

/* Metric cards with animated border */
.metric-card {
    background: rgba(0,0,0,0.6);
    backdrop-filter: blur(8px);
    border-radius: 28px;
    padding: 25px;
    text-align: center;
    border: 1px solid rgba(0,212,255,0.3);
    transition: all 0.3s ease;
    position: relative;
    overflow: hidden;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: -2px;
    left: -2px;
    right: -2px;
    bottom: -2px;
    background: linear-gradient(45deg, #00d4ff, #4361ee, #7209b7, #00d4ff);
    background-size: 300% 300%;
    border-radius: 28px;
    z-index: -1;
    opacity: 0;
    transition: opacity 0.3s;
    animation: borderGlow 3s ease infinite;
}
.metric-card:hover::before {
    opacity: 1;
}
@keyframes borderGlow {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
.metric-value {
    font-size: 44px;
    font-weight: 900;
    background: linear-gradient(135deg, #fff, #00d4ff);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
}

/* Result cards hover effect */
.result-card {
    background: rgba(15, 20, 45, 0.7);
    backdrop-filter: blur(8px);
    border-radius: 28px;
    padding: 20px;
    margin: 20px 0;
    border: 1px solid rgba(0,212,255,0.2);
    transition: 0.3s;
    cursor: pointer;
}
.result-card:hover {
    transform: translateY(-5px);
    border-color: #00d4ff;
    box-shadow: 0 10px 30px rgba(0,212,255,0.2);
}
.category-name {
    font-size: 26px;
    font-weight: 800;
    color: white;
}
.progress-bar {
    background: linear-gradient(90deg, #00d4ff, #7209b7);
    animation: shimmer 2s infinite;
}
@keyframes shimmer {
    0% { background-position: 0% 0%; }
    100% { background-position: 200% 0%; }
}
.success-box {
    background: linear-gradient(135deg, rgba(0,255,170,0.1), rgba(0,212,255,0.1));
    border-left: 5px solid #00d4ff;
}
</style>

<div id="stars-canvas"></div>
<div class="orb" style="width: 400px; height: 400px; background: #4361ee; top: -150px; left: -150px;"></div>
<div class="orb" style="width: 500px; height: 500px; background: #7209b7; bottom: -200px; right: -200px; animation-duration: 25s;"></div>
<div class="orb" style="width: 300px; height: 300px; background: #00d4ff; top: 40%; left: 70%; animation-duration: 18s; opacity: 0.2;"></div>

<script>
// Starfield with twinkling
const canvas = document.createElement('canvas');
canvas.id = 'stars-field';
canvas.style.position = 'fixed';
canvas.style.top = '0';
canvas.style.left = '0';
canvas.style.width = '100%';
canvas.style.height = '100%';
canvas.style.zIndex = '0';
canvas.style.pointerEvents = 'none';
document.body.appendChild(canvas);
const ctx = canvas.getContext('2d');
let stars = [];
let shootingStars = [];

function resizeCanvas() {
    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;
}
window.addEventListener('resize', resizeCanvas);
resizeCanvas();

// Create stars
for (let i = 0; i < 300; i++) {
    stars.push({
        x: Math.random() * canvas.width,
        y: Math.random() * canvas.height,
        radius: Math.random() * 2,
        alpha: Math.random() * 0.8 + 0.2,
        twinkleSpeed: 0.01 + Math.random() * 0.03,
        phase: Math.random() * Math.PI * 2
    });
}

function drawStars() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    for (let s of stars) {
        s.alpha = 0.4 + 0.4 * Math.sin(Date.now() * s.twinkleSpeed + s.phase);
        ctx.beginPath();
        ctx.arc(s.x, s.y, s.radius, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(255, 255, 255, ${s.alpha})`;
        ctx.fill();
    }
    // shooting stars
    for (let i = shootingStars.length-1; i >= 0; i--) {
        let ss = shootingStars[i];
        ss.x += ss.vx;
        ss.y += ss.vy;
        ss.life--;
        if (ss.life <= 0 || ss.x > canvas.width || ss.y > canvas.height || ss.x < 0 || ss.y < 0) {
            shootingStars.splice(i,1);
            continue;
        }
        ctx.beginPath();
        ctx.moveTo(ss.x, ss.y);
        ctx.lineTo(ss.x - ss.vx * 10, ss.y - ss.vy * 10);
        ctx.strokeStyle = `rgba(255, 255, 200, ${ss.life/50})`;
        ctx.lineWidth = 2;
        ctx.stroke();
    }
    requestAnimationFrame(drawStars);
}
drawStars();

setInterval(() => {
    if (Math.random() < 0.1) {
        shootingStars.push({
            x: Math.random() * canvas.width,
            y: 0,
            vx: (Math.random() - 0.5) * 2,
            vy: Math.random() * 3 + 4,
            life: 50
        });
    }
}, 3000);
</script>
""", unsafe_allow_html=True)

# =========================================================
# UI LAYOUT
# =========================================================
st.markdown("""
<div style="text-align: center; animation: fadeInUp 1s;">
    <div class="main-title">🌌 COSMIC AI RESUME ANALYZER</div>
    <div class="sub-title typing">Next Generation Resume Intelligence • AI Career Prediction Engine</div>
</div>
""", unsafe_allow_html=True)

with st.container():
    st.markdown('<div class="main-container">', unsafe_allow_html=True)

    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown("### 📄 Upload or Paste Resume")
        uploaded_file = st.file_uploader("Upload Resume (PDF/DOCX/TXT)", type=["pdf", "docx", "txt"],
                                         label_visibility="collapsed")
        resume_text = st.text_area("Or paste resume content", height=300, placeholder="Paste your resume here...",
                                   key="resume_input")

        if uploaded_file:
            with st.spinner("🛸 Reading file..."):
                if uploaded_file.type == "application/pdf":
                    file_text = read_pdf(uploaded_file)
                elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
                    file_text = read_docx(uploaded_file)
                else:
                    file_text = StringIO(uploaded_file.getvalue().decode("utf-8")).read()
                resume_text = file_text
                st.success("✅ File loaded!")

    with col_right:
        st.markdown("### 🪐 Features")
        st.info("🔍 **Multi-category scanning** – We analyze your resume against 20+ career paths.")
        st.info("⚡ **AI confidence scoring** – Each match is given a percentage score.")
        st.info("📊 **Radar visualization** – See your strengths across domains.")
        st.info("🌠 **Cosmic insights** – Get actionable feedback.")

    # Analyze button
    if st.button("🚀 Analyze Resume", use_container_width=True):
        if not resume_text or len(resume_text.strip()) < 50:
            st.warning("⚠️ Please provide at least 50 characters of resume content.")
        else:
            with st.spinner("🌠 Analyzing with Cosmic AI... Please wait."):
                results = predict_resume(resume_text)
                total_words = len(resume_text.split())
                top_cat, top_score = results[0]

                # Animated counters via JS (we'll use st.metric with HTML update later)
                # But for simplicity, we show numbers with CSS animation

                # Metrics row
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-title">📝 Resume Words</div>
                        <div class="metric-value" id="word-count">{total_words}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with col2:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-title">⭐ Best Career Match</div>
                        <div class="metric-value">{top_cat}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with col3:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-title">🎯 AI Confidence</div>
                        <div class="metric-value" id="confidence">{top_score}%</div>
                    </div>
                    """, unsafe_allow_html=True)

                # Success box
                st.markdown(f"""
                <div class="success-box">
                ✅ <strong>Analysis complete</strong> – Top match: <span style="color:#00d4ff">{top_cat}</span> with {top_score}% confidence.<br>
                🌟 Explore the radar chart and category scores below.
                </div>
                """, unsafe_allow_html=True)

                # Radar chart
                st.markdown("### 📡 Cosmic Radar – Skill Compatibility")
                radar_fig = create_radar_chart(results)
                st.plotly_chart(radar_fig, use_container_width=True)

                # Detailed results
                st.markdown("### 🧬 Multi-Category Eligibility Scores")
                for cat, conf in results:
                    st.markdown(f"""
                    <div class="result-card">
                        <div class="category-name">{cat}</div>
                        <div class="score-text">Eligibility Score : {conf}%</div>
                        <div class="progress-container">
                            <div class="progress-bar" style="width: {conf}%;"></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

# Add counter animation (JavaScript)
st.markdown("""
<script>
function animateNumber(element, start, end, duration) {
    if (!element) return;
    let startTime = null;
    function step(currentTime) {
        if (!startTime) startTime = currentTime;
        const progress = Math.min((currentTime - startTime) / duration, 1);
        const value = Math.floor(progress * (end - start) + start);
        element.innerText = value + (element.id === 'confidence' ? '%' : '');
        if (progress < 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
}
window.addEventListener('load', () => {
    const wordEl = document.getElementById('word-count');
    const confEl = document.getElementById('confidence');
    if (wordEl) animateNumber(wordEl, 0, parseInt(wordEl.innerText), 1000);
    if (confEl) animateNumber(confEl, 0, parseFloat(confEl.innerText), 1000);
});
</script>
""", unsafe_allow_html=True)
