import streamlit as st
import pickle
import base64
import os
# ---------------- PAGE CONFIG ---------------- #
st.set_page_config(
    page_title="Resume Screening Test",
    page_icon="📄",
    layout="wide"
)

# ---------------- LOAD BACKGROUND ---------------- #
def get_base64(file):
    with open(file, "rb") as f:
        return base64.b64encode(f.read()).decode()

bg_img = get_base64("bg.png")

# ---------------- CSS THEME ---------------- #
st.markdown(f"""
<style>

.stApp {{
    background: url("data:image/png;base64,{bg_img}");
    background-size: cover;
    background-position: center;
}}

.overlay {{
    position: fixed;
    top:0;
    left:0;
    width:100%;
    height:100%;
    background: rgba(0,0,0,0.75);
    backdrop-filter: blur(6px);
    z-index:-1;
}}

.card {{
    background: rgba(20,25,35,0.93);
    width: 540px;
    padding: 45px;
    margin: auto;
    margin-top: 90px;
    border-radius: 18px;
    border: 2px solid rgba(79,220,255,0.3);
    box-shadow: 0px 0px 30px rgba(0,255,255,0.25);
    text-align: center;
}}

.card h1 {{
    font-size: 34px;
    font-weight: bold;
    color: #4fdcff;
}}

.card p {{
    font-size: 15px;
    color: #dcdcdc;
}}

section[data-testid="stFileUploader"] {{
    width: 420px;
    margin: auto;
}}

section[data-testid="stFileUploader"] label {{
    display: none;
}}

.stButton button {{
    background: linear-gradient(to right, #4fdcff, #00bcd4);
    color: black;
    font-size: 16px;
    font-weight: bold;
    border-radius: 10px;
    padding: 12px 35px;
    border: none;
}}

.result {{
    margin-top: 20px;
    font-size: 20px;
    font-weight: bold;
    color: cyan;
}}

</style>
""", unsafe_allow_html=True)

# Overlay
st.markdown("<div class='overlay'></div>", unsafe_allow_html=True)


# Get correct current folder path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Helper function to load files safely
def load_file(filename):
    return os.path.join(BASE_DIR, filename)

# ---------------- LOAD MODEL ---------------- #
@st.cache_resource
def load_model():
    with open(load_file("resume_classifier.pkl"), "rb") as f:
        model = pickle.load(f)

    with open(load_file("tfidf_vectorizer.pkl"), "rb") as f:
        vectorizer = pickle.load(f)

    with open(load_file("label_encoder.pkl"), "rb") as f:
        encoder = pickle.load(f)

    return model, vectorizer, encoder

# ---------------- UI CARD ---------------- #
st.markdown("""
<div class="card">
    <h1>Resume Screening Test</h1>
    <p>Paste the resume and detect the job category.</p>
</div>
""", unsafe_allow_html=True)

# Upload Resume Text Input
resume_text = st.text_area(
    "", placeholder="Paste resume text here...", height=200
)

# Button Center
st.markdown("<div style='text-align:center;'>", unsafe_allow_html=True)

if st.button("Screen Resume"):

    if resume_text.strip() == "":
        st.warning("⚠️ Please paste resume content first.")
    else:
        transformed = vectorizer.transform([resume_text])
        prediction = model.predict(transformed)
        category = encoder.inverse_transform(prediction)[0]

        st.markdown(
            f"<div class='result'>✅ Predicted Category: {category}</div>",
            unsafe_allow_html=True
        )

st.markdown("</div>", unsafe_allow_html=True)
st.markdown("""
<hr style="margin-top:60px; border:1px solid rgba(0,255,255,0.25);">

<div style="
    background: rgba(255,255,255,0.88);
    color: black;
    padding: 20px;
    border-radius: 14px;
    width: 750px;
    margin: 25px auto;
    text-align: center;
    font-size: 14px;
    line-height: 1.8;
    box-shadow: 0px 0px 18px rgba(0,0,0,0.35);
">

<b>About Us</b> <br>
<b>Resume Intelligence Platform</b> is an AI-powered Resume Screening system designed to help recruiters and organizations 
quickly classify resumes into the most suitable job categories.  
Built using <b>Machine Learning </b>, this tool improves hiring efficiency, reduces manual workload, 
and ensures faster candidate shortlisting.         
<a href="https://github.com/kaveri1613" target="_blank"
style="text-decoration:none; font-weight:bold; color:#0077b6;">
    GitHub</a>&nbsp; | &nbsp;<a href="https://linkedin.com/in/kaveri-dappili-3a7713285" target="_blank"
style="text-decoration:none; font-weight:bold; color:#0077b6;">
    LinkedIn </a> <br><br> © 2026 Resume Screening Project | Powered by <b>Streamlit + Machine Learning</b>

</div>
""", unsafe_allow_html=True)

