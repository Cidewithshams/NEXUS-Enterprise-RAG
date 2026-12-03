import os
import json
import faiss
import streamlit as st
import numpy as np

from pathlib import Path
from groq import Groq
from sentence_transformers import SentenceTransformer

# ==========================================
# NEXUS ENTERPRISE AI ASSISTANT
# ==========================================

st.set_page_config(
    page_title="NEXUS Enterprise AI",
    page_icon="🏢",
    layout="wide"
)

# ==========================================
# CUSTOM UI
# ==========================================

st.markdown("""
<style>

/* Main application */

.stApp {
    background: #0b1020;
    color: #f1f5f9;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background: #111a2e;
}

[data-testid="stSidebar"] * {
    color: #f1f5f9;
}

/* Header */

.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #8b9cff;
}

.subtitle {
    color: #aab6cc;
    font-size: 15px;
}

/* Answer box */

.answer-box {
    background: #151f35;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #293958;
}

/* Chat input visibility fix */

[data-testid="stChatInput"] {
    background-color: #ffffff !important;
    border: 1px solid #64748b !important;
    border-radius: 12px !important;
}

[data-testid="stChatInput"] textarea {
    color: #111827 !important;
    background-color: #ffffff !important;
    caret-color: #111827 !important;
    font-size: 16px !important;
    -webkit-text-fill-color: #111827 !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #64748b !important;
    opacity: 1 !important;
    -webkit-text-fill-color: #64748b !important;
}

/* Chat message visibility */

[data-testid="stChatMessage"] {
    color: #f1f5f9 !important;
}

[data-testid="stChatMessage"] p {
    color: #f1f5f9 !important;
}

/* Buttons */

.stButton button {
    border-radius: 10px;
    font-weight: 600;
}

/* Expander */

.nexus-globe {
    position: relative;
    width: 200px;
    height: 200px;
    margin: 20px auto;
    border-radius: 50%;
    background: radial-gradient(circle at 30% 30%, #1e3a8a, #0b1020);
    box-shadow: 0 0 30px #168bff;
    display: flex;
    align-items: center;
    justify-content: center;
    animation: rotate 20s linear infinite;
}

@keyframes rotate {
    0% { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# FIXED WELCOME SECTION - ONLY THIS PART CHANGED
# ==========================================
st.markdown("""
<div class="nexus-globe">
    <h1 style="
        position: absolute;
        z-index: 5;
        top: 50%;
        left: 50%;
        transform: translate(-50%, -50%);
        width: 100%;
        text-align: center;
        color: white;
        font-size: 20px;
        letter-spacing: 2px;
        text-shadow: 0 0 15px #168bff;
        margin: 0;
    ">
    NEXUS
    </h1>
</div>
<p style="text-align:center; color:white; letter-spacing:5px; margin-top:15px; font-size:18px;">WELCOME TO NEXUS EARTH ANIMATION</p>
""", unsafe_allow_html=True)
