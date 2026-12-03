import os
import json
import faiss
import streamlit as st
import numpy as np
from pathlib import Path
from groq import Groq
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="NEXUS Enterprise AI", page_icon="🏢", layout="wide")

# ==========================================
# CSS - 5 SEC ANIMATION ONLY
# ==========================================
st.markdown("""
<style>
.stApp { background: #0b1020; color: #f1f5f9; }
[data-testid="stSidebar"] { background: #111a2e; }
.answer-box { background: #151f35; padding: 20px; border-radius: 12px; border: 1px solid #293958; }
[data-testid="stChatInput"] textarea { color: #111827 !important; background-color: #ffffff !important; -webkit-text-fill-color: #111827 !important; }

/* 5 SECOND ANIMATION WRAPPER */
.nexus-wrapper {
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    margin: 30px 0 10px 0;
    animation: hideAnimation 0.5s forwards;
    animation-delay: 5s;
}
@keyframes hideAnimation {
    to { opacity: 0; height: 0; margin: 0; overflow: hidden; pointer-events: none; }
}

.nexus-globe {
    width: 180px; height: 180px; border-radius: 50%;
    background: radial-gradient(circle at 30% 30%, #2a4b9b, #0b1020 60%);
    box-shadow: 0 0 25px #168bff, inset -20px -10px 40px #000;
    position: relative; display: flex; align-items: center; justify-content: center;
    animation: float 2s ease-in-out infinite;
    border: 2px solid #1e3a8a;
}
.nexus-globe::before {
    content: ''; position: absolute; width: 100%; height: 100%; border-radius: 50%;
    background: url('https://upload.wikimedia.org/wikipedia/commons/0/0d/World_map_blue_dots.png');
    background-size: cover; opacity: 0.3; animation: rotateEarth 10s linear infinite;
}
@keyframes rotateEarth { from { background-position: 0 0; } to { background-position: 360px 0; } }
@keyframes float { 0%, 100% { transform: translateY(0px); } 50% { transform: translateY(-8px); } }
.welcome-text { text-align:center; color:white; letter-spacing:5px; margin-top:20px; font-size:18px; font-weight:600; text-shadow: 0 0 10px #168bff; }
</style>
""", unsafe_allow_html=True)

# ==========================================
# ==========================================
# WELCOME - FIXED (NO EARTH ANIMATION)
# ==========================================
st.markdown("""
<h1 style="
    text-align:center; 
    font-size:70px; 
    font-weight:900; 
    color:white; 
    letter-spacing:10px; 
    margin-top:100px; 
    margin-bottom:10px;
    text-shadow: 0 0 25px #168bff;
">
NEXUS SERVICE
</h1>
<p style="text-align:center; color:#aab6cc; letter-spacing:5px; font-size:18px;">WELCOME TO NEXUS EARTH ANIMATION</p>
""", unsafe_allow_html=True)
# ==========================================
# LOADERS
# ==========================================
@st.cache_resource
def load_models():
    return SentenceTransformer('all-MiniLM-L6-v2')

@st.cache_resource
def load_faiss_index():
    try:
        index = faiss.read_index("faiss_index.bin")
        with open("knowledge.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        return index, data
    except:
        return None, None

model = load_models()
faiss_index, knowledge_data = load_faiss_index()

try:
    client = Groq(api_key=st.secrets["GROQ_API_KEY"])
except:
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ==========================================
# SIDEBAR
# ==========================================
with st.sidebar:
    st.markdown('### NEXUS Enterprise AI')
    if faiss_index is not None:
        st.success(f"KB Loaded: {len(knowledge_data)} docs")
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# ==========================================
# CHAT
# ==========================================
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

def search_knowledge(query, k=3):
    if faiss_index is None: return []
    q_emb = model.encode([query])
    D, I = faiss_index.search(np.array(q_emb).astype('float32'), k)
    return [knowledge_data[i] for i in I[0] if i < len(knowledge_data)]

def get_ai_response(query, context):
    if client is None: return "GROQ_API_KEY missing"
    prompt = f"You are NEXUS Enterprise AI.\nContext:\n{context}\n\nQuestion: {query}"
    completion = client.chat.completions.create(
        model="openai/gpt-oss-120b",  # <-- 120B MODEL SET
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=1000
    )
    return completion.choices[0].message.content

if prompt := st.chat_input("Ask anything..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    context_docs = search_knowledge(prompt)
    context_text = "\\n".join([str(d) for d in context_docs]) if context_docs else "No context."
    with st.chat_message("assistant"):
        with st.spinner("NEXUS thinking (120B)..."):
            response = get_ai_response(prompt, context_text)
            st.markdown(f'<div class="answer-box">{response}</div>', unsafe_allow_html=True)
    st.session_state.messages.append({"role": "assistant", "content": response})
