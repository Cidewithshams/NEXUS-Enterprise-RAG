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
# CUSTOM UI + EARTH ANIMATION
# ==========================================
st.markdown("""
<style>
.stApp { background: #0b1020; color: #f1f5f9; }
[data-testid="stSidebar"] { background: #111a2e; }
[data-testid="stSidebar"] * { color: #f1f5f9; }
.main-title { font-size: 36px; font-weight: 800; color: #8b9cff; }
.subtitle { color: #aab6cc; font-size: 15px; }
.answer-box { background: #151f35; padding: 20px; border-radius: 12px; border: 1px solid #293958; }
[data-testid="stChatInput"] { background-color: #ffffff !important; border: 1px solid #64748b !important; border-radius: 12px !important; }
[data-testid="stChatInput"] textarea { color: #111827 !important; background-color: #ffffff !important; -webkit-text-fill-color: #111827 !important; }
[data-testid="stChatMessage"] p { color: #f1f5f9 !important; }
.stButton button { border-radius: 10px; font-weight: 600; }

/* NEXUS EARTH ANIMATION */
.nexus-wrapper { display: flex; flex-direction: column; align-items: center; justify-content: center; margin: 30px 0 10px 0; }
.nexus-globe {
    width: 180px; height: 180px; border-radius: 50%;
    background: radial-gradient(circle at 30% 30%, #2a4b9b, #0b1020 60%);
    box-shadow: 0 0 25px #168bff, inset -20px -10px 40px #000;
    position: relative; display: flex; align-items: center; justify-content: center;
    animation: float 4s ease-in-out infinite;
    border: 2px solid #1e3a8a;
}
.nexus-globe::before {
    content: ''; position: absolute; width: 100%; height: 100%; border-radius: 50%;
    background: url('https://upload.wikimedia.org/wikipedia/commons/0/0d/World_map_blue_dots.png');
    background-size: cover; opacity: 0.3; animation: rotateEarth 20s linear infinite;
}
@keyframes rotateEarth { from { background-position: 0 0; } to { background-position: 360px 0; } }
@keyframes float { 0%, 100% { transform: translateY(0px); } 50% { transform: translateY(-10px); } }
.welcome-text { text-align:center; color:white; letter-spacing:5px; margin-top:20px; font-size:18px; font-weight:600; text-shadow: 0 0 10px #168bff; }
</style>
""", unsafe_allow_html=True)

# ==========================================
# WELCOME TO NEXUS EARTH ANIMATION - FIXED
# ==========================================
st.markdown("""
<div class="nexus-wrapper">
    <div class="nexus-globe">
        <h1 style="position:absolute; z-index:5; color:white; font-size:22px; letter-spacing:3px; text-shadow:0 0 15px #168bff; margin:0;">NEXUS</h1>
    </div>
    <p class="welcome-text">WELCOME TO NEXUS EARTH ANIMATION</p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# LOADERS
# ==========================================
@st.cache_resource
def load_models():
    model = SentenceTransformer('all-MiniLM-L6-v2')
    return model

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

# ==========================================
# GROQ CLIENT
# ==========================================
try:
    client = Groq(api_key=st.secrets["GROQ_API_KEY"])
except:
    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        client = Groq(api_key=groq_key)
    else:
        client = None

# ==========================================
# SIDEBAR
# ==========================================
with st.sidebar:
    st.markdown('<div class="main-title">NEXUS</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Enterprise AI Assistant</div>', unsafe_allow_html=True)
    st.divider()
    if faiss_index is not None:
        st.success(f"Knowledge Base Loaded: {len(knowledge_data)} docs")
    else:
        st.warning("Knowledge base not found. Upload faiss_index.bin & knowledge.json")
    st.divider()
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# ==========================================
# CHAT LOGIC
# ==========================================
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

def search_knowledge(query, k=3):
    if faiss_index is None:
        return []
    q_emb = model.encode([query])
    D, I = faiss_index.search(np.array(q_emb).astype('float32'), k)
    results = []
    for idx in I[0]:
        if idx < len(knowledge_data):
            results.append(knowledge_data[idx])
    return results

def get_ai_response(query, context):
    if client is None:
        return "GROQ_API_KEY set nahi hai. Streamlit secrets me add karo."
    prompt = f"You are NEXUS Enterprise AI. Use context to answer.\n\nContext:\n{context}\n\nQuestion: {query}\n\nAnswer in professional, concise style."
    try:
        completion = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=800
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"Error: {str(e)}"

# ==========================================
# CHAT INPUT
# ==========================================
if prompt := st.chat_input("Ask anything about your enterprise..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    context_docs = search_knowledge(prompt)
    context_text = "\n".join([str(d) for d in context_docs]) if context_docs else "No specific context found."

    with st.chat_message("assistant"):
        with st.spinner("NEXUS is thinking..."):
            response = get_ai_response(prompt, context_text)
            st.markdown(f'<div class="answer-box">{response}</div>', unsafe_allow_html=True)
    
    st.session_state.messages.append({"role": "assistant", "content": response})
