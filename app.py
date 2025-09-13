import streamlit as st
import os
import json
import pandas as pd
from datetime import datetime
from io import BytesIO
import tempfile
import base64

# Core Libraries
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Document Processing
import PyPDF2
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

# Text-to-Speech
from gtts import gTTS

# Environment Configuration
from dotenv import load_dotenv
load_dotenv()

# Page Configuration
st.set_page_config(
    page_title="🎓 Granite 2B Study Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
.main-header {
    font-size: 3rem;
    color: #2E7D32;
    text-align: center;
    margin-bottom: 2rem;
    text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
}
.model-badge {
    background: linear-gradient(90deg, #4CAF50, #2E7D32);
    color: white;
    padding: 0.5rem 1rem;
    border-radius: 20px;
    text-align: center;
    font-weight: bold;
    margin: 1rem 0;
}
.feature-box {
    background-color: #f8f9fa;
    padding: 1rem;
    border-radius: 10px;
    border-left: 4px solid #4CAF50;
    margin: 1rem 0;
}
.chat-message {
    padding: 1rem;
    border-radius: 10px;
    margin: 0.5rem 0;
}
.user-message {
    background-color: #e8f5e8;
    margin-left: 15%;
    border-left: 4px solid #4CAF50;
}
.bot-message {
    background-color: #f5f5f5;
    margin-right: 15%;
    border-left: 4px solid #2196F3;
}
.stats-container {
    display: flex;
    justify-content: space-around;
    margin: 1rem 0;
}
.stat-box {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    padding: 1rem;
    border-radius: 10px;
    text-align: center;
    min-width: 120px;
}
</style>
""", unsafe_allow_html=True)

class Granite2BStudyAssistant:
    def __init__(self):
        self.model_name = "ibm-granite/granite-3.2-2b-instruct"
        self.tokenizer = None
        self.model = None
        self.embedding_model = None
        self.initialize_session_state()
        self.initialize_models()

    def initialize_session_state(self):
        """Initialize Streamlit session state variables"""
        defaults = {
            'documents': [],
            'vector_store': None,
            'document_chunks': [],
            'chat_history': [],
            'references': [],
            'models_loaded': False,
            'session_data': {
                'session_id': datetime.now().strftime("%Y%m%d_%H%M%S"),
                'start_time': datetime.now(),
                'documents_processed': [],
                'questions_asked': 0,
                'answers_generated': 0,
                'model_used': 'Granite 3.2 2B Instruct'
            }
        }

        for key, value in defaults.items():
            if key not in st.session_state:
                st.session_state[key] = value

    def initialize_models(self):
        """Initialize Granite 2B Instruct model"""
        if st.session_state.models_loaded:
            return

        try:
            # Configuration
            use_quantization = os.getenv('ENABLE_QUANTIZATION', 'true').lower() == 'true'
            use_gpu_setting = os.getenv('USE_GPU', 'auto').lower()

            # Auto-detect GPU
            if use_gpu_setting == 'auto':
                use_gpu = torch.cuda.is_available()
            else:
                use_gpu = use_gpu_setting == 'true' and torch.cuda.is_available()

            device_info = "🚀 GPU" if use_gpu else "💻 CPU"
            quant_info = "✅ Enabled" if use_quantization and use_gpu else "❌ Disabled"

            # Display loading info
            st.info(f"🔄 Loading Granite 2B Instruct Model...")
            st.info(f"Device: {device_info} | Quantization: {quant_info}")

            with st.spinner("🤖 Initializing Granite 2B model..."):
                quantization_config = None
                if use_quantization and use_gpu:
                    quantization_config = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=torch.bfloat16,
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_quant_storage=torch.uint8
                    )

                # Load tokenizer
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name,
                    trust_remote_code=True,
                    token=os.getenv('HUGGINGFACE_API_TOKEN'),
                    padding_side="left"
                )

                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                    self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

                # Load model
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    device_map='auto' if use_gpu else None,
                    torch_dtype=torch.bfloat16 if use_gpu else torch.float32,
                    trust_remote_code=True,
                    quantization_config=quantization_config,
                    token=os.getenv('HUGGINGFACE_API_TOKEN'),
                    low_cpu_mem_usage=True,
                    use_cache=True
                )

                if not use_gpu:
                    self.model = self.model.to('cpu')

                self.model.eval()

            with st.spinner("🔍 Loading embedding model..."):
                self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

            st.session_state.models_loaded = True
            st.success("✅ Granite 2B Instruct loaded successfully!")

            memory_info = "~4-6GB" if use_quantization else "~8-12GB"
            st.markdown(f"""
            <div class="model-badge">
                🤖 IBM Granite 3.2 2B Instruct Ready | {device_info} | Memory: {memory_info}
            </div>
            """, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"❌ Error loading Granite 2B model: {str(e)}")
            self.load_fallback()

    def load_fallback(self):
        """Load CPU-only fallback if GPU loading fails"""
        try:
            st.warning("🔄 Loading CPU fallback...")

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True
            )

            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float32,
                trust_remote_code=True,
                low_cpu_mem_usage=True
            ).to('cpu')

            self.model.eval()
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

            st.session_state.models_loaded = True
            st.success("✅ CPU fallback loaded successfully!")

        except Exception as e:
            st.error(f"❌ Fallback failed: {str(e)}")
            st.stop()

    # ------------------------------
    # Document & RAG utilities
    # ------------------------------
    def extract_text_from_pdf(self, file_bytes: bytes) -> str:
        """Extract plain text from a PDF byte stream."""
        try:
            reader = PyPDF2.PdfReader(BytesIO(file_bytes))
            pages_text = []
            for page in reader.pages:
                try:
                    pages_text.append(page.extract_text() or "")
                except Exception:
                    continue
            return "\n".join(pages_text).strip()
        except Exception as e:
            st.error(f"Failed to read PDF: {e}")
            return ""

    def chunk_text(self, text: str, source: str, chunk_size: int = 1000, chunk_overlap: int = 200):
        """Split text into overlapping chunks with minimal metadata."""
        if not text:
            return []
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", ".", "?", "!", ",", " "]
        )
        chunks = splitter.split_text(text)
        return [
            {"text": c.strip(), "source": source, "chunk_id": i}
            for i, c in enumerate(chunks) if c and c.strip()
        ]

    def _embed_texts(self, texts):
        """Encode texts using SentenceTransformer and L2-normalize for cosine sims via inner product."""
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        embeddings = self.embedding_model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        # Safe normalize
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        embeddings = (embeddings / norms).astype(np.float32)
        return embeddings

    def build_vector_store(self, chunks):
        """Build an in-memory FAISS index (inner product on normalized embeddings)."""
        if not chunks:
            st.warning("No chunks to index.")
            return None
        texts = [c["text"] for c in chunks]
        embeddings = self._embed_texts(texts)
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        store = {"index": index, "chunks": chunks, "dim": dim}
        st.session_state.vector_store = store
        st.session_state.document_chunks = chunks
        return store

    def search(self, query: str, top_k: int = 4):
        store = st.session_state.get("vector_store")
        if not store or not query:
            return []
        q_emb = self._embed_texts([query])
        D, I = store["index"].search(q_emb, min(top_k, len(store["chunks"])) )
        results = []
        for score, idx in zip(D[0].tolist(), I[0].tolist()):
            if idx == -1:
                continue
            ch = store["chunks"][idx]
            results.append({"text": ch["text"], "source": ch.get("source", "unknown"), "score": float(score)})
        return results

    def generate_answer(self, query: str, top_k: int = 4, temperature: float = 0.7, max_new_tokens: int = 512):
        """Generate an answer using the LLM with retrieved context."""
        # Retrieve context
        retrieved = self.search(query, top_k=top_k)
        context_blocks = [f"[{i+1}] {r['text']}" for i, r in enumerate(retrieved)]
        context_str = "\n\n".join(context_blocks) if context_blocks else "(no context available)"

        system_prompt = (
            "You are a helpful study assistant. Use the provided context to answer. "
            "If the answer is not in the context, say you are unsure. Be concise."
        )
        prompt = (
            f"<system>\n{system_prompt}\n</system>\n\n"
            f"<context>\n{context_str}\n</context>\n\n"
            f"<question>\n{query}\n</question>\n\n"
            f"Answer:"
        )

        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.9,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.eos_token_id
            )

        full_text = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        # Try to strip the prompt from the decoded output
        answer = full_text.replace(prompt, "", 1).strip()

        # Track references
        st.session_state.references = [
            {"id": i+1, "source": r["source"], "score": r["score"]}
            for i, r in enumerate(retrieved)
        ]
        st.session_state.session_data["answers_generated"] += 1
        return answer, retrieved

    def text_to_speech(self, text: str) -> bytes | None:
        """Convert text to speech using gTTS and return audio bytes (MP3)."""
        try:
            tts = gTTS(text=text)
            buf = BytesIO()
            tts.write_to_fp(buf)
            buf.seek(0)
            return buf.read()
        except Exception as e:
            st.warning(f"TTS failed: {e}")
            return None

    def reset_session(self):
        """Clear chat and vector store while preserving loaded models."""
        st.session_state["documents"] = []
        st.session_state["vector_store"] = None
        st.session_state["document_chunks"] = []
        st.session_state["chat_history"] = []
        st.session_state["references"] = []
        st.session_state.session_data["documents_processed"] = []


def main():
    assistant = Granite2BStudyAssistant()

    st.markdown('<h1 class="main-header">🎓 Granite 2B Study Assistant</h1>', unsafe_allow_html=True)

    if not st.session_state.models_loaded:
        st.warning("⏳ Loading models... Please wait.")
        st.stop()

    # Sidebar: Document upload and settings
    with st.sidebar:
        st.subheader("📄 Documents")
        uploaded_files = st.file_uploader(
            "Upload PDFs", type=["pdf"], accept_multiple_files=True
        )
        process = st.button("Build Knowledge Base", type="primary")

        st.divider()
        st.subheader("⚙️ Settings")
        top_k = st.slider("Top-K context", min_value=1, max_value=8, value=4)
        temperature = st.slider("Temperature", min_value=0.0, max_value=1.5, value=0.7, step=0.05)
        max_new_tokens = st.slider("Max new tokens", min_value=64, max_value=1024, value=512, step=32)

        st.divider()
        if st.button("🧹 Clear Session"):
            assistant.reset_session()
            st.experimental_rerun()

        # Device/quantization info
        use_gpu = torch.cuda.is_available()
        use_quantization = os.getenv('ENABLE_QUANTIZATION', 'true').lower() == 'true'
        st.caption(f"Device: {'GPU' if use_gpu else 'CPU'} | Quantization: {'On' if (use_gpu and use_quantization) else 'Off'}")

    # Build vector store if requested
    if process and uploaded_files:
        all_chunks = []
        doc_names = []
        with st.spinner("Processing documents..."):
            for f in uploaded_files:
                try:
                    data = f.read()
                    text = assistant.extract_text_from_pdf(data)
                    if not text:
                        continue
                    chunks = assistant.chunk_text(text, source=f.name)
                    all_chunks.extend(chunks)
                    doc_names.append(f.name)
                except Exception as e:
                    st.warning(f"Failed to process {f.name}: {e}")
            if all_chunks:
                assistant.build_vector_store(all_chunks)
                st.session_state.documents = doc_names
                st.session_state.session_data['documents_processed'] = doc_names
                st.success(f"Indexed {len(all_chunks)} chunks from {len(doc_names)} document(s).")
            else:
                st.warning("No text extracted from uploaded PDFs.")

    # Show current KB status
    kb = st.session_state.get("vector_store")
    with st.container():
        cols = st.columns(3)
        cols[0].markdown(
            f"<div class='stat-box'><div>📚 Docs</div><div style='font-size:1.2rem;font-weight:700'>{len(st.session_state.get('documents', []))}</div></div>",
            unsafe_allow_html=True,
        )
        chunk_count = len(st.session_state.get('document_chunks', []))
        cols[1].markdown(
            f"<div class='stat-box'><div>🔎 Chunks</div><div style='font-size:1.2rem;font-weight:700'>{chunk_count}</div></div>",
            unsafe_allow_html=True,
        )
        cols[2].markdown(
            f"<div class='stat-box'><div>🤖 Answers</div><div style='font-size:1.2rem;font-weight:700'>{st.session_state['session_data']['answers_generated']}</div></div>",
            unsafe_allow_html=True,
        )

    # Chat UI
    st.subheader("💬 Ask a question")
    with st.form("chat_form", clear_on_submit=False):
        user_query = st.text_input("Your question", placeholder="Ask about the uploaded documents or any topic...")
        submit = st.form_submit_button("Send")

    if submit and user_query:
        st.session_state['session_data']['questions_asked'] += 1
        try:
            answer, refs = assistant.generate_answer(user_query, top_k=top_k, temperature=temperature, max_new_tokens=max_new_tokens)
            st.session_state['chat_history'].append({
                'user': user_query,
                'assistant': answer,
                'references': refs,
            })
        except Exception as e:
            st.error(f"Failed to generate answer: {e}")

    # Render chat history
    for turn in st.session_state.get('chat_history', []):
        st.markdown(f"<div class='chat-message user-message'><b>You:</b><br>{turn['user']}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='chat-message bot-message'><b>Assistant:</b><br>{turn['assistant']}</div>", unsafe_allow_html=True)
        if turn.get('references'):
            with st.expander("References"):
                for i, r in enumerate(turn['references'], start=1):
                    st.write(f"[{i}] {r['source']} (score: {r['score']:.3f})")

    # TTS for latest answer
    if st.session_state.get('chat_history'):
        last_answer = st.session_state['chat_history'][-1]['assistant']
        col1, col2 = st.columns([1,1])
        if col1.button("🔊 Read last answer"):
            audio = assistant.text_to_speech(last_answer)
            if audio:
                st.audio(audio, format='audio/mp3')
                st.download_button("Download audio", data=audio, file_name="answer.mp3", mime="audio/mpeg")
            else:
                st.info("TTS not available.")


if __name__ == "__main__":
    main()
