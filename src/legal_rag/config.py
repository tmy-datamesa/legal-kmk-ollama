"""
Konfigürasyon (Ayarlar) Dosyası

Bu dosya projenin tüm ayarlarını tek bir yerde toplar.
Ollama entegrasyonu için yapılandırılmıştır.
"""

import os
from dotenv import load_dotenv

# .env dosyasını yükle (Google API key artık zorunlu değil)
load_dotenv()

# Model Ayarları (Ollama)
OLLAMA_BASE_URL = "http://localhost:11434"
EMBEDDING_MODEL_NAME = "nomic-embed-text" # Embedding için optimize model
LLM_MODEL_NAME = "gemma2" # Türkçe için daha güçlü model (5.4GB - sisteminizde yüklü)

CHROMA_PERSIST_DIRECTORY = os.path.join(os.getcwd(), "data/chroma")
DATA_PATH = os.path.join(os.getcwd(), "data/raw/kat-mulkiyeti-kanunu.pdf")

# RAG Ayarları
CHUNK_SIZE = 2000
CHUNK_OVERLAP = 400
RETRIEVER_K = 10 # Kaç tane ilgili doküman getirilecek

# MLflow
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MLFLOW_EXPERIMENT_NAME = "Legal_RAG_Ollama"
