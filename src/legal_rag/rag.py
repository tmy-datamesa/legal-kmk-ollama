from langchain_ollama import ChatOllama
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
import logging
import os
import sys

# Local imports handling
try:
    from . import config
except ImportError:
    import config

logger = logging.getLogger(__name__)

class LegalMevzuatAsistani:
    """
    RAG (Retrieval-Augmented Generation) Sınıfı (Ollama Versiyonu).
    Soruları cevaplamak için ChromaDB'den ilgili metinleri getirir ve Yerel LLM'e sorar.
    """
    
    def __init__(self):
        self._setup_logging()
        
        logger.info("RAG servisi başlatılıyor (Ollama)...")
        
        try:
            # Embedding ve Vector Store Bağlantısı
            self.embeddings = OllamaEmbeddings(
                model=config.EMBEDDING_MODEL_NAME,
                base_url=config.OLLAMA_BASE_URL
            )
            
            if not os.path.exists(config.CHROMA_PERSIST_DIRECTORY):
                logger.warning(f"Vektör veritabanı bulunamadı: {config.CHROMA_PERSIST_DIRECTORY}. Lütfen önce 'make ingest' çalıştırın.")
            
            self.vectorstore = Chroma(
                persist_directory=config.CHROMA_PERSIST_DIRECTORY,
                embedding_function=self.embeddings
            )
            self.retriever = self.vectorstore.as_retriever(
                search_kwargs={"k": config.RETRIEVER_K}
            )
            
            # Ollama LLM
            logger.info(f"LLM Modeli: {config.LLM_MODEL_NAME}")
            self.model = ChatOllama(
                model=config.LLM_MODEL_NAME,
                base_url=config.OLLAMA_BASE_URL,
                temperature=0.3 # Daha deterministik olması için düşük sıcaklık
            )
            
            logger.info("RAG servisi hazır.")
            
        except Exception as e:
            logger.error(f"Başlatma hatası: {e}")
            raise e

    def _setup_logging(self):
        logging.basicConfig(level=logging.INFO)

    def get_relevant_context(self, query):
        """Soruyla ilgili metin parçalarını getirir."""
        try:
            docs = self.retriever.invoke(query)
            if not docs:
                return []
            return docs
        except Exception as e:
            logger.error(f"Retrieval hatası: {e}")
            return []

    def answer(self, query):
        """Soruyu cevaplar."""
        logger.info(f"Soru alındı: {query}")
        
        # 1. İlgili dokümanları bul
        docs = self.get_relevant_context(query)
        
        if not docs:
            return "Veritabanında ilgili bilgi bulunamadı. Lütfen 'make ingest' komutunu çalıştırdığınızdan emin olun."
            
        context_text = "\n\n".join([f"--- İLGİLİ METİN PARÇASI {i+1} ---\n{doc.page_content}" for i, doc in enumerate(docs)])
        
        # 2. Prompt Hazırlama
        system_instruction = """
        Sen Türkiye Cumhuriyeti Kat Mülkiyeti Kanunu konusunda uzman, yardımcı bir hukuk asistanısın.
        Görev: Kullanıcının sorusunu SADECE aşağıda verilen "KANUN METNİ"ni kullanarak cevapla.
        
        Kurallar:
        1. Asla kendi genel bilgini kullanma. Sadece verilen metne sadık kal.
        2. Eğer verilen metinde sorunun cevabı yoksa, kesinlikle uydurma ve "Bu konuda verilen metinlerde bilgi bulunmamaktadır." de.
        3. Cevabına ilgili madde numarasını belirterek başla (Örn: "Kat Mülkiyeti Kanunu Madde 20...").
        4. Hukuki terimleri mümkün olduğunca sadeleştirerek, günlük dilde açıkla.
        5. Cevabın net, anlaşılır ve profesyonel olsun.
        6. Kullanıcı ile TÜRKÇE konuş.
        """
        
        # Ollama için mesaj formatı
        messages = [
            ("system", system_instruction),
            ("human", f"KANUN METNİ:\n{context_text}\n\nSORU: {query}")
        ]
        
        # 3. Cevap Üretme
        try:
            response = self.model.invoke(messages)
            logger.info("Cevap üretildi.")
            
            # ChatOllama AIMessage döner, içeriğini alalım
            return response.content
        except Exception as e:
            logger.error(f"LLM hatası: {e}")
            return "Cevap üretilirken bir hata oluştu. Ollama servisinin çalıştığından emin olun."
