# 📓 Notebook 08 — RAG: Retrieval Augmented Generation
## 🇮🇹 Connetti il tuo LLM ai tuoi documenti / 🇬🇧 Connect your LLM to your documents
**Embeddings locali (no API key) · ChromaDB · Vendor-agnostic**

> 🇮🇹 **RAG** = invece di "allenare" il modello sui tuoi dati, gli fornisci i documenti rilevanti **al momento della domanda**. Il modello non "sa" nulla di nuovo — recupera e sintetizza.
> 🇬🇧 **RAG** = instead of "training" the model on your data, you provide the relevant documents **at query time**. The model doesn't "know" anything new — it retrieves and synthesises.

---

## 🇮🇹 Perché RAG? / 🇬🇧 Why RAG?

| 🇮🇹 Problema | 🇬🇧 Problem | 🇮🇹 Senza RAG | 🇬🇧 Without RAG | 🇮🇹 Con RAG | 🇬🇧 With RAG |
|-------------|-----------|-------------|--------------|-----------|------------|
| Dati aziendali privati | Private company data | LLM non li conosce | LLM doesn't know them | Indicizzati e recuperati | Indexed and retrieved |
| Info aggiornate | Fresh information | Cutoff training | Training cutoff | Aggiungi nuovi doc | Add new documents |
| Allucinazioni | Hallucinations | Alta probabilità | High probability | Ridotta al minimo | Minimised |
| Fine-tuning cost | Fine-tuning cost | Costoso | Expensive | Nessuno | None |

---

## 🇮🇹 Architettura RAG / 🇬🇧 RAG Architecture

```
🇮🇹 FASE OFFLINE (una volta):
🇬🇧 OFFLINE PHASE (once):
  Documenti → Chunking → Embeddings → Vector Store (ChromaDB)
  Documents → Chunking → Embeddings → Vector Store (ChromaDB)

🇮🇹 FASE ONLINE (ogni query):
🇬🇧 ONLINE PHASE (every query):
  Query → Embedding → Nearest Neighbor Search → Top-K Chunks
                                                      ↓
              Prompt = 🇮🇹 Contesto + Domanda / 🇬🇧 Context + Question
                                                      ↓
                                                   LLM → 🇮🇹 Risposta / 🇬🇧 Answer
```

---

## Setup

```python
# ── 🇮🇹 Import / 🇬🇧 Import ──────────────────────────────────────────────────
import sys
sys.path.insert(0, '..')

from src.rag_pipeline import RAGPipeline
from config import describe_config

print(f"🇮🇹 Backend LLM / 🇬🇧 LLM Backend: {describe_config()}")

# 🇮🇹 Nota sugli embeddings:
#   "local"  → sentence-transformers (CPU, nessun API key)
#   "openai" → text-embedding-3-small (richiede OPENAI_API_KEY)
#   "azure"  → text-embedding-3-large (richiede AZURE_OPENAI_API_KEY)
#
# 🇬🇧 Embedding note:
#   "local"  → sentence-transformers (CPU, no API key)
#   "openai" → text-embedding-3-small (needs OPENAI_API_KEY)
#   "azure"  → text-embedding-3-large (needs AZURE_OPENAI_API_KEY)
```

---

## 1. 🇮🇹 RAG su testi scritti a mano / 🇬🇧 RAG on hand-written texts

```python
# 🇮🇹 Crea pipeline RAG con embeddings locali (nessun API key!)
# 🇬🇧 Create RAG pipeline with local embeddings (no API key!)
rag = RAGPipeline(embedding_backend="local")

# 🇮🇹 Indicizzo documenti di esempio (simula knowledge base aziendale)
# 🇬🇧 Index sample documents (simulates a company knowledge base)
documents = [
    ("AI_Fondamenti_IT",
     """Il Machine Learning è una branca dell'intelligenza artificiale che permette
     ai computer di apprendere dai dati senza essere esplicitamente programmati.
     I principali tipi sono: supervised learning (dati etichettati),
     unsupervised learning (senza etichette), reinforcement learning (reward-based).
     Scikit-learn è la libreria Python di riferimento per il ML classico,
     mentre PyTorch e TensorFlow sono usati per il deep learning."""),

    ("AI_Fundamentals_EN",
     """Machine Learning is a branch of artificial intelligence that allows computers
     to learn from data without being explicitly programmed.
     The main types are: supervised learning (labelled data),
     unsupervised learning (unlabelled), reinforcement learning (reward-based).
     Scikit-learn is the standard Python library for classical ML,
     while PyTorch and TensorFlow are used for deep learning."""),

    ("GDPR_AI",
     """Il GDPR (Regolamento Generale sulla Protezione dei Dati) impone requisiti stringenti
     ai sistemi AI. L'Art. 22 garantisce il diritto a non essere soggetti a decisioni
     automatizzate con effetti significativi. I sistemi AI ad alto rischio devono documentare
     i dati di training, le metriche di fairness e i meccanismi di oversight.
     — GDPR imposes strict requirements on AI systems. Art. 22 guarantees the right
     not to be subject to automated decisions with significant effects."""),

    ("Ruoli_AI",
     """I principali ruoli nell'ecosistema AI sono: Data Scientist (analisi, modelli),
     Machine Learning Engineer (deploy in produzione), MLOps Engineer (infrastruttura ML),
     AI Solutions Architect (progettazione sistemi), AI Research Scientist (ricerca).
     Le competenze più richieste: Python, PyTorch, cloud platforms, comunicazione.
     — The main roles in the AI ecosystem: Data Scientist, ML Engineer, MLOps Engineer,
     AI Solutions Architect, AI Research Scientist."""),

    ("Transformer_Architecture",
     """I Transformer sono un'architettura introdotta nel paper 'Attention Is All You Need'
     (Vaswani et al., 2017). Il meccanismo centrale è la self-attention: ogni token
     'attende' a tutti gli altri nella sequenza. Modelli basati su Transformer:
     BERT (classificazione), GPT (generazione), T5 (encoder-decoder).
     — Transformers were introduced in 'Attention Is All You Need' (2017).
     The key mechanism is self-attention: each token 'attends' to all others."""),
]

for title, text in documents:
    n = rag.index_text(text, source=title)
    print(f"✅ '{title}': {n} 🇮🇹 chunk indicizzati / 🇬🇧 chunks indexed")

print(f"\n📊 Stats: {rag.stats()}")
```

---

## 2. 🇮🇹 Interroga la knowledge base / 🇬🇧 Query the knowledge base

```python
# 🇮🇹 La RAG funziona sia con domande in italiano che in inglese
# 🇬🇧 RAG works with both Italian and English questions
queries = [
    "🇮🇹 Cosa dice l'Art. 22 del GDPR?",
    "🇬🇧 What does GDPR Article 22 say?",
    "🇮🇹 Qual è la differenza tra ML Engineer e Data Scientist?",
    "🇬🇧 How does the Transformer attention mechanism work?",
    "🇮🇹 Quali librerie Python uso per il deep learning?",
]

for q in queries:
    print(f"\n❓ {q}")
    print("-" * 60)
    answer = rag.query(q)
    print(answer)
```

---

## 3. 🇮🇹 Retrieval trasparente / 🇬🇧 Transparent retrieval

```python
# 🇮🇹 Mostra esplicitamente quali documenti vengono recuperati e con quale similarità
# 🇬🇧 Explicitly show which documents are retrieved and with what similarity
query = "🇮🇹 Quali sono i ruoli professionali nell'AI? / 🇬🇧 What are the professional roles in AI?"

print(f"🔍 Query: {query}\n")
print("📄 🇮🇹 Documenti recuperati / 🇬🇧 Retrieved documents:")

docs = rag.retrieve(query, top_k=3)
for i, doc in enumerate(docs, 1):
    print(f"\n[{i}] 🇮🇹 Fonte / 🇬🇧 Source: {doc['source']} | "
          f"🇮🇹 Similarità / 🇬🇧 Similarity: {doc['similarity']:.3f}")
    print(f"    {doc['text'][:200]}...")

print("\n\n💬 🇮🇹 Risposta RAG / 🇬🇧 RAG Answer:")
print(rag.query(query))
```

---

## 4. 🇮🇹 RAG su file reali / 🇬🇧 RAG on real files

```python
import os

# 🇮🇹 Crea file di test sul disco / 🇬🇧 Create test files on disk
os.makedirs("../data/documents", exist_ok=True)

with open("../data/documents/python_tips.txt", "w", encoding="utf-8") as f:
    f.write("""
🇮🇹 Best Practice Python per Data Scientists / 🇬🇧 Python Best Practices for Data Scientists

1. 🇮🇹 Usa virtual environments / 🇬🇧 Use virtual environments: python -m venv .venv
2. 🇮🇹 Preferisci list comprehension / 🇬🇧 Prefer list comprehensions when readable
3. 🇮🇹 Type hints migliorano la leggibilità / 🇬🇧 Type hints improve readability
4. 🇮🇹 Usa dataclasses o Pydantic / 🇬🇧 Use dataclasses or Pydantic for data structures
5. 🇮🇹 Scrivi docstring per ogni funzione / 🇬🇧 Write docstrings for every function
6. 🇮🇹 Usa pathlib invece di os.path / 🇬🇧 Use pathlib instead of os.path
7. 🇮🇹 Usa f-string / 🇬🇧 Prefer f-strings
8. 🇮🇹 logging invece di print / 🇬🇧 Use logging instead of print in production
9. 🇮🇹 pytest per i test / 🇬🇧 pytest for tests — always run before deploying
""")

# 🇮🇹 Indicizzo la directory / 🇬🇧 Index the directory
rag2 = RAGPipeline(embedding_backend="local", collection_name="files-demo")
n = rag2.index_file("../data/documents/python_tips.txt")
print(f"🇮🇹 Indicizzati {n} chunk / 🇬🇧 Indexed {n} chunks")

# 🇮🇹 Test bilingue / 🇬🇧 Bilingual test
print(rag2.query("🇮🇹 Come gestisco i percorsi file in Python? / 🇬🇧 How do I handle file paths in Python?"))
```

---

## 5. 🇮🇹 RAG vs LLM diretto — confronto / 🇬🇧 RAG vs Direct LLM — comparison

```python
from config import get_client, get_model

client = get_client()
model = get_model()

# 🇮🇹 Domanda su informazioni "non nel training" (dati aziendali simulati)
# 🇬🇧 Question about "not in training" information (simulated company data)
question = "🇮🇹 Qual è la policy aziendale ADSUM sui dati AI? / 🇬🇧 What is the ADSUM company policy on AI data?"

# 🇮🇹 Indicizzo una policy aziendale fittizia / 🇬🇧 Index a fictional company policy
rag_company = RAGPipeline(embedding_backend="local", collection_name="company-policy")
rag_company.index_text(
    """
    🇮🇹 Policy ADSUM sull'uso dell'AI (2025):
    🇬🇧 ADSUM AI Use Policy (2025):
    1. 🇮🇹 Tutti i modelli AI devono essere approvati dal CTO prima del deploy.
       🇬🇧 All AI models must be approved by the CTO before deployment.
    2. 🇮🇹 I dati di training devono essere anonimizzati e documentati.
       🇬🇧 Training data must be anonymised and documented.
    3. 🇮🇹 Ogni sistema AI ad alto impatto richiede una valutazione di fairness.
       🇬🇧 Every high-impact AI system requires a fairness evaluation.
    4. 🇮🇹 I dati dei clienti non vanno mai inviati a LLM esterni senza consenso.
       🇬🇧 Customer data must never be sent to external LLMs without consent.
    5. 🇮🇹 Ogni AI in produzione deve avere un human-in-the-loop per decisioni critiche.
       🇬🇧 Every production AI must have a human-in-the-loop for critical decisions.
    """,
    source="ADSUM_AI_Policy_2025"
)

# 🇮🇹 LLM senza RAG (probabilmente allucina o dice "non lo so")
# 🇬🇧 LLM without RAG (likely hallucinates or says "I don't know")
raw = client.chat.completions.create(
    model=model, messages=[{"role": "user", "content": question}]
).choices[0].message.content

# 🇮🇹 LLM con RAG (risponde dai documenti)
# 🇬🇧 LLM with RAG (answers from documents)
rag_answer = rag_company.query(question)

print("=" * 60)
print("❌ 🇮🇹 LLM diretto (senza RAG) / 🇬🇧 Direct LLM (without RAG):")
print(raw)
print("\n" + "=" * 60)
print("✅ 🇮🇹 RAG (con knowledge base) / 🇬🇧 RAG (with knowledge base):")
print(rag_answer)
```

---

## 🏋️ 🇮🇹 Esercizi / 🇬🇧 Exercises

**ES 8.1** — 🇮🇹 Crea una knowledge base con 5 documenti su un topic di tuo interesse. Fai 10 domande e valuta la qualità delle risposte. Ci sono allucinazioni?
🇬🇧 Create a knowledge base with 5 documents on a topic of your choice. Ask 10 questions and evaluate the quality of answers. Are there hallucinations?

**ES 8.2** — 🇮🇹 Confronta le dimensioni dei chunk: `chunk_size=200`, `500`, `1000`. Come cambia la qualità per domande specifiche vs domande ampie?
🇬🇧 Compare chunk sizes: `chunk_size=200`, `500`, `1000`. How does quality change for specific vs broad questions?

**ES 8.3** — 🇮🇹 Implementa un **citation checker**: dopo la risposta RAG, mostra quale parte del testo sorgente ha generato ogni affermazione.
🇬🇧 Implement a **citation checker**: after the RAG answer, show which part of the source text generated each claim.

**ES 8.4 (🇮🇹 Avanzato / 🇬🇧 Advanced)** — 🇮🇹 Combina RAG + Agente: costruisci un agente che usa la RAG pipeline come tool per rispondere a domande sulla knowledge base aziendale.
🇬🇧 Combine RAG + Agent: build an agent that uses the RAG pipeline as a tool to answer questions about the company knowledge base.

```python
# 🇮🇹 Template ES 8.4 — RAG come tool per l'agente
# 🇬🇧 Template Ex 8.4 — RAG as an agent tool
from src.agent import Agent
from src.rag_pipeline import RAGPipeline

# 🇮🇹 Crea la pipeline RAG / 🇬🇧 Create the RAG pipeline
knowledge_rag = RAGPipeline(embedding_backend="local", collection_name="agent-kb")
knowledge_rag.index_text("...", source="company_docs")

# 🇮🇹 Tool handler che usa la RAG / 🇬🇧 Tool handler that uses RAG
def search_knowledge_base(query: str) -> str:
    """🇮🇹 Cerca nella knowledge base aziendale / 🇬🇧 Search the company knowledge base"""
    return knowledge_rag.query(query)

# 🇮🇹 Schema OpenAI per il tool / 🇬🇧 OpenAI schema for the tool
kb_tool = [{
    "type": "function",
    "function": {
        "name": "search_knowledge_base",
        "description": "🇮🇹 Cerca informazioni nella knowledge base aziendale. / 🇬🇧 Search for information in the company knowledge base.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "🇮🇹 Domanda da cercare / 🇬🇧 Question to search for"}
            },
            "required": ["query"]
        }
    }
}]

# 🇮🇹 Agente con accesso alla KB / 🇬🇧 Agent with KB access
kb_agent = Agent(
    system_prompt="🇮🇹 Rispondi usando la knowledge base aziendale. / 🇬🇧 Answer using the company knowledge base.",
    tools=kb_tool,
    tool_handlers={"search_knowledge_base": search_knowledge_base},
    verbose=True,
)

# TODO: 🇮🇹 Testa con domande sulla policy aziendale / 🇬🇧 Test with company policy questions
```

---

*← [[07_agents|🇮🇹 Notebook 07 — Agenti / 🇬🇧 Notebook 07 — Agents]] | → [[09_voice_realtime|🇮🇹 Notebook 09 — Voce / 🇬🇧 Notebook 09 — Voice]]*
