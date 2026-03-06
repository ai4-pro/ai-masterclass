# 📓 Notebook 04 — LLM Basics
## 🇮🇹 Introduzione agli LLM / 🇬🇧 Introduction to LLMs
**Vendor-agnostic · Ollama locale / Local · Azure OpenAI**

---

## Setup

```python
# ── 🇮🇹 Import e configurazione / 🇬🇧 Import and configuration ──────────────
import sys, os
sys.path.insert(0, '..')  # 🇮🇹 root del repo / 🇬🇧 repo root

from config import get_client, get_model, describe_config, settings

client = get_client()
model  = get_model()

print(f"✅ 🇮🇹 Backend / 🇬🇧 Backend: {describe_config()}")
print(f"✅ 🇮🇹 Modello / 🇬🇧 Model: {model}")
```

---

## 1. 🇮🇹 Prima chiamata LLM / 🇬🇧 First LLM call

```python
response = client.chat.completions.create(
    model=model,
    messages=[
        # 🇮🇹 Il system prompt definisce il comportamento del modello
        # 🇬🇧 The system prompt defines the model's behaviour
        {"role": "system", "content": (
            "🇮🇹 Sei un assistente esperto di AI. Rispondi in italiano. / "
            "🇬🇧 You are an AI expert assistant. Reply in Italian."
        )},
        {"role": "user", "content":
            "🇮🇹 Spiega il concetto di overfitting in 3 frasi. / "
            "🇬🇧 Explain the concept of overfitting in 3 sentences."
        },
    ],
    temperature=0.7,
    max_tokens=300,
)

print(response.choices[0].message.content)
# 🇮🇹 Controlla quanti token hai usato / 🇬🇧 Check how many tokens you used
print(f"\n📊 🇮🇹 Token usati / 🇬🇧 Tokens used: {response.usage.total_tokens}")
```

---

## 2. 🇮🇹 Streaming (risposta progressiva) / 🇬🇧 Streaming (progressive response)

```python
# 🇮🇹 Streaming: il testo arriva token per token, come su ChatGPT
# 🇬🇧 Streaming: text arrives token by token, like on ChatGPT
stream = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content":
        "🇮🇹 Cosa sono i Transformer? Spiega passo per passo. / "
        "🇬🇧 What are Transformers? Explain step by step."
    }],
    stream=True,
)

print("🤖 ", end="", flush=True)
for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
print()
```

---

## 3. 🇮🇹 Conversazione multi-turno / 🇬🇧 Multi-turn conversation

```python
# 🇮🇹 Manteniamo la history manualmente — così funzionano tutti gli LLM
# 🇬🇧 We maintain history manually — this is how all LLMs work under the hood
history = [
    {"role": "system", "content":
        "🇮🇹 Sei un tutor di Machine Learning. Sii conciso e chiaro. / "
        "🇬🇧 You are a Machine Learning tutor. Be concise and clear."
    }
]

def chat(user_message: str) -> str:
    history.append({"role": "user", "content": user_message})
    response = client.chat.completions.create(model=model, messages=history, temperature=0.7)
    answer = response.choices[0].message.content
    history.append({"role": "assistant", "content": answer})
    return answer

# 🇮🇹 Test conversazione — osserva come il modello ricorda il contesto
# 🇬🇧 Test conversation — notice how the model remembers context
print(chat("🇮🇹 Cos'è il gradient descent? / 🇬🇧 What is gradient descent?"))
print("---")
print(chat("🇮🇹 E qual è la differenza con la SGD? / 🇬🇧 And what is the difference with SGD?"))
print("---")
print(chat("🇮🇹 Fammi un esempio in Python? / 🇬🇧 Give me a Python example?"))
```

---

## 4. 🇮🇹 Output Strutturato (JSON) / 🇬🇧 Structured Output (JSON)

```python
import json

# 🇮🇹 Utile per estrarre dati strutturati dal testo
# 🇬🇧 Useful for extracting structured data from text
response = client.chat.completions.create(
    model=model,
    messages=[
        {"role": "system", "content":
            "🇮🇹 Rispondi SEMPRE con un JSON valido, nessun testo extra. / "
            "🇬🇧 ALWAYS reply with valid JSON, no extra text."
        },
        {"role": "user", "content": """
🇮🇹 Elenca 3 algoritmi ML con: name, type (supervised|unsupervised), use_case, complexity (low|medium|high).
🇬🇧 List 3 ML algorithms with: name, type, use_case, complexity. JSON list: [...]
"""}
    ],
    temperature=0.2,
    response_format={"type": "json_object"},
)

data = json.loads(response.choices[0].message.content)
print(json.dumps(data, indent=2, ensure_ascii=False))
```

---

## 5. 🇮🇹 Tecniche di Prompt Engineering / 🇬🇧 Prompt Engineering Techniques

```python
# ── 🇮🇹 Zero-shot: nessun esempio / 🇬🇧 Zero-shot: no examples ──────────────
zero_shot = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content":
        "🇮🇹 Classifica il sentiment di: 'Questo prodotto è fantastico!' / "
        "🇬🇧 Classify the sentiment of: 'This product is fantastic!'"
    }],
).choices[0].message.content

# ── 🇮🇹 Few-shot: con esempi / 🇬🇧 Few-shot: with examples ──────────────────
few_shot_prompt = """
🇮🇹 Classifica il sentiment. Esempi:
🇬🇧 Classify the sentiment. Examples:

'🇮🇹 Mi piace molto / 🇬🇧 I really like it' → POSITIVO / POSITIVE
'🇮🇹 È terribile / 🇬🇧 It is terrible'     → NEGATIVO / NEGATIVE
'🇮🇹 Va bene / 🇬🇧 It is okay'             → NEUTRO / NEUTRAL

🇮🇹 Testo / 🇬🇧 Text: 'This product is fantastic!'
"""
few_shot = client.chat.completions.create(
    model=model, messages=[{"role": "user", "content": few_shot_prompt}]
).choices[0].message.content

# ── 🇮🇹 Chain of Thought / 🇬🇧 Chain of Thought ────────────────────────────
cot = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content":
        "🇮🇹 Pensa passo per passo: un treno va a 120 km/h, deve percorrere 360 km. Quanto ci mette? / "
        "🇬🇧 Think step by step: a train goes at 120 km/h and must travel 360 km. How long does it take?"
    }],
).choices[0].message.content

print(f"🇮🇹 Zero-shot / 🇬🇧 Zero-shot: {zero_shot}")
print(f"🇮🇹 Few-shot / 🇬🇧 Few-shot:  {few_shot}")
print(f"🇮🇹 CoT / 🇬🇧 CoT:            {cot}")
```

---

## 6. 🇮🇹 Embeddings e Similarità / 🇬🇧 Embeddings and Similarity

```python
# 🇮🇹 Ollama: ollama pull nomic-embed-text
# 🇬🇧 Ollama: ollama pull nomic-embed-text (run this first for local embeddings)
from config import get_embedding_model
import numpy as np

def get_embedding(text: str) -> list[float]:
    # 🇮🇹 Converte testo in vettore numerico (embedding)
    # 🇬🇧 Converts text into a numerical vector (embedding)
    response = client.embeddings.create(model=get_embedding_model(), input=text)
    return response.data[0].embedding

def cosine_similarity(a: list, b: list) -> float:
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

sentences = [
    "🇮🇹 Il gatto dorme sul divano. / 🇬🇧 The cat sleeps on the sofa.",
    "🇮🇹 Un felino riposa sul sofà. / 🇬🇧 A feline rests on the couch.",
    "🇮🇹 Python è ottimo per il machine learning. / 🇬🇧 Python is great for machine learning.",
    "🇮🇹 La pizza napoletana è la migliore. / 🇬🇧 Neapolitan pizza is the best.",
]

embeddings = [get_embedding(s) for s in sentences]

print("🇮🇹 Similarità tra frasi / 🇬🇧 Sentence similarity:\n")
for i in range(len(sentences)):
    for j in range(i+1, len(sentences)):
        sim = cosine_similarity(embeddings[i], embeddings[j])
        print(f"  [{sim:.3f}] '{sentences[i][:40]}' ↔ '{sentences[j][:40]}'")
```

---

## 🏋️ 🇮🇹 Esercizi / 🇬🇧 Exercises

**ES 4.1** — 🇮🇹 Modifica il system prompt per far rispondere come esperto di un dominio (medicina, legge, cucina). Come cambia la qualità?
🇬🇧 Modify the system prompt to respond as a domain expert (medicine, law, cooking). How does quality change?

**ES 4.2** — 🇮🇹 Implementa `ask_with_retry(prompt, max_retries=3)` che riprova in caso di errore.
🇬🇧 Implement `ask_with_retry(prompt, max_retries=3)` that retries on error.

**ES 4.3** — 🇮🇹 Confronta la risposta con `temperature=0.0` e `temperature=1.0`, 5 volte ciascuna. Cosa osservi?
🇬🇧 Compare responses with `temperature=0.0` vs `temperature=1.0`, 5 runs each. What do you observe?

**ES 4.4** — 🇮🇹 Usa gli embeddings per trovare la frase più simile a una query in una lista di 10 frasi (mix italiano/inglese). Il modello capisce la similarità cross-lingua?
🇬🇧 Use embeddings to find the most similar sentence to a query from a list of 10 (mix Italian/English). Does the model understand cross-language similarity?

---

*← [[../Module-02_AI-In-Pratica/exercises/ex-02_ml-pipeline|Lab 02]] | → [[07_agents|Notebook 07: Agents / Agenti]]*
