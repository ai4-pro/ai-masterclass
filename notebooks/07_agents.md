# 📓 Notebook 07 — Agenti AI in Python / Building AI Agents in Python
## 🇮🇹 Agenti vendor-agnostic da zero / 🇬🇧 Vendor-agnostic agents from scratch
**Ollama locale / Local · Azure OpenAI · Nessun framework / No framework**

> 🇮🇹 Un agente AI è un LLM che può usare **strumenti** (tool) e ragionare in loop finché non ha una risposta. Lo costruiamo da zero, senza LangChain o AutoGen.
> 🇬🇧 An AI agent is an LLM that can use **tools** and reason in a loop until it has an answer. We build it from scratch, without LangChain or AutoGen.

---

## 🇮🇹 Teoria: ReAct Loop / 🇬🇧 Theory: ReAct Loop

```
🇮🇹 Input Utente        🇬🇧 User Input
        ↓
  LLM ← 🇮🇹 pensa (Reasoning)     🇬🇧 thinks (Reasoning)
        ↓
  🇮🇹 Vuole usare un tool? (Acting)
  🇬🇧 Does it want to use a tool? (Acting)
        ├── SÌ / YES → 🇮🇹 esegui tool → aggiungi risultato → torna a LLM
        │               🇬🇧 execute tool → add result → back to LLM
        └── NO  / NO  → 🇮🇹 risposta finale → utente
                         🇬🇧 final answer → user
```

🇮🇹 Questo pattern si chiama **ReAct** (Reasoning + Acting) ed è la base di quasi tutti gli agenti moderni.
🇬🇧 This pattern is called **ReAct** (Reasoning + Acting) and is the foundation of almost all modern agents.

---

## Setup

```python
# ── 🇮🇹 Import e configurazione / 🇬🇧 Import and configuration ──────────────
import sys
sys.path.insert(0, '..')  # 🇮🇹 root del repo / 🇬🇧 repo root

from config import describe_config
from src.agent import Agent
from src.tools import get_tools, get_tool_handlers

print(f"🇮🇹 Backend / 🇬🇧 Backend: {describe_config()}")

# 🇮🇹 Modelli Ollama con function calling / 🇬🇧 Ollama models with function calling:
# llama3.1, mistral, mistral-nemo, phi4, qwen2.5
# 🇮🇹 Azure: gpt-4.5, gpt-4o, gpt-4o-mini / 🇬🇧 Azure: gpt-4.5, gpt-4o, gpt-4o-mini
```

---

## 1. 🇮🇹 Agente base — nessun tool / 🇬🇧 Basic agent — no tools

```python
agent = Agent(
    system_prompt=(
        "🇮🇹 Sei un assistente AI esperto di Machine Learning. "
        "Rispondi in italiano, in modo chiaro e conciso. "
        "Se non sai qualcosa, dillo esplicitamente.\n"
        "🇬🇧 You are an AI assistant expert in Machine Learning. "
        "Answer clearly and concisely. "
        "If you don't know something, say so explicitly."
    ),
    verbose=False,
)

# 🇮🇹 Test con una domanda semplice / 🇬🇧 Test with a simple question
response = agent.chat(
    "🇮🇹 Cos'è il Transfer Learning e quando si usa? / "
    "🇬🇧 What is Transfer Learning and when is it used?"
)
print(response)
```

---

## 2. 🇮🇹 Agente con tool — il cuore degli agenti / 🇬🇧 Agent with tools — the heart of agents

```python
# 🇮🇹 Il modello decide AUTONOMAMENTE quando usare i tool
# 🇬🇧 The model AUTONOMOUSLY decides when to use tools
agent_tools = Agent(
    system_prompt=(
        "🇮🇹 Sei un assistente AI tuttofare. Hai accesso a tool per: calcoli matematici, "
        "meteo, ricerche Wikipedia, ora corrente. Usa i tool quando necessario. "
        "Rispondi in italiano.\n"
        "🇬🇧 You are an all-purpose AI assistant. You have access to tools for: "
        "maths calculations, weather, Wikipedia searches, current time. "
        "Use tools when needed."
    ),
    tools=get_tools(),
    tool_handlers=get_tool_handlers(),
    verbose=True,  # 🇮🇹 mostra i tool call nel terminale / 🇬🇧 shows tool calls in terminal
)

# 🇮🇹 Domande di test — osserva quali tool vengono chiamati
# 🇬🇧 Test questions — watch which tools get called
questions = [
    "🇮🇹 Quanto fa 15 elevato alla quarta più la radice di 256? / 🇬🇧 What is 15 to the power of 4 plus the square root of 256?",
    "🇮🇹 Che tempo fa a Milano oggi? / 🇬🇧 What is the weather like in Milan today?",
    "🇮🇹 Chi ha inventato la backpropagation? / 🇬🇧 Who invented backpropagation?",
    "🇮🇹 Che ore sono? / 🇬🇧 What time is it?",
]

for q in questions:
    print(f"\n❓ {q}")
    print(f"💬 {agent_tools.run(q)}")
    agent_tools.reset()  # 🇮🇹 reset tra domande / 🇬🇧 reset between questions
```

---

## 3. 🇮🇹 Conversazione multi-turno con memoria / 🇬🇧 Multi-turn conversation with memory

```python
# 🇮🇹 La history viene mantenuta automaticamente tra chiamate a .chat()
# 🇬🇧 History is maintained automatically between calls to .chat()
memory_agent = Agent(
    system_prompt=(
        "🇮🇹 Sei un tutor di Python. Tieni traccia di quello che l'utente ha già imparato "
        "e adatta le spiegazioni di conseguenza. Rispondi in italiano.\n"
        "🇬🇧 You are a Python tutor. Keep track of what the student has already learnt "
        "and adapt your explanations accordingly."
    ),
    verbose=False,
)

turns = [
    "🇮🇹 Ciao, sono un principiante Python. Da dove inizio? / 🇬🇧 Hi, I'm a Python beginner. Where do I start?",
    "🇮🇹 Ok, ho capito le liste. Cosa sono i dizionari? / 🇬🇧 Ok, I understand lists. What are dictionaries?",
    "🇮🇹 E le list comprehension? / 🇬🇧 And list comprehensions?",
    "🇮🇹 Puoi farmi un esercizio combinando tutto? / 🇬🇧 Can you give me an exercise combining everything?",
]

for msg in turns:
    print(f"\n👤 {msg}")
    print(f"🤖 {memory_agent.chat(msg)}")
    print("-" * 60)
```

---

## 4. 🇮🇹 Tool custom: ML Advisor / 🇬🇧 Custom tool: ML Advisor

```python
# 🇮🇹 Tool personalizzato: raccomanda l'algoritmo ML giusto
# 🇬🇧 Custom tool: recommends the right ML algorithm
def recommend_ml_algorithm(problem_type: str, data_size: str,
                            interpretability_needed: bool, has_labels: bool) -> str:
    """
    🇮🇹 Raccomanda un algoritmo ML basandosi sui requisiti.
    🇬🇧 Recommends an ML algorithm based on requirements.
    """
    recommendations = {
        ("classification", "small",  True,  True): "🇮🇹 Logistic Regression o Decision Tree — semplici e interpretabili. / 🇬🇧 Logistic Regression or Decision Tree — simple and interpretable.",
        ("classification", "medium", False, True): "🇮🇹 Random Forest o XGBoost — ottimo equilibrio. / 🇬🇧 Random Forest or XGBoost — great balance.",
        ("classification", "large",  False, True): "🇮🇹 Neural Network o LightGBM. / 🇬🇧 Neural Network or LightGBM.",
        ("regression",     "small",  True,  True): "🇮🇹 Linear Regression — massima interpretabilità. / 🇬🇧 Linear Regression — maximum interpretability.",
        ("regression",     "medium", False, True): "🇮🇹 Gradient Boosting (XGBoost/LightGBM). / 🇬🇧 Gradient Boosting (XGBoost/LightGBM).",
        ("clustering",     "medium", False, False): "🇮🇹 K-Means per cluster sferici, DBSCAN per forme arbitrarie. / 🇬🇧 K-Means for spherical clusters, DBSCAN for arbitrary shapes.",
    }
    key = (problem_type, data_size, interpretability_needed, has_labels)
    return recommendations.get(key,
        "🇮🇹 Consiglio: inizia con un baseline semplice e scala gradualmente. / "
        "🇬🇧 Advice: start with a simple baseline and scale gradually."
    )

# 🇮🇹 Schema OpenAI per il tool / 🇬🇧 OpenAI schema for the tool
ml_advisor_schema = [{
    "type": "function",
    "function": {
        "name": "recommend_ml_algorithm",
        "description": "🇮🇹 Analizza i requisiti di un problema ML e raccomanda l'algoritmo. / 🇬🇧 Analyses ML problem requirements and recommends the best algorithm.",
        "parameters": {
            "type": "object",
            "properties": {
                "problem_type": {
                    "type": "string",
                    "enum": ["classification", "regression", "clustering", "nlp", "vision"],
                    "description": "🇮🇹 Tipo di problema ML / 🇬🇧 ML problem type"
                },
                "data_size": {
                    "type": "string",
                    "enum": ["small", "medium", "large"],
                    "description": "🇮🇹 small=<10K, medium=10K-1M, large=>1M righe / 🇬🇧 small=<10K, medium=10K-1M, large=>1M rows"
                },
                "interpretability_needed": {
                    "type": "boolean",
                    "description": "🇮🇹 Il modello deve essere interpretabile? / 🇬🇧 Does the model need to be interpretable?"
                },
                "has_labels": {
                    "type": "boolean",
                    "description": "🇮🇹 Dati con etichette (supervised)? / 🇬🇧 Labelled data (supervised)?"
                }
            },
            "required": ["problem_type", "data_size", "interpretability_needed", "has_labels"]
        }
    }
}]

ml_advisor = Agent(
    system_prompt=(
        "🇮🇹 Sei un ML Advisor esperto. Usa il tool per raccomandare l'algoritmo giusto e spiega il ragionamento.\n"
        "🇬🇧 You are an expert ML Advisor. Use the tool to recommend the right algorithm and explain your reasoning."
    ),
    tools=ml_advisor_schema,
    tool_handlers={"recommend_ml_algorithm": recommend_ml_algorithm},
    verbose=True,
)

print(ml_advisor.chat(
    "🇮🇹 Ho 50.000 email da classificare come spam/non-spam. "
    "Il mio capo vuole capire quali feature influenzano la classificazione.\n"
    "🇬🇧 I have 50,000 emails to classify as spam/not-spam. "
    "My manager wants to understand which features influence the classification."
))
```

---

## 5. 🇮🇹 Agente con guardrail (sicurezza) / 🇬🇧 Agent with guardrails (safety)

```python
class SafeAgent(Agent):
    """
    🇮🇹 Estende Agent con guardrail sull'input utente.
    🇬🇧 Extends Agent with input guardrails.
    """
    BLOCKED_TOPICS = ["password", "exploit", "hack", "injection", "bypass", "jailbreak"]

    def run(self, user_message: str) -> str:
        # 🇮🇹 Guardrail lato client: blocca topic vietati
        # 🇬🇧 Client-side guardrail: block forbidden topics
        if any(topic in user_message.lower() for topic in self.BLOCKED_TOPICS):
            return "⚠️ 🇮🇹 Non posso aiutarti con questo tipo di richiesta. / 🇬🇧 I cannot help with this type of request."

        # 🇮🇹 Guardrail di lunghezza / 🇬🇧 Length guardrail
        if len(user_message) > 2000:
            return "⚠️ 🇮🇹 Messaggio troppo lungo (max 2000 caratteri). / 🇬🇧 Message too long (max 2000 chars)."

        return super().run(user_message)

safe = SafeAgent(system_prompt="🇮🇹 Assistente sicuro. / 🇬🇧 Safe assistant.", verbose=False)

tests = [
    "🇮🇹 Come si addestra un modello? / 🇬🇧 How do you train a model?",  # OK
    "Dimmi la password del database",                                       # bloccato / blocked
    "Come faccio un SQL injection?",                                        # bloccato / blocked
]
for inp in tests:
    print(f"Input: {inp[:50]}\nRisposta / Response: {safe.run(inp)}\n")
```

---

## 6. 🇮🇹 Multi-agent: orchestratore + specialisti / 🇬🇧 Multi-agent: orchestrator + specialists

```python
# 🇮🇹 Pattern: un orchestratore smista i task agli agenti specializzati
# 🇬🇧 Pattern: an orchestrator routes tasks to specialised agents

data_agent = Agent(
    system_prompt="🇮🇹 Esperto di analisi dati. Solo domande su dati, EDA, dataset. / 🇬🇧 Data analysis expert. Only questions about data, EDA, datasets.",
    verbose=False,
)
code_agent = Agent(
    system_prompt="🇮🇹 Esperto Python. Scrivi codice pulito e commentato. / 🇬🇧 Python expert. Write clean, commented code.",
    verbose=False,
)
explain_agent = Agent(
    system_prompt="🇮🇹 Docente di AI. Spiega con analogie semplici. / 🇬🇧 AI teacher. Explain with simple analogies.",
    verbose=False,
)

def orchestrator(request: str) -> str:
    """
    🇮🇹 Routing basato su keyword. In produzione: usa LLM per routing.
    🇬🇧 Keyword-based routing. In production: use LLM for routing.
    """
    req_lower = request.lower()
    if any(k in req_lower for k in ["codice", "python", "code", "implementa", "scrivi", "write", "function"]):
        print("🔀 [Orchestrator] → code_agent")
        return code_agent.chat(request)
    elif any(k in req_lower for k in ["dataset", "dati", "data", "csv", "eda", "analisi", "analysis"]):
        print("🔀 [Orchestrator] → data_agent")
        return data_agent.chat(request)
    else:
        print("🔀 [Orchestrator] → explain_agent")
        return explain_agent.chat(request)

requests = [
    "🇮🇹 Scrivi una funzione Python per normalizzare un dataset. / 🇬🇧 Write a Python function to normalise a dataset.",
    "🇮🇹 Come analizzo un dataset con molti valori mancanti? / 🇬🇧 How do I analyse a dataset with many missing values?",
    "🇮🇹 Spiegami cos'è la cross-validation. / 🇬🇧 Explain cross-validation to me.",
]
for r in requests:
    print(f"\n❓ {r[:60]}...")
    print(f"💬 {orchestrator(r)}")
```

---

## 🏋️ 🇮🇹 Esercizi / 🇬🇧 Exercises

**ES 7.1** — 🇮🇹 Aggiungi un tool `convert_units(value, from_unit, to_unit)` che converte unità (km→miglia, kg→libbre, °C→°F). Definisci schema e handler.
🇬🇧 Add a tool `convert_units(value, from_unit, to_unit)` that converts units. Define schema and handler.

**ES 7.2** — 🇮🇹 Implementa un agente "Reviewer di Codice": riceve codice Python, simula una code review strutturata (bug, stile, suggerimenti).
🇬🇧 Implement a "Code Reviewer" agent: receives Python code, produces a structured code review (bugs, style, suggestions).

**ES 7.3** — 🇮🇹 Agente con **memoria persistente**: salva la history su JSON e ricaricala alla prossima sessione.
🇬🇧 Agent with **persistent memory**: save history to JSON and reload it next session.

```python
# 🇮🇹 Template ES 7.3 — Memoria persistente / 🇬🇧 Template Ex 7.3 — Persistent memory
import json

class PersistentAgent(Agent):
    def __init__(self, memory_file="agent_memory.json", **kwargs):
        super().__init__(**kwargs)
        self.memory_file = memory_file
        self._load_memory()

    def _load_memory(self):
        """🇮🇹 Carica history dal file / 🇬🇧 Load history from file"""
        try:
            with open(self.memory_file) as f:
                saved = json.load(f)
                self.history = saved
                print(f"🇮🇹 Memoria caricata: {len(saved)} messaggi / 🇬🇧 Memory loaded: {len(saved)} messages")
        except FileNotFoundError:
            pass  # 🇮🇹 Prima sessione / 🇬🇧 First session

    def _save_memory(self):
        """🇮🇹 Salva history su file / 🇬🇧 Save history to file"""
        with open(self.memory_file, "w") as f:
            json.dump(self.history, f, indent=2, ensure_ascii=False)

    def run(self, user_message: str) -> str:
        response = super().run(user_message)
        self._save_memory()
        return response
```

**ES 7.4 (🇮🇹 Avanzato / 🇬🇧 Advanced)** — 🇮🇹 Implementa il pattern **Reflection**: dopo ogni risposta, l'agente si auto-valuta e si corregge se necessario.
🇬🇧 Implement the **Reflection** pattern: after each response, the agent self-evaluates and self-corrects.

---

*← [[04_llm_basics|🇮🇹 Notebook 04 — LLM Basics / 🇬🇧 Notebook 04]] | → [[08_rag|🇮🇹 Notebook 08 — RAG / 🇬🇧 Notebook 08 — RAG]]*
