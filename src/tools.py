"""
tools.py — Tool per agenti AI / Tools for AI agents
=====================================================
Ogni tool ha: una funzione Python + uno schema OpenAI.
Each tool has: a Python function + an OpenAI schema.

Uso / Usage:
    from src.tools import get_tools, get_tool_handlers
    tools = get_tools()             # lista di schema OpenAI / list of OpenAI schemas
    handlers = get_tool_handlers()  # dict nome -> funzione / dict name -> function
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime
from pathlib import Path


# ------------------------------------------------------------------
# Tool implementations
# ------------------------------------------------------------------

def calculator(expression: str) -> str:
    """Valuta un'espressione matematica Python. / Evaluates a Python math expression.

    Nota didattica / Teaching note:
        Usa eval() con builtins disabilitati e solo funzioni math.
        In produzione, usare una libreria di parsing sicura (es. sympy).
        Uses eval() with disabled builtins and math-only functions.
        In production, use a safe parsing library (e.g. sympy).
    """
    allowed_names = {
        k: v for k, v in math.__dict__.items() if not k.startswith("_")
    }
    allowed_names.update({"abs": abs, "round": round, "min": min, "max": max})
    try:
        # NOTA: eval sandboxato — solo per scopo didattico
        # NOTE: sandboxed eval — for educational purposes only
        result = eval(expression, {"__builtins__": {}}, allowed_names)  # noqa: S307
        return str(result)
    except Exception as e:
        return f"Errore / Error: {e}"


def get_weather(city: str) -> str:
    """Meteo simulato (nessuna API esterna). / Simulated weather (no external API)."""
    import random
    conditions = ["soleggiato / sunny", "nuvoloso / cloudy", "pioggia / rainy",
                  "parzialmente nuvoloso / partly cloudy", "temporale / thunderstorm"]
    temp = random.randint(5, 35)
    cond = random.choice(conditions)
    return f"{city}: {temp}\u00b0C, {cond}"


def search_wikipedia(query: str) -> str:
    """Cerca su Wikipedia (simulato). / Search Wikipedia (simulated)."""
    knowledge = {
        "backpropagation": (
            "La backpropagation e' stata formalizzata da Rumelhart, Hinton e Williams nel 1986, "
            "anche se idee simili esistevano prima. E' l'algoritmo principale per addestrare reti neurali. / "
            "Backpropagation was formalised by Rumelhart, Hinton and Williams in 1986. "
            "It is the main algorithm for training neural networks."
        ),
        "transformer": (
            "Il Transformer e' un'architettura introdotta nel 2017 nel paper 'Attention Is All You Need' "
            "di Vaswani et al. Usa il meccanismo di self-attention al posto della ricorrenza. / "
            "The Transformer architecture was introduced in 2017 in 'Attention Is All You Need' by Vaswani et al."
        ),
        "machine learning": (
            "Il Machine Learning e' una branca dell'AI che permette ai computer di apprendere dai dati. "
            "I tipi principali: supervised, unsupervised, reinforcement learning. / "
            "Machine Learning is a branch of AI that allows computers to learn from data."
        ),
        "gradient descent": (
            "Il Gradient Descent e' un algoritmo di ottimizzazione iterativo che minimizza una funzione "
            "muovendosi nella direzione del gradiente negativo. Varianti: SGD, Adam, RMSprop. / "
            "Gradient Descent is an iterative optimisation algorithm that minimises a function "
            "by moving in the direction of the negative gradient."
        ),
    }
    query_lower = query.lower()
    for key, value in knowledge.items():
        if key in query_lower:
            return value
    return (
        f"Nessun risultato trovato per '{query}'. Prova con termini diversi. / "
        f"No results found for '{query}'. Try different terms."
    )


def get_current_time() -> str:
    """Restituisce data e ora corrente. / Returns current date and time."""
    now = datetime.now()
    return now.strftime("%Y-%m-%d %H:%M:%S (%A)")


def save_note(title: str, content: str) -> str:
    """Salva una nota su file. / Saves a note to file."""
    notes_dir = Path(__file__).resolve().parent.parent / "notes"
    notes_dir.mkdir(exist_ok=True)
    safe_title = "".join(c if c.isalnum() or c in "-_ " else "" for c in title).strip()
    file_path = notes_dir / f"{safe_title}.md"
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(f"# {title}\n\n{content}\n")
    return f"Nota salvata in / Note saved to: {file_path}"


# ------------------------------------------------------------------
# OpenAI tool schemas
# ------------------------------------------------------------------

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Valuta espressioni matematiche Python (es. 2**10, sqrt(144), sin(pi/4)). / Evaluates Python math expressions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Espressione matematica Python / Python math expression"
                    }
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Ottieni il meteo corrente per una citta'. / Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "Nome della citta' / City name"
                    }
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_wikipedia",
            "description": "Cerca informazioni su Wikipedia. / Search for information on Wikipedia.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Termine di ricerca / Search term"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Ottieni data e ora corrente. / Get current date and time.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "save_note",
            "description": "Salva una nota su file con titolo e contenuto. / Save a note to file with title and content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Titolo della nota / Note title"
                    },
                    "content": {
                        "type": "string",
                        "description": "Contenuto della nota / Note content"
                    }
                },
                "required": ["title", "content"]
            }
        }
    },
]

TOOL_HANDLERS: dict[str, callable] = {
    "calculator": calculator,
    "get_weather": get_weather,
    "search_wikipedia": search_wikipedia,
    "get_current_time": get_current_time,
    "save_note": save_note,
}


def get_tools() -> list[dict]:
    """Restituisce la lista degli schema OpenAI per tutti i tool.
    Returns the list of OpenAI schemas for all tools."""
    return TOOL_SCHEMAS


def get_tool_handlers() -> dict[str, callable]:
    """Restituisce il dizionario nome -> funzione per tutti i tool.
    Returns the name -> function dictionary for all tools."""
    return TOOL_HANDLERS
