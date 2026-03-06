#!/usr/bin/env python3
"""
check_setup.py — Verifica ambiente per la masterclass / Environment check for the masterclass
==============================================================================================
Esegui con / Run with:  python scripts/check_setup.py
"""

import sys
import os

# Aggiungi root del repo al path / Add repo root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

DIVIDER = "=" * 58


def check(label: str, fn):
    """Esegui un check e stampa il risultato. / Run a check and print the result."""
    try:
        detail = fn()
        detail_str = f" — {detail}" if detail else ""
        print(f"  [OK] {label}{detail_str}")
        return True
    except Exception as e:
        print(f"  [FAIL] {label} — {e}")
        return False


def main():
    print(f"\n{DIVIDER}")
    print("  AI Masterclass ADSUM — Setup Check")
    print(DIVIDER)

    results = []

    # Python version
    results.append(check(
        "Python version",
        lambda: f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    ))

    if sys.version_info < (3, 10):
        print("  [WARN] Python 3.10+ consigliato / recommended")

    # Core packages
    def check_import(module_name, display_name=None):
        def _check():
            mod = __import__(module_name)
            version = getattr(mod, "__version__", getattr(mod, "VERSION", "ok"))
            return str(version)
        return check(display_name or module_name, _check)

    results.append(check_import("openai", "OpenAI SDK"))
    results.append(check_import("sklearn", "scikit-learn"))
    results.append(check_import("pandas", "pandas"))
    results.append(check_import("numpy", "numpy"))
    results.append(check_import("matplotlib", "matplotlib"))
    results.append(check_import("streamlit", "Streamlit"))
    results.append(check_import("chromadb", "ChromaDB"))
    results.append(check_import("pydantic", "Pydantic"))

    # Optional packages
    print()
    print("  --- Opzionali / Optional ---")
    check_import("sentence_transformers", "sentence-transformers (local RAG)")
    check_import("torch", "PyTorch (neural networks)")

    # Config
    print()
    print("  --- Configurazione / Configuration ---")

    def check_config():
        from config import settings, describe_config
        return f"provider={settings.provider}"

    results.append(check("Config loaded", check_config))

    # LLM connection test
    def check_llm():
        from config import get_client, get_model
        client = get_client()
        model = get_model()
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Say hello"}],
            max_tokens=5,
        )
        reply = resp.choices[0].message.content or ""
        return f'"{reply.strip()[:30]}"'

    results.append(check("LLM responds", check_llm))

    # Source modules
    print()
    print("  --- Moduli sorgente / Source modules ---")

    def check_tools():
        from src.tools import get_tools, get_tool_handlers
        tools = get_tools()
        return f"{len(tools)} tools available"

    def check_agent():
        from src.agent import Agent
        return "Agent class OK"

    def check_rag():
        from src.rag_pipeline import RAGPipeline
        return "RAGPipeline class OK"

    results.append(check("src.tools", check_tools))
    results.append(check("src.agent", check_agent))
    results.append(check("src.rag_pipeline", check_rag))

    # Summary
    passed = sum(results)
    total = len(results)
    print(f"\n{DIVIDER}")
    if passed == total:
        print("  All checks passed! You're ready for the masterclass.")
    else:
        print(f"  {passed}/{total} checks passed. Fix the failures above.")
        print("  Hint: assicurati che il venv sia attivo e le dipendenze installate.")
        print("  Hint: make sure the venv is active and dependencies are installed.")
    print(f"{DIVIDER}\n")

    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
