"""
agent.py — Agente AI con ReAct loop / AI Agent with ReAct loop
================================================================
Agente vendor-agnostic che usa l'OpenAI SDK per function calling.
Vendor-agnostic agent using the OpenAI SDK for function calling.

Uso / Usage:
    from src.agent import Agent
    from src.tools import get_tools, get_tool_handlers

    agent = Agent(
        system_prompt="Sei un assistente. / You are an assistant.",
        tools=get_tools(),
        tool_handlers=get_tool_handlers(),
        verbose=True,
    )
    print(agent.run("Che ore sono? / What time is it?"))
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Aggiungi root del repo al path / Add repo root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import get_client, get_model


class Agent:
    """
    Agente AI con ReAct loop e supporto tool (function calling).
    AI Agent with ReAct loop and tool support (function calling).

    Il loop ReAct / The ReAct loop:
        1. L'utente invia un messaggio / User sends a message
        2. LLM ragiona e decide se usare un tool / LLM reasons and decides whether to use a tool
        3. Se SI': esegui tool, aggiungi risultato, torna a 2 / If YES: execute tool, add result, go to 2
        4. Se NO: restituisci la risposta finale / If NO: return the final answer
    """

    MAX_ITERATIONS = 10  # Limite di sicurezza / Safety limit

    def __init__(
        self,
        system_prompt: str = "You are a helpful AI assistant.",
        tools: list[dict] | None = None,
        tool_handlers: dict[str, callable] | None = None,
        verbose: bool = False,
    ):
        self.client = get_client()
        self.model = get_model()
        self.system_prompt = system_prompt
        self.tools = tools
        self.tool_handlers = tool_handlers or {}
        self.verbose = verbose
        self.history: list[dict] = [
            {"role": "system", "content": self.system_prompt}
        ]

    def chat(self, user_message: str) -> str:
        """
        Singolo turno di conversazione (senza loop tool).
        Single conversation turn (no tool loop).
        Mantiene la history tra chiamate / Maintains history between calls.
        """
        self.history.append({"role": "user", "content": user_message})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=self.history,
            temperature=0.7,
        )

        answer = response.choices[0].message.content or ""
        self.history.append({"role": "assistant", "content": answer})
        return answer

    def run(self, user_message: str) -> str:
        """
        ReAct loop completo con tool calling.
        Full ReAct loop with tool calling.

        Il modello puo' chiamare tool multipli in sequenza prima di dare
        la risposta finale. / The model can call multiple tools in sequence
        before giving the final answer.
        """
        self.history.append({"role": "user", "content": user_message})

        for iteration in range(self.MAX_ITERATIONS):
            # Prepara kwargs per la chiamata / Prepare kwargs for the call
            kwargs = {
                "model": self.model,
                "messages": self.history,
                "temperature": 0.7,
            }
            if self.tools:
                kwargs["tools"] = self.tools
                kwargs["tool_choice"] = "auto"

            response = self.client.chat.completions.create(**kwargs)
            message = response.choices[0].message

            # Se non ci sono tool call -> risposta finale
            # If no tool calls -> final answer
            if not message.tool_calls:
                answer = message.content or ""
                self.history.append({"role": "assistant", "content": answer})
                return answer

            # Aggiungi il messaggio dell'assistente con i tool call
            # Add the assistant message with tool calls
            self.history.append(message.model_dump())

            # Esegui ogni tool call / Execute each tool call
            for tool_call in message.tool_calls:
                fn_name = tool_call.function.name
                fn_args_str = tool_call.function.arguments

                if self.verbose:
                    print(f"  [Tool] {fn_name}({fn_args_str})", flush=True)

                # Cerca l'handler / Look up the handler
                handler = self.tool_handlers.get(fn_name)
                if handler is None:
                    result = f"Errore: tool '{fn_name}' non trovato. / Error: tool '{fn_name}' not found."
                else:
                    try:
                        fn_args = json.loads(fn_args_str)
                        result = str(handler(**fn_args))
                    except Exception as e:
                        result = f"Errore nell'esecuzione del tool / Tool execution error: {e}"

                if self.verbose:
                    print(f"  [Result] {result[:200]}", flush=True)

                # Aggiungi il risultato del tool alla history
                # Add the tool result to history
                self.history.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                })

        return "Limite di iterazioni raggiunto. / Iteration limit reached."

    def reset(self):
        """Resetta la history mantenendo il system prompt.
        Reset history keeping the system prompt."""
        self.history = [{"role": "system", "content": self.system_prompt}]
