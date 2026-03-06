# 📓 Notebook 09 — Voice & Realtime API
## 🇮🇹 Voce, STT, TTS e API Realtime / 🇬🇧 Voice, STT, TTS and Realtime API
**Azure OpenAI · GPT-4o Realtime · Whisper STT · TTS**

> 🇮🇹 Questo notebook usa funzionalità vocali dell'**Azure OpenAI endpoint del docente**. Fallback: Whisper locale (no API key) + pyttsx3 per TTS.
> 🇬🇧 This notebook uses voice features of the **instructor's Azure OpenAI endpoint**. Fallback: local Whisper (no API key) + pyttsx3 for TTS.

---

## 🇮🇹 Prerequisiti / 🇬🇧 Prerequisites

```bash
# 🇮🇹 Dipendenze audio / 🇬🇧 Audio dependencies
pip install pyaudio pydub websockets pyttsx3

# macOS
brew install portaudio

# Linux
# sudo apt-get install portaudio19-dev python3-pyaudio

# 🇮🇹 Verifica / 🇬🇧 Verify
python -c "import pyaudio; print('✅ pyaudio OK')"
```

---

## Setup

```python
# ── 🇮🇹 Import e verifica backend / 🇬🇧 Import and backend check ─────────────
import sys
sys.path.insert(0, '..')

from config import get_client, get_model, settings, describe_config

has_azure = settings.provider == "azure"
print(f"🇮🇹 Backend / 🇬🇧 Backend: {describe_config()}")
print(f"🇮🇹 Realtime API disponibile / 🇬🇧 Realtime API available: "
      f"{'✅ SÌ / YES (Azure)' if has_azure else '❌ NO — usa fallback locale / use local fallback'}")
```

---

## 1. 🇮🇹 Text-to-Speech (TTS) / 🇬🇧 Text-to-Speech (TTS)

```python
from pathlib import Path

def text_to_speech_azure(text: str, voice: str = "nova", output_file: str = "output.mp3") -> Path:
    """
    🇮🇹 Genera audio da testo usando Azure OpenAI TTS.
    🇬🇧 Generate audio from text using Azure OpenAI TTS.

    🇮🇹 Voci disponibili / 🇬🇧 Available voices: alloy, echo, fable, onyx, nova, shimmer
    """
    client = get_client()
    speech_file_path = Path(output_file)
    response = client.audio.speech.create(
        model=settings.azure_tts_deployment,  # "tts"
        voice=voice,
        input=text,
        response_format="mp3",
    )
    response.stream_to_file(speech_file_path)
    print(f"✅ 🇮🇹 Audio salvato / 🇬🇧 Audio saved: {speech_file_path}")
    return speech_file_path


def text_to_speech_local(text: str, output_file: str = "output.wav"):
    """
    🇮🇹 Fallback: TTS locale con pyttsx3 (nessun API key necessario).
    🇬🇧 Fallback: local TTS with pyttsx3 (no API key required).
    """
    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.setProperty('rate', 150)   # 🇮🇹 velocità / 🇬🇧 speed
        engine.setProperty('volume', 1.0) # 🇮🇹 volume / 🇬🇧 volume
        engine.save_to_file(text, output_file)
        engine.runAndWait()
        print(f"✅ 🇮🇹 Audio locale salvato / 🇬🇧 Local audio saved: {output_file}")
    except ImportError:
        print("⚠️ pyttsx3 non installato / not installed: pip install pyttsx3")


# 🇮🇹 Test TTS / 🇬🇧 TTS test
test_text = (
    "🇮🇹 Benvenuti alla masterclass AI! Oggi costruiremo agenti intelligenti. / "
    "🇬🇧 Welcome to the AI masterclass! Today we will build intelligent agents."
)
if has_azure:
    text_to_speech_azure(test_text, voice="nova")
else:
    text_to_speech_local(test_text)
```

---

## 2. 🇮🇹 Speech-to-Text (STT) con Whisper / 🇬🇧 Speech-to-Text (STT) with Whisper

```python
def speech_to_text_azure(audio_file: str) -> str:
    """
    🇮🇹 Trascrive audio con Whisper via Azure OpenAI.
    🇬🇧 Transcribes audio with Whisper via Azure OpenAI.
    """
    client = get_client()
    with open(audio_file, "rb") as f:
        transcript = client.audio.transcriptions.create(
            model=settings.azure_stt_deployment,  # "whisper"
            file=f,
            language="it",  # 🇮🇹 forza italiano / 🇬🇧 force Italian; remove for auto-detect
        )
    return transcript.text


def speech_to_text_local(audio_file: str) -> str:
    """
    🇮🇹 Fallback: Whisper locale (openai-whisper package, nessun API key).
    🇬🇧 Fallback: local Whisper (openai-whisper package, no API key).
    """
    try:
        import whisper  # pip install openai-whisper
        model = whisper.load_model("base")  # 🇮🇹 "base" è il modello più leggero / 🇬🇧 "base" is the lightest model
        result = model.transcribe(audio_file, language="it")
        return result["text"]
    except ImportError:
        return "⚠️ 🇮🇹 openai-whisper non installato / 🇬🇧 openai-whisper not installed: pip install openai-whisper"


# 🇮🇹 Test: genera audio con TTS e poi trascrivilo
# 🇬🇧 Test: generate audio with TTS then transcribe it
if has_azure:
    audio_path = str(text_to_speech_azure(
        "🇮🇹 Ciao, mi chiamo Alessandro. / 🇬🇧 Hello, my name is Alessandro.",
        output_file="test_stt.mp3"
    ))
    transcript = speech_to_text_azure(audio_path)
    print(f"🇮🇹 Trascritto / 🇬🇧 Transcribed: '{transcript}'")
```

---

## 3. 🇮🇹 Registrazione dal microfono / 🇬🇧 Microphone recording

```python
import wave

def record_audio(duration_sec: int = 5, output_file: str = "mic_recording.wav") -> str:
    """
    🇮🇹 Registra dal microfono per N secondi.
    🇬🇧 Record from microphone for N seconds.
    """
    import pyaudio

    # 🇮🇹 Parametri audio / 🇬🇧 Audio parameters
    CHUNK    = 1024
    FORMAT   = pyaudio.paInt16
    CHANNELS = 1
    RATE     = 16000  # 🇮🇹 Hz ottimale per Whisper / 🇬🇧 Optimal Hz for Whisper

    p = pyaudio.PyAudio()
    stream = p.open(format=FORMAT, channels=CHANNELS, rate=RATE,
                    input=True, frames_per_buffer=CHUNK)

    print(f"🎤 🇮🇹 Registrazione in corso ({duration_sec}s)... Parla! / "
          f"🇬🇧 Recording ({duration_sec}s)... Speak now!")
    frames = []
    for _ in range(0, int(RATE / CHUNK * duration_sec)):
        data = stream.read(CHUNK)
        frames.append(data)

    stream.stop_stream()
    stream.close()
    p.terminate()

    with wave.open(output_file, 'wb') as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(p.get_sample_size(FORMAT))
        wf.setframerate(RATE)
        wf.writeframes(b''.join(frames))

    print(f"✅ 🇮🇹 Registrato in / 🇬🇧 Recorded to: {output_file}")
    return output_file


def voice_pipeline(duration_sec: int = 5):
    """
    🇮🇹 Pipeline voce completa: microfono → STT → LLM → TTS → altoparlante
    🇬🇧 Full voice pipeline: microphone → STT → LLM → TTS → speaker
    """
    client = get_client()
    model  = get_model()

    # 🇮🇹 1. Registra / 🇬🇧 1. Record
    audio_file = record_audio(duration_sec)

    # 🇮🇹 2. Trascrivi / 🇬🇧 2. Transcribe
    stt_fn = speech_to_text_azure if has_azure else speech_to_text_local
    transcript = stt_fn(audio_file)
    print(f"\n📝 🇮🇹 Hai detto / 🇬🇧 You said: {transcript}")

    # 🇮🇹 3. LLM risponde / 🇬🇧 3. LLM responds
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content":
                "🇮🇹 Sei un assistente vocale conciso. Max 2 frasi brevi. Rispondi in italiano.\n"
                "🇬🇧 You are a concise voice assistant. Max 2 short sentences."
            },
            {"role": "user", "content": transcript},
        ],
    )
    answer = response.choices[0].message.content
    print(f"🤖 🇮🇹 LLM risponde / 🇬🇧 LLM answers: {answer}")

    # 🇮🇹 4. Riproduci risposta audio / 🇬🇧 4. Play audio response
    import os
    if has_azure:
        tts_file = str(text_to_speech_azure(answer, output_file="response.mp3"))
        os.system(f"afplay {tts_file}")    # macOS
        # os.system(f"mpg123 {tts_file}") # Linux
    else:
        text_to_speech_local(answer)


# 🇮🇹 Decommmenta per usare il microfono / 🇬🇧 Uncomment to use the microphone
# voice_pipeline(duration_sec=5)
```

---

## 4. 🇮🇹 Realtime API (WebSocket) / 🇬🇧 Realtime API (WebSocket)

```python
# 🇮🇹 La Realtime API permette conversazione audio bidirezionale in tempo reale.
# 🇬🇧 The Realtime API enables real-time bidirectional audio conversation.
#
# 🇮🇹 Vantaggi vs pipeline tradizionale / 🇬🇧 Advantages vs traditional pipeline:
#   - Latenza ~500ms vs ~2-3s / Latency ~500ms vs ~2-3s
#   - Audio streaming bidirezionale / Bidirectional audio streaming
#   - VAD (Voice Activity Detection) server-side
#   - Interruzioni naturali / Natural interruptions

import asyncio
import json
import base64
import websockets

REALTIME_ENDPOINT = (
    f"{settings.azure_endpoint.rstrip('/')}/openai/realtime"
    f"?api-version={settings.azure_api_version}"
    f"&deployment={settings.azure_realtime_deployment}"
) if has_azure else None


async def realtime_session():
    """
    🇮🇹 Sessione Realtime API minimalista con testo (senza microfono).
    🇬🇧 Minimal Realtime API session with text (no microphone).
    """
    if not has_azure:
        print("⚠️ 🇮🇹 Realtime API richiede Azure OpenAI. Configura LLM_PROVIDER=azure nel .env.\n"
              "🇬🇧 Realtime API requires Azure OpenAI. Set LLM_PROVIDER=azure in .env.")
        return

    headers = {
        "api-key": settings.azure_api_key,
        "OpenAI-Beta": "realtime=v1",
    }

    async with websockets.connect(REALTIME_ENDPOINT, additional_headers=headers) as ws:
        print("✅ 🇮🇹 Connesso alla Realtime API / 🇬🇧 Connected to Realtime API")

        # 🇮🇹 Configura sessione / 🇬🇧 Configure session
        session_config = {
            "type": "session.update",
            "session": {
                "modalities": ["text", "audio"],
                "instructions": (
                    "🇮🇹 Sei un assistente AI. Rispondi in italiano, in modo conciso.\n"
                    "🇬🇧 You are an AI assistant. Respond concisely."
                ),
                "voice": "nova",
                "input_audio_format": "pcm16",
                "output_audio_format": "pcm16",
                "turn_detection": {
                    "type": "server_vad",
                    "threshold": 0.5,
                    "silence_duration_ms": 800,  # 🇮🇹 ms di silenzio prima di chiudere il turno / 🇬🇧 ms of silence before closing turn
                },
            }
        }
        await ws.send(json.dumps(session_config))
        ack = json.loads(await ws.recv())
        print(f"🇮🇹 Sessione configurata / 🇬🇧 Session configured: {ack.get('type')}")

        # 🇮🇹 Invia messaggio di testo (in produzione: audio PCM16)
        # 🇬🇧 Send text message (in production: PCM16 audio)
        message = {
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [{
                    "type": "input_text",
                    "text": "🇮🇹 Spiegami cos'è un agente AI in 2 frasi. / 🇬🇧 Explain what an AI agent is in 2 sentences."
                }]
            }
        }
        await ws.send(json.dumps(message))
        await ws.send(json.dumps({"type": "response.create"}))

        # 🇮🇹 Leggi risposta in streaming / 🇬🇧 Read streaming response
        print("\n🤖 🇮🇹 Risposta Realtime / 🇬🇧 Realtime Response:\n")
        async for raw_msg in ws:
            event = json.loads(raw_msg)
            event_type = event.get("type", "")

            if event_type == "response.text.delta":
                print(event.get("delta", ""), end="", flush=True)

            elif event_type == "response.audio.delta":
                # 🇮🇹 In produzione: decodifica base64 e riproduci in real-time
                # 🇬🇧 In production: decode base64 and play in real-time
                audio_b64 = event.get("delta", "")
                audio_bytes = base64.b64decode(audio_b64)
                # 🇮🇹 Qui: invia a PyAudio output stream / 🇬🇧 Here: send to PyAudio output stream
                pass

            elif event_type == "response.done":
                print("\n\n✅ 🇮🇹 Risposta completata / 🇬🇧 Response completed")
                break

            elif event_type == "error":
                print(f"\n❌ 🇮🇹 Errore / 🇬🇧 Error: {event}")
                break


if has_azure:
    asyncio.run(realtime_session())
else:
    print("🇮🇹 Configura LLM_PROVIDER=azure per la Realtime API.\n"
          "🇬🇧 Set LLM_PROVIDER=azure for the Realtime API.")
```

---

## 5. 🇮🇹 Voice Agent Completo / 🇬🇧 Complete Voice Agent

```python
# 🇮🇹 Combina tutto: microfono → STT → Agent con tool → TTS → altoparlante
# 🇬🇧 Combine everything: microphone → STT → Agent with tools → TTS → speaker
import os
from src.agent import Agent
from src.tools import get_tools, get_tool_handlers

voice_agent = Agent(
    system_prompt=(
        "🇮🇹 Sei un assistente vocale AI. Le tue risposte saranno convertite in audio, quindi:\n"
        "- Sii CONCISO (max 2-3 frasi)\n"
        "- Evita liste, bullet points, markdown\n"
        "- Parla in modo naturale come in una conversazione\n"
        "- Rispondi in italiano\n"
        "🇬🇧 You are an AI voice assistant. Your responses will be converted to audio, so:\n"
        "- Be CONCISE (max 2-3 sentences)\n"
        "- Avoid lists, bullet points, markdown\n"
        "- Speak naturally as in a conversation"
    ),
    tools=get_tools(),
    tool_handlers=get_tool_handlers(),
    verbose=False,
)

def voice_agent_loop(max_turns: int = 5, use_microphone: bool = False):
    """
    🇮🇹 Loop conversazionale vocale.
    🇬🇧 Voice conversational loop.
    """
    print("🎤 🇮🇹 Voice Agent attivo. (Ctrl+C per uscire)\n"
          "🇬🇧 Voice Agent active. (Ctrl+C to exit)\n")

    for turn in range(max_turns):
        try:
            if use_microphone and has_azure:
                # 🇮🇹 Input vocale reale / 🇬🇧 Real voice input
                audio_file = record_audio(duration_sec=5)
                user_input = speech_to_text_azure(audio_file)
                print(f"\n👤 🇮🇹 Hai detto / 🇬🇧 You said: {user_input}")
            else:
                # 🇮🇹 Input testuale (per test senza microfono)
                # 🇬🇧 Text input (for testing without microphone)
                user_input = input(f"\n[Turn {turn+1}] 🇮🇹 Tu / 🇬🇧 You: ").strip()

            if not user_input or user_input.lower() in ("exit", "quit", "esci", "uscita"):
                print("👋 🇮🇹 Ciao! / 🇬🇧 Goodbye!")
                break

            # 🇮🇹 Agent risponde / 🇬🇧 Agent responds
            response = voice_agent.run(user_input)
            print(f"\n🤖 {response}")

            # 🇮🇹 Converti in audio / 🇬🇧 Convert to audio
            if has_azure:
                tts_path = text_to_speech_azure(response, output_file=f"turn_{turn}.mp3")
                os.system(f"afplay {tts_path}")    # macOS
                # os.system(f"mpg123 {tts_path}") # Linux
            else:
                text_to_speech_local(response)

        except KeyboardInterrupt:
            print("\n👋 🇮🇹 Uscita. / 🇬🇧 Exiting.")
            break


voice_agent_loop(max_turns=5, use_microphone=False)
```

---

## 🏋️ 🇮🇹 Esercizi / 🇬🇧 Exercises

**ES 9.1** — 🇮🇹 Modifica `text_to_speech_azure` per supportare diverse velocità (`speed` parameter, 0.5-2.0). Confronta `speed=0.8` vs `speed=1.3` per un assistente educativo.
🇬🇧 Modify `text_to_speech_azure` to support different speeds (`speed` parameter, 0.5-2.0). Compare `speed=0.8` vs `speed=1.3` for an educational assistant.

**ES 9.2** — 🇮🇹 Costruisci un **Language Learning Assistant** vocale: l'utente parla in italiano, l'agente corregge gli errori grammaticali e risponde insegnando la forma corretta.
🇬🇧 Build a **Language Learning Assistant**: the user speaks in Italian, the agent corrects grammatical errors and responds teaching the correct form.

**ES 9.3** — 🇮🇹 Implementa la Realtime API con audio bidirezionale completo: input PCM16 da PyAudio → WebSocket → output PCM16 → PyAudio player.
🇬🇧 Implement the Realtime API with full bidirectional audio: PCM16 input from PyAudio → WebSocket → PCM16 output → PyAudio player.

**ES 9.4 (🇮🇹 Avanzato / 🇬🇧 Advanced)** — 🇮🇹 Costruisci un **Meeting Assistant**: registra una riunione (o simula), trascrive con Whisper, poi usa un agente per: riassumere, estrarre action items, salvare note strutturate.
🇬🇧 Build a **Meeting Assistant**: record a meeting (or simulate one), transcribe with Whisper, then use an agent to: summarise, extract action items, save structured notes.

---

*← [[08_rag|🇮🇹 Notebook 08 — RAG / 🇬🇧 Notebook 08 — RAG]] | 🎉 🇮🇹 Fine dei notebook / 🇬🇧 End of notebooks*
