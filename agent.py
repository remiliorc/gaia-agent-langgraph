"""
GAIA (level 1) agent built with LangGraph + any OpenAI-compatible LLM (default: Ollama).
Hugging Face Agents Course - Unit 4 final assignment.

Graph:  START -> agent --(tool calls?)--> tools -> agent ... -> finalize -> END
"""
import io
import os
import re
import subprocess
import sys
import tempfile
import mimetypes
import base64

import pandas as pd
import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from openai import OpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition

API_URL = "https://agents-course-unit4-scoring.hf.space"
# Any OpenAI-compatible endpoint. Default: local Ollama (cloud models served through it).
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://127.0.0.1:11434/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "ollama")
MODEL = os.getenv("LLM_MODEL", "gpt-oss:120b-cloud")
VISION_MODEL = os.getenv("VISION_MODEL", "gemma4:cloud")
WHISPER_SIZE = os.getenv("WHISPER_SIZE", "small")
MAX_CHARS = 12000  # cap on tool output fed back to the model

_client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY, timeout=180)
_file_cache: dict[str, tuple[bytes, str]] = {}


# ----------------------------------------------------------------- helpers
def _clip(text: str, n: int = MAX_CHARS) -> str:
    return text if len(text) <= n else text[:n] + f"\n...[truncated {len(text) - n} chars]"


def _get_task_file(task_id: str) -> tuple[bytes, str]:
    """Download (and cache) the file attached to a GAIA task."""
    if task_id in _file_cache:
        return _file_cache[task_id]
    r = requests.get(f"{API_URL}/files/{task_id}", timeout=60)
    r.raise_for_status()
    name = ""
    cd = r.headers.get("content-disposition", "")
    m = re.search(r'filename="?([^";]+)"?', cd)
    if m:
        name = m.group(1)
    _file_cache[task_id] = (r.content, name)
    return _file_cache[task_id]


def _ask_vision(data: bytes, mime: str, prompt: str) -> str:
    """Send an image to the vision model (OpenAI-compatible chat with an image_url data URI)."""
    url = f"data:{mime};base64,{base64.b64encode(data).decode()}"
    resp = _client.chat.completions.create(
        model=VISION_MODEL,
        messages=[{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": url}},
        ]}],
    )
    return resp.choices[0].message.content or ""


_whisper = None


def _transcribe(data: bytes, suffix: str) -> str:
    """Local speech-to-text with faster-whisper (model downloaded on first use)."""
    global _whisper
    from faster_whisper import WhisperModel
    if _whisper is None:
        _whisper = WhisperModel(WHISPER_SIZE, device="cpu", compute_type="int8")
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(data)
        path = f.name
    try:
        segments, _ = _whisper.transcribe(path)
        return " ".join(seg.text.strip() for seg in segments)
    finally:
        os.unlink(path)


# ------------------------------------------------------------------- tools
@tool
def web_search(query: str) -> str:
    """Search the web (DuckDuckGo). Returns titles, URLs and snippets. Use fetch_url to read a result."""
    try:
        results = DDGS(timeout=20).text(query, max_results=6)
    except Exception as e:
        return f"search error: {e}"
    return "\n\n".join(f"{r.get('title')}\n{r.get('href')}\n{r.get('body')}" for r in results) or "no results"


@tool
def fetch_url(url: str) -> str:
    """Download a web page (e.g. a Wikipedia article) and return its readable text, tables included."""
    try:
        r = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0 (GAIA agent)"})
        r.raise_for_status()
    except Exception as e:
        return f"fetch error: {e}"
    soup = BeautifulSoup(r.text, "html.parser")
    for t in soup(["script", "style", "nav", "footer", "header"]):
        t.decompose()
    text = re.sub(r"\n{3,}", "\n\n", soup.get_text("\n"))
    return _clip(text)


@tool
def python_exec(code: str) -> str:
    """Run Python code and return stdout/stderr. Use print() for the values you need. Good for math, dates, counting, parsing."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
        path = f.name
    try:
        out = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=60)
        return _clip((out.stdout + ("\nSTDERR:\n" + out.stderr if out.stderr else "")).strip() or "(no output)")
    except subprocess.TimeoutExpired:
        return "error: timeout (60 s)"
    finally:
        os.unlink(path)


@tool
def read_task_file(task_id: str) -> str:
    """Read the file attached to the current task (Excel, CSV, Python, text, JSON, PDF).
    For images, audio or video use analyze_task_media instead."""
    try:
        data, name = _get_task_file(task_id)
    except Exception as e:
        return f"file error: {e}"
    ext = os.path.splitext(name)[1].lower()
    try:
        if ext in (".xlsx", ".xls"):
            sheets = pd.read_excel(io.BytesIO(data), sheet_name=None)
            return _clip("\n\n".join(f"## sheet {k}\n{v.to_csv(index=False)}" for k, v in sheets.items()))
        if ext == ".csv":
            return _clip(pd.read_csv(io.BytesIO(data)).to_csv(index=False))
        if ext == ".pdf":
            from pypdf import PdfReader
            return _clip("\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages))
        return _clip(data.decode("utf-8", errors="replace"))
    except Exception as e:
        return f"could not parse {name}: {e}"


@tool
def analyze_task_media(task_id: str, question: str) -> str:
    """Use the image or audio file attached to the current task.
    Images (png/jpg): asks a vision model the given question.
    Audio (mp3/wav/m4a): returns the full transcript (the question argument is ignored)."""
    try:
        data, name = _get_task_file(task_id)
    except Exception as e:
        return f"file error: {e}"
    ext = os.path.splitext(name)[1].lower()
    mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
    try:
        if mime.startswith("audio") or ext in (".mp3", ".wav", ".m4a", ".flac", ".ogg"):
            return _clip("TRANSCRIPT:\n" + _transcribe(data, ext or ".mp3"))
        if mime.startswith("image"):
            return _ask_vision(data, mime, question)
        return f"unsupported media type: {name}"
    except Exception as e:
        return f"media error: {e}"


@tool
def youtube_video(url: str) -> str:
    """Get the transcript (captions) of a YouTube video. It cannot see the images of the video."""
    vid = re.search(r"(?:v=|youtu\.be/|shorts/)([\w-]{11})", url)
    if not vid:
        return "could not find a YouTube video id in the URL"
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        fetched = YouTubeTranscriptApi().fetch(vid.group(1))
        return _clip("TRANSCRIPT:\n" + " ".join(s.text for s in fetched.snippets))
    except Exception as e:
        return f"no transcript available ({e}). Try web_search about the video instead."


TOOLS = [web_search, fetch_url, python_exec, read_task_file, analyze_task_media, youtube_video]

# ------------------------------------------------------------------ prompt
SYSTEM_PROMPT = """You are a careful research agent answering GAIA benchmark questions.
Work step by step with the tools: search, open the most reliable source (prefer Wikipedia/official pages),
verify, and compute with python_exec instead of doing arithmetic in your head.
If the task has an attached file, its task_id is given: use read_task_file or analyze_task_media.
Read the question literally (units, rounding, ordering, 'first name only', abbreviations...).

When you are sure, reply with ONLY the final answer, nothing else:
- a number: no thousands separators, no units or % unless asked;
- a string: no articles, no abbreviations unless asked, digits as numerals;
- a list: comma-separated, following the rules above for each element.
Never write 'FINAL ANSWER', explanations or full sentences in the final reply."""


# ------------------------------------------------------------------- graph
def build_graph():
    llm = ChatOpenAI(model=MODEL, base_url=LLM_BASE_URL, api_key=LLM_API_KEY, timeout=180, max_retries=2)
    llm_tools = llm.bind_tools(TOOLS)

    def agent_node(state: MessagesState):
        return {"messages": [llm_tools.invoke(state["messages"])]}

    def finalize_node(state: MessagesState):
        """Strip any leftover wording so the exact-match scorer sees only the answer."""
        last = state["messages"][-1]
        text = last.content if isinstance(last.content, str) else " ".join(
            p.get("text", "") for p in last.content if isinstance(p, dict))
        text = re.sub(r"(?i)^\s*final answer\s*[:\-]?\s*", "", text.strip())
        text = text.strip().strip("`").strip()
        if text.endswith(".") and not re.search(r"\d\.$", text):
            text = text[:-1]
        return {"messages": [AIMessage(content=text)]}

    g = StateGraph(MessagesState)
    g.add_node("agent", agent_node)
    g.add_node("tools", ToolNode(TOOLS))
    g.add_node("finalize", finalize_node)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: "finalize"})
    g.add_edge("tools", "agent")
    g.add_edge("finalize", END)
    return g.compile()


class GaiaAgent:
    def __init__(self):
        self.graph = build_graph()
        print(f"GaiaAgent ready (model={MODEL})")

    def __call__(self, question: str, task_id: str = "", file_name: str = "") -> str:
        user = question
        if file_name:
            user += f"\n\n[Attached file: {file_name} | task_id: {task_id}]"
        state = self.graph.invoke(
            {"messages": [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user)]},
            {"recursion_limit": int(os.getenv("RECURSION_LIMIT", "60"))},
        )
        return state["messages"][-1].content
