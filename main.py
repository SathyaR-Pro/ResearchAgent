"""Research brief agent: latest ML/AI papers from arXiv, with research ideas from Gemini."""
import logging
import os
import re
import xml.etree.ElementTree as ET
from typing import Any, Dict, List

import requests
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from config.settings import settings

logging.basicConfig(level=settings.LOG_LEVEL.upper(),
                    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
templates = Jinja2Templates(directory=os.path.join(project_root, "frontend"))
app = FastAPI(title="Research Brief Agent")

GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{settings.GEMINI_MODEL_NAME}:generateContent"
ARXIV_URL = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"

SYSTEM_PROMPT = """You help a PhD student working on machine learning and AI.
When they ask about papers, recent work, a topic or research ideas, call search_arxiv.
Use 1 to 4 short technical keywords for the topic, or an empty string for the newest papers overall.
Set want_ideas to true if they ask for ideas, research gaps, directions or a summary.
Do not list papers from your own memory. Otherwise, reply conversationally."""

SEARCH_TOOL = {
    "name": "search_arxiv",
    "description": "Search the newest ML and AI papers on arXiv.",
    "parameters": {
        "type": "object",
        "properties": {
            "keywords": {"type": "string", "description": "Topic keywords, e.g. 'federated learning'."},
            "want_ideas": {"type": "boolean", "description": "True to analyse the papers for research ideas."},
        },
        "required": ["keywords"],
    },
}


def ask_gemini(system: str, text: str, tools: bool = False) -> List[Dict[str, Any]]:
    body: Dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": text}]}],
    }
    if tools:
        body["tools"] = [{"functionDeclarations": [SEARCH_TOOL]}]
    response = requests.post(GEMINI_URL, json=body, timeout=90,
                             headers={"x-goog-api-key": settings.GEMINI_API_KEY})
    response.raise_for_status()
    return response.json()["candidates"][0]["content"]["parts"]


def search_arxiv(keywords: str = "", limit: int = 8) -> List[Dict[str, str]]:
    query = "(cat:cs.LG OR cat:cs.AI OR cat:stat.ML)"
    words = re.findall(r"[A-Za-z0-9\-]+", keywords)
    if words:
        query += " AND " + " AND ".join(f"all:{w}" for w in words)
    response = requests.get(ARXIV_URL, timeout=30, params={
        "search_query": query, "sortBy": "submittedDate",
        "sortOrder": "descending", "max_results": limit,
    })
    response.raise_for_status()

    def text(entry, tag):
        return " ".join(entry.findtext(ATOM + tag, "").split())

    return [{"title": text(e, "title"), "date": text(e, "published")[:10],
             "abstract": text(e, "summary"), "link": text(e, "id")}
            for e in ET.fromstring(response.content).findall(ATOM + "entry")]


def answer(user_message: str) -> str:
    parts = ask_gemini(SYSTEM_PROMPT, user_message, tools=True)
    call = next((p["functionCall"] for p in parts if "functionCall" in p), None)
    if not call:
        return "".join(p.get("text", "") for p in parts) or "I got an empty reply."

    args = call.get("args", {})
    papers = search_arxiv(args.get("keywords", ""))
    if not papers:
        return "No papers found. Try fewer or broader keywords."
    listing = "\n\n".join(f"{i}. {p['title']} ({p['date']})\n{p['link']}"
                          for i, p in enumerate(papers, 1))
    if not args.get("want_ideas"):
        return "Latest papers:\n\n" + listing

    abstracts = "\n\n".join(f"[{i}] {p['title']}\n{p['abstract']}" for i, p in enumerate(papers, 1))
    ideas = ask_gemini(
        "Using only the abstracts given, briefly list the common themes, then suggest 3 research ideas "
        "a PhD student could pursue. For each, give the possible gap, the paper numbers it comes from, "
        "and a first experiment. Say these gaps need checking against the wider literature. Plain text only.",
        f"Question: {user_message}\n\nAbstracts:\n{abstracts}")
    return "".join(p.get("text", "") for p in ideas) + "\n\nPapers used:\n\n" + listing


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/chat", response_model=None)
def chat(user_message: str = Form(...)) -> JSONResponse:
    if not settings.GEMINI_API_KEY:
        return JSONResponse({"response": "GEMINI_API_KEY is not set."})
    try:
        reply = answer(user_message)
    except Exception as e:
        logger.error(f"Chat error: {e}", exc_info=True)
        reply = "Something went wrong. Wait a minute and try again, or check the server logs."
    return JSONResponse({"response": reply})
