from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from anthropic import Anthropic
from dotenv import load_dotenv
import os

load_dotenv()

app = FastAPI()
client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

# ── Models ──────────────────────────────────────────────────────────────────

class RephraseRequest(BaseModel):
    text: str
    style: str  # formal | casual | eli5 | academic | persuasive

class ReviewRequest(BaseModel):
    text: str
    focus: str  # general | argument | clarity | structure
    persona: str = ""  # optional custom reviewer persona

class DebateRequest(BaseModel):
    position: str
    history: list[dict]  # [{role, content}]
    round: int

# ── Rephrase ─────────────────────────────────────────────────────────────────

STYLE_PROMPTS = {
    "formal":     "Rephrase the following text in a formal, professional tone. Keep the meaning identical.",
    "casual":     "Rephrase the following text in a casual, friendly, conversational tone. Keep the meaning identical.",
    "eli5":       "Rephrase the following text so a 10-year-old could easily understand it. Use simple words and short sentences.",
    "academic":   "Rephrase the following text in an academic, scholarly tone suitable for a university paper. Use precise language.",
    "persuasive": "Rephrase the following text to be more persuasive and compelling. Strengthen the argument while keeping the core meaning.",
}

@app.post("/api/rephrase")
async def rephrase(req: RephraseRequest):
    prompt = STYLE_PROMPTS.get(req.style, STYLE_PROMPTS["formal"])
    msg = client.messages.create(
        model="claude-3-5-haiku-20241022",
        max_tokens=1024,
        messages=[{
            "role": "user",
            "content": f"{prompt}\n\nText:\n{req.text}"
        }]
    )
    rephrased = msg.content[0].text

    # Readability score (Flesch-Kincaid approximation)
    def flesch_score(text):
        sentences = max(text.count('.') + text.count('!') + text.count('?'), 1)
        words = len(text.split())
        syllables = sum(count_syllables(w) for w in text.split())
        if words == 0: return 0
        score = 206.835 - 1.015 * (words / sentences) - 84.6 * (syllables / words)
        return round(max(0, min(100, score)), 1)

    def count_syllables(word):
        word = word.lower().strip(".,!?;:")
        vowels = "aeiouy"
        count = 0
        prev_vowel = False
        for ch in word:
            is_vowel = ch in vowels
            if is_vowel and not prev_vowel:
                count += 1
            prev_vowel = is_vowel
        return max(1, count)

    return {
        "rephrased": rephrased,
        "original_score": flesch_score(req.text),
        "rephrased_score": flesch_score(rephrased),
    }

# ── Review ───────────────────────────────────────────────────────────────────

REVIEW_PROMPTS = {
    "general":   "You are a sharp, honest writing coach. Review the following piece of writing. Give feedback on: overall impression, what works well, what needs improvement, and 3 specific actionable suggestions. Be direct but constructive.",
    "argument":  "You are a critical thinking expert. Analyse the argument in the following text. Evaluate: the strength of the thesis, quality of evidence, logical consistency, any fallacies, and how convincing it is overall. Be specific.",
    "clarity":   "You are an editor focused on clarity and readability. Review the following text for: confusing sentences, jargon, wordiness, passive voice overuse, and flow. Give specific line-level suggestions where possible.",
    "structure": "You are a writing structure expert. Review the following text's structure: introduction, body, conclusion, paragraph organisation, transitions, and overall coherence. Suggest concrete structural improvements.",
}

@app.post("/api/review")
async def review(req: ReviewRequest):
    if req.persona.strip():
        prompt = f"""You are {req.persona}. Review the following text entirely from that perspective and expertise.
Give feedback in character — use the voice, standards, and priorities that persona would have.
Always include:
1. Your overall impression
2. What works well
3. What needs improvement
4. At least 3 specific rephrasing suggestions (quote the original, then offer your improved version)
Be direct, specific, and stay in character throughout."""
    else:
        prompt = REVIEW_PROMPTS.get(req.focus, REVIEW_PROMPTS["general"])

    msg = client.messages.create(
        model="claude-3-5-haiku-20241022",
        max_tokens=1500,
        messages=[{
            "role": "user",
            "content": f"{prompt}\n\nText to review:\n{req.text}"
        }]
    )
    return {"review": msg.content[0].text}

# ── Debate ───────────────────────────────────────────────────────────────────

@app.post("/api/debate")
async def debate(req: DebateRequest):
    system = f"""You are a sharp, confident debater. The user has taken the position: "{req.position}"
Your job is to argue the OPPOSITE side — firmly, intelligently, and persuasively.
- Round {req.round}: {"Open with your strongest counter-argument." if req.round == 1 else "Respond directly to what the user just said, push back hard, and introduce a new point."}
- Be concise (3-5 sentences max per turn). No fluff.
- Never agree with the user. Your goal is to win.
- End every response with a pointed question that forces the user to defend their position."""

    messages = req.history + [] if req.history else []

    msg = client.messages.create(
        model="claude-3-5-haiku-20241022",
        max_tokens=512,
        system=system,
        messages=messages if messages else [{"role": "user", "content": "Begin the debate."}]
    )
    return {"response": msg.content[0].text}

@app.post("/api/debate/score")
async def score_debate(req: DebateRequest):
    transcript = "\n".join([f"{m['role'].upper()}: {m['content']}" for m in req.history])
    msg = client.messages.create(
        model="claude-3-5-haiku-20241022",
        max_tokens=800,
        messages=[{
            "role": "user",
            "content": f"""Score this debate where the USER argued: "{req.position}" and the ASSISTANT argued the opposite.

Transcript:
{transcript}

Give scores out of 10 for each side on:
- Argument strength
- Use of evidence/examples
- Clarity
- Handling counterarguments

Then declare a winner and explain why in 2-3 sentences. Be honest and specific.
Format your response clearly with scores and a verdict."""
        }]
    )
    return {"score": msg.content[0].text}

# ── Static ───────────────────────────────────────────────────────────────────

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def root():
    return FileResponse("static/index.html")
