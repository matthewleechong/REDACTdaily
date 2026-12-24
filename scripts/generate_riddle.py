import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
RIDDLES_PATH = ROOT / "riddles.json"


class RiddleEntry(BaseModel):
    difficulty: Literal["STANDARD", "CLASSIFIED", "TOP SECRET"]
    riddle: str = Field(
        description="A concise, clever paradox or lateral-thinking riddle (8-22 words)."
    )
    answer: str = Field(description="Short canonical answer, 1-3 words.")
    acceptedAliases: List[str] = Field(
        description="Alternative acceptable answers without leading articles."
    )
    hint: str = Field(description="One crisp nudge without giving away the answer.")


def normalize_text(value: str) -> str:
    value = value.lower().strip()
    value = re.sub(r"^(a|an|the)\s+", "", value)
    value = re.sub(r"[^a-z0-9\s]", "", value)
    return re.sub(r"\s+", " ", value).strip()


def load_riddles(path: Path) -> list[dict]:
    if not path.exists():
        return []
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    data = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError("riddles.json must contain a JSON array.")
    return data


def build_redact_weights(riddle: str) -> list[int]:
    """Assigns -5, -10, or -15 redaction weights per word for REDACT v2."""
    stopwords = {
        "a", "an", "the", "is", "are", "was", "were", "it", "i", "am", "to",
        "of", "in", "on", "at", "for", "with", "and", "or", "but", "my", "your"
    }
    weights = []
    for raw_token in riddle.split():
        cleaned = normalize_text(raw_token)
        if not cleaned or cleaned in stopwords:
            weights.append(-5)
        elif len(cleaned) >= 7:
            weights.append(-15)
        else:
            weights.append(-10)
    return weights


def main() -> None:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY environment variable.")

    target_date = os.environ.get("RIDDLE_DATE") or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    dt = datetime.strptime(target_date, "%Y-%m-%d")
    is_weekend = dt.weekday() >= 5
    required_difficulty = "TOP SECRET" if is_weekend else "CLASSIFIED"

    riddles = load_riddles(RIDDLES_PATH)
    if any(item.get("date") == target_date for item in riddles):
        print(f"Riddle for {target_date} already exists. Skipping.")
        return

    recent_answers = [
        normalize_text(item.get("answer", ""))
        for item in riddles[-45:]
        if item.get("answer")
    ]
    recent_riddles = [item.get("riddle", "") for item in riddles[-20:]]

    client = genai.Client(api_key=api_key)
    model_name = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")

    prompt = (
        f"Create one original, sharp paradox or lateral-thinking riddle for date {target_date} "
        f"in the style of 'The more it dries, the more it gets wet -> towel'.\n"
        f"- Required difficulty tier: {required_difficulty}\n"
        f"- If TOP SECRET, make the phrasing extra cryptic and lateral-thinking.\n"
        f"- Do not reuse or closely paraphrase these recent answers: {', '.join(recent_answers) or 'none'}\n"
        f"- Avoid these recent riddles: {' | '.join(recent_riddles) or 'none'}\n"
        f"- Include 2-5 clean acceptedAliases."
    )

    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=RiddleEntry,
            temperature=0.9,
        ),
    )

    generated = RiddleEntry.model_validate_json(response.text)
    norm_answer = normalize_text(generated.answer)
    if norm_answer in recent_answers:
        raise ValueError(f"Duplicate riddle answer generated: {generated.answer}")

    aliases = sorted({
        normalize_text(a)
        for a in [generated.answer, *generated.acceptedAliases]
        if normalize_text(a)
    })

    new_entry = {
        "date": target_date,
        "difficulty": required_difficulty,
        "riddle": generated.riddle.strip(),
        "answer": generated.answer.strip(),
        "acceptedAliases": aliases,
        "hint": generated.hint.strip(),
        "redactWeights": build_redact_weights(generated.riddle.strip()),
    }

    riddles.append(new_entry)
    riddles.sort(key=lambda x: x.get("date", ""))

    with RIDDLES_PATH.open("w", encoding="utf-8") as f:
        json.dump(riddles, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print(f"Added riddle for {target_date} ({required_difficulty}): {new_entry['answer']}")


if __name__ == "__main__":
    main()
