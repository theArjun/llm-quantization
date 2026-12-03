import json
import logging
import os
import re

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
)
log = logging.getLogger(__name__)

JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "openrouter/free")

SYSTEM_PROMPT = """You are grading answers from a small language model.
Compare the model answer to the reference answer for correctness and relevance.
The model answer may be cut off by a token limit; do not penalise truncation alone.
Reply with JSON only: {"score": <integer 1-10>, "reason": "<one sentence>"}"""

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)


def judge(question: str, expected: str, answer: str) -> dict:
    response = client.chat.completions.create(
        model=JUDGE_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Question: {question}\n\nReference answer: {expected}\n\nModel answer: {answer}",
            },
        ],
        extra_body={"reasoning": {"enabled": True}},
    )
    # Free models may ignore JSON mode and wrap the object in prose or code fences.
    content = response.choices[0].message.content or ""
    match = re.search(r"\{.*\}", content, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON in judge reply: {content!r}")
    verdict = json.loads(match.group())
    score = int(verdict["score"])
    if not 1 <= score <= 10:
        raise ValueError(f"score out of range: {score}")
    return {"score": score, "reason": verdict.get("reason", "")}


with open("data/questions.json") as f:
    expected = {q["id"]: q["expected_answer"] for q in json.load(f)}

df = pd.read_csv("results/results.csv")
log.info("Judging %d answers with %s", len(df), JUDGE_MODEL)

scores, reasons = [], []
for row in df.itertuples():
    verdict = judge(row.question, expected[row.id], str(row.answer))
    log.info("[%s] %s scored %d", row.precision, row.id, verdict["score"])
    scores.append(verdict["score"])
    reasons.append(verdict["reason"])

df["score"] = scores
df["reason"] = reasons
df.to_csv("results/eval-result.csv", index=False)

log.info("Wrote %d rows to results/eval-result.csv", len(df))
log.info("\n%s", df.groupby("precision")["score"].mean().round(2))
