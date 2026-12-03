import gc
import json
import logging
import time

import pandas as pd
from mlx_lm import generate, load

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

MODEL_PATHS = {
    "fp16": "./models/qwen-fp16",
    "int8": "./models/qwen-int8",
    "int4": "./models/qwen-int4",
}

with open("data/questions.json") as f:
    questions = json.load(f)
log.info("Loaded %d questions", len(questions))

results = []

for precision, model_path in MODEL_PATHS.items():
    log.info("Loading %s model from %s", precision, model_path)

    model, tokenizer = load(model_path)

    for item in questions:
        messages = [{"role": "user", "content": item["question"]}]

        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        start = time.perf_counter()

        answer = generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=128,
            verbose=False,
        )

        elapsed = time.perf_counter() - start
        log.info("[%s] %s answered in %.3fs", precision, item["id"], elapsed)

        results.append(
            {
                "id": item["id"],
                "category": item["category"],
                "precision": precision,
                "question": item["question"],
                "answer": answer,
                "latency_seconds": round(elapsed, 3),
            }
        )

    # Release model before loading the next one.
    del model, tokenizer

    gc.collect()

df = pd.DataFrame(results)
df.to_csv("results/results.csv", index=False)

log.info("Evaluation completed, wrote %d rows to results/results.csv", len(df))
log.info("\n%s", df[["precision", "latency_seconds"]])
