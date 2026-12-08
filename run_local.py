"""
Run the GAIA agent from your own machine and submit to the course scorer
(no Hugging Face Space needed to run it).

Usage:
  export LLM_BASE_URL=... LLM_MODEL=...   # optional, defaults to a local Ollama
  export HF_USERNAME=<your-hf-username>
  export AGENT_CODE_URL=https://huggingface.co/spaces/<user>/<space>/tree/main   # public link to this code
  python run_local.py            # answers all questions, caches them in answers.json, then submits
  python run_local.py --dry      # answers only, no submission (to review answers.json first)
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutTimeout

import requests

from agent import GaiaAgent

API = "https://agents-course-unit4-scoring.hf.space"
CACHE = "answers.json"
QUESTION_TIMEOUT = int(os.getenv("QUESTION_TIMEOUT", "300"))  # seconds per question


def main():
    dry = "--dry" in sys.argv
    username = os.environ["HF_USERNAME"]
    agent_code = os.environ["AGENT_CODE_URL"]

    questions = requests.get(f"{API}/questions", timeout=30).json()
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    agent = GaiaAgent()
    pool = ThreadPoolExecutor(max_workers=4)

    for i, q in enumerate(questions, 1):
        tid = q["task_id"]
        if tid in cache and not cache[tid].startswith("AGENT ERROR"):
            continue
        print(f"[{i}/{len(questions)}] {q['question'][:90]}")
        fut = pool.submit(agent, q["question"], task_id=tid, file_name=q.get("file_name") or "")
        try:
            cache[tid] = fut.result(timeout=QUESTION_TIMEOUT)
        except FutTimeout:
            cache[tid] = f"AGENT ERROR: timeout after {QUESTION_TIMEOUT}s"
        except Exception as e:
            cache[tid] = f"AGENT ERROR: {e}"
        print("   ->", cache[tid])
        json.dump(cache, open(CACHE, "w"), indent=2, ensure_ascii=False)

    pool.shutdown(wait=False, cancel_futures=True)
    if dry:
        print(f"Dry run: answers saved in {CACHE}")
        os._exit(0)  # do not wait for timed-out threads
    payload = {
        "username": username,
        "agent_code": agent_code,
        "answers": [{"task_id": k, "submitted_answer": v} for k, v in cache.items()],
    }
    r = requests.post(f"{API}/submit", json=payload, timeout=120)
    print(r.status_code, r.text)
    os._exit(0)


if __name__ == "__main__":
    main()
