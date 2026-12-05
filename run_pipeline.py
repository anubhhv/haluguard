"""Generate answers on TriviaQA and extract uncertainty features -> JSONL."""
import argparse, json, os
from datasets import load_dataset
from tqdm import tqdm
from haluguard.generate import Generator
from haluguard.uncertainty import NLI, cluster_answers, build_features
from haluguard.labels import is_correct

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--n", type=int, default=1000)
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--out", default="features.jsonl")
ap.add_argument("--llm-device", default=None, help="cuda or cpu (default: auto)")
ap.add_argument("--nli-device", default=None, help="cuda or cpu (default: auto); use cpu on 4GB GPUs")
ap.add_argument("--nli-model", default="MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli")
a = ap.parse_args()

ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation").shuffle(seed=0).select(range(a.n))
done = sum(1 for _ in open(a.out)) if os.path.exists(a.out) else 0  # resumable
gen, nli = Generator(a.model, device=a.llm_device), NLI(a.nli_model, device=a.nli_device)
with open(a.out, "a") as f:
    for ex in tqdm(list(ds)[done:], initial=done, total=a.n):
        q = ex["question"]
        r = gen.generate(q, k=a.k)
        ids = cluster_answers(q, [r["greedy"]] + r["samples"], nli)
        row = {"question": q, "greedy": r["greedy"], "samples": r["samples"],
               "correct": is_correct(r["greedy"], ex["answer"]["aliases"]),
               **build_features(r["mean_nll"], ids)}
        f.write(json.dumps(row) + "\n"); f.flush()
