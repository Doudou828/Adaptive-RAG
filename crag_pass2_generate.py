import os
import json
import argparse
import requests
import re
import string
from collections import Counter

parser = argparse.ArgumentParser()
parser.add_argument("--contexts_file", type=str, required=True)
parser.add_argument("--predictions_dir", type=str, required=True)
parser.add_argument("--output_dir", type=str, required=True)
parser.add_argument("--dataset", type=str, default="hotpotqa")
parser.add_argument("--model", type=str, default="flan_t5_xl")
parser.add_argument("--llm_port", type=int, default=8010)
args = parser.parse_args()

os.makedirs(args.output_dir, exist_ok=True)

print(f"\n{'='*60}")
print(f"CRAG Pass 2: Answer Generation")
print(f"Dataset: {args.dataset} | Model: {args.model}")
print(f"{'='*60}\n")

with open(args.contexts_file) as f:
    data = json.load(f)

contexts = data["contexts"]
ground_truth = data["ground_truth"]


def generate_answer_llm(question, context):
    if not context:
        return ""
    prompt = f"Background: {context}\n\nQuestion: {question}\n\nAnswer:"
    url = f"http://localhost:{args.llm_port}/generate/"
    params = {"prompt": prompt, "max_length": 50, "do_sample": False, "temperature": 1.0}
    try:
        resp = requests.get(url, params=params, timeout=60)
        if resp.status_code == 200:
            result = resp.json()
            if isinstance(result, dict):
                texts = result.get("generated_texts", [])
                return texts[0].strip() if texts else result.get("text", "").strip()
    except Exception as e:
        print(f"  LLM error: {e}")
    return ""


def normalize_answer(s):
    def remove_articles(text): return re.sub(r'\b(a|an|the)\b', ' ', text)
    def white_space_fix(text): return ' '.join(text.split())
    def remove_punc(text): return ''.join(ch for ch in text if ch not in string.punctuation)
    def lower(text): return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def get_em(pred, gt): return int(normalize_answer(pred) == normalize_answer(gt))

def get_f1(pred, gt):
    p = normalize_answer(pred).split()
    g = normalize_answer(gt).split()
    common = Counter(p) & Counter(g)
    num = sum(common.values())
    if num == 0: return 0
    prec = num / len(p)
    rec = num / len(g)
    return 2 * prec * rec / (prec + rec)

def get_acc(pred, gt): return int(normalize_answer(gt) in normalize_answer(pred))

def evaluate_official(preds, gt):
    em = f1 = acc = total = 0
    for qid, pred in preds.items():
        if qid not in gt: continue
        gts = gt[qid] if isinstance(gt[qid], list) else [gt[qid]]
        em  += max(get_em(pred, g) for g in gts)
        f1  += max(get_f1(pred, g) for g in gts)
        acc += max(get_acc(pred, g) for g in gts)
        total += 1
    return em/total*100, f1/total*100, acc/total*100


crag_preds = {}
action_counts = {}

for i, (qid, info) in enumerate(contexts.items()):
    question = info["question"]
    original_answer = info["original_answer"]
    context = info["context"]
    action = info["action"]

    action_counts[action] = action_counts.get(action, 0) + 1

    if not context or action in ("kept_no_retrieval", "kept_no_passages", "incorrect_no_web", "ambiguous_no_context"):
        crag_preds[qid] = original_answer
        if (i+1) % 50 == 0:
            print(f"[{i+1}/{len(contexts)}] keeping original (action={action})")
        continue

    ans = generate_answer_llm(question, context)
    crag_preds[qid] = ans if ans else original_answer

    if (i+1) % 10 == 0 or i < 10:
        print(f"[{i+1}/{len(contexts)}] {action} | orig: {original_answer} | crag: {crag_preds[qid]}")

with open(os.path.join(args.output_dir, f"crag_pred_{args.dataset}_{args.model}.json"), "w") as f:
    json.dump(crag_preds, f, indent=2)

folder = f"ircot_qa_{args.model}_{args.dataset}____prompt_set_1___bm25_retrieval_count__6___distractor_count__1"
orig_pred_path = os.path.join(args.predictions_dir, folder, f"prediction__{args.dataset}_to_{args.dataset}__test_subsampled.json")
gt_path = os.path.join(args.predictions_dir, folder, f"ground_truth__{args.dataset}_to_{args.dataset}__test_subsampled.json")

orig_preds = json.load(open(orig_pred_path))
gt_official = json.load(open(gt_path))

merged_preds = dict(orig_preds)
merged_preds.update(crag_preds)

o_em, o_f1, o_acc = evaluate_official(orig_preds, gt_official)
c_em, c_f1, c_acc = evaluate_official(merged_preds, gt_official)

print(f"\n{'='*60}")
print(f"OFFICIAL RESULTS — {args.dataset} ({args.model})")
print(f"{'='*60}")
print(f"{'Metric':<8} {'Adaptive-RAG':>14} {'CRAG-Enhanced':>14} {'Delta':>10}")
print("-"*50)
print(f"{'EM':<8} {o_em:>14.2f} {c_em:>14.2f} {c_em-o_em:>+10.2f}")
print(f"{'F1':<8} {o_f1:>14.2f} {c_f1:>14.2f} {c_f1-o_f1:>+10.2f}")
print(f"{'Acc':<8} {o_acc:>14.2f} {c_acc:>14.2f} {c_acc-o_acc:>+10.2f}")
print("\nAction breakdown:")
for action, count in sorted(action_counts.items(), key=lambda x: -x[1]):
    print(f"  {action}: {count}")

with open(os.path.join(args.output_dir, f"results_{args.dataset}_{args.model}.json"), "w") as f:
    json.dump({
        "dataset": args.dataset, "model": args.model,
        "adaptive_rag": {"em": o_em, "f1": o_f1, "acc": o_acc},
        "crag_enhanced": {"em": c_em, "f1": c_f1, "acc": c_acc},
        "delta": {"em": c_em-o_em, "f1": c_f1-o_f1, "acc": c_acc-o_acc},
        "action_counts": action_counts
    }, f, indent=2)
print(f"\nSaved to {args.output_dir}/")
