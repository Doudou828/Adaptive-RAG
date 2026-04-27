import os
import json
import argparse
import requests

parser = argparse.ArgumentParser()
parser.add_argument("--contexts_file", type=str, required=True)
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


def evaluate(predictions, ground_truth):
    correct = total = 0
    for qid, pred in predictions.items():
        if qid not in ground_truth:
            continue
        gts = ground_truth[qid] if isinstance(ground_truth[qid], list) else [ground_truth[qid]]
        if any(str(pred).strip().lower() == str(g).strip().lower() for g in gts):
            correct += 1
        total += 1
    return correct / total * 100 if total > 0 else 0.0


original_preds = {}
crag_preds = {}
action_counts = {}

for i, (qid, info) in enumerate(contexts.items()):
    question = info["question"]
    original_answer = info["original_answer"]
    context = info["context"]
    action = info["action"]

    original_preds[qid] = original_answer
    action_counts[action] = action_counts.get(action, 0) + 1

    # Re-generate for correct and ambiguous cases where we have context
    if not context or action in ("kept_no_retrieval", "kept_no_passages", "incorrect_no_web", "ambiguous_no_context"):
        crag_preds[qid] = original_answer
        if (i+1) % 50 == 0:
            print(f"[{i+1}/{len(contexts)}] keeping original (action={action})")
        continue

    ans = generate_answer_llm(question, context)
    crag_preds[qid] = ans if ans else original_answer

    if (i+1) % 10 == 0 or i < 10:
        print(f"[{i+1}/{len(contexts)}] {action} | orig: {original_answer} | crag: {crag_preds[qid]}")

orig_acc = evaluate(original_preds, ground_truth)
crag_acc = evaluate(crag_preds, ground_truth)

print(f"\n{'='*60}")
print(f"RESULTS — {args.dataset} ({args.model})")
print(f"{'='*60}")
print(f"Original Adaptive-RAG : {orig_acc:.2f}%")
print(f"CRAG-Enhanced         : {crag_acc:.2f}%")
print(f"Delta                 : {crag_acc - orig_acc:+.2f}%")
print("\nAction breakdown:")
for action, count in sorted(action_counts.items(), key=lambda x: -x[1]):
    print(f"  {action}: {count}")

with open(os.path.join(args.output_dir, f"crag_pred_{args.dataset}_{args.model}.json"), "w") as f:
    json.dump(crag_preds, f, indent=2)
with open(os.path.join(args.output_dir, f"results_{args.dataset}_{args.model}.json"), "w") as f:
    json.dump({
        "dataset": args.dataset, "model": args.model,
        "original_accuracy": orig_acc, "crag_accuracy": crag_acc,
        "delta": crag_acc - orig_acc, "action_counts": action_counts
    }, f, indent=2)
print(f"\nSaved to {args.output_dir}/")
