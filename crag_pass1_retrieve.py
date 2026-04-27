import os
import sys
import json
import time
import argparse
import requests

parser = argparse.ArgumentParser()
parser.add_argument("--predictions_dir", type=str, required=True)
parser.add_argument("--classifier_dir", type=str, required=True)
parser.add_argument("--crag_scripts_dir", type=str, required=True)
parser.add_argument("--evaluator_path", type=str, required=True)
parser.add_argument("--output_dir", type=str, required=True)
parser.add_argument("--dataset", type=str, default="hotpotqa")
parser.add_argument("--model", type=str, default="flan_t5_xl")
parser.add_argument("--serper_key", type=str, required=True)
parser.add_argument("--retriever_host", type=str, default="http://localhost")
parser.add_argument("--retriever_port", type=int, default=8000)
parser.add_argument("--device", type=str, default="cuda:0")
parser.add_argument("--max_questions", type=int, default=None)
parser.add_argument("--upper_threshold", type=float, default=0.0)
parser.add_argument("--lower_threshold", type=float, default=-10.0)
args = parser.parse_args()

sys.path.insert(0, os.path.abspath(args.crag_scripts_dir))
from internal_knowledge_preparation import extract_strips_from_psg
from external_knowledge_preparation import Search, visit_pages
from utils import select_relevants
from transformers import T5ForSequenceClassification, T5Tokenizer
import torch

os.makedirs(args.output_dir, exist_ok=True)

print("Loading CRAG T5 evaluator on GPU...")
evaluator_tokenizer = T5Tokenizer.from_pretrained(args.evaluator_path)
evaluator_model = T5ForSequenceClassification.from_pretrained(
    args.evaluator_path, output_hidden_states=True
)
evaluator_model.to(args.device)
evaluator_model.eval()
print("Evaluator loaded.\n")


def get_chains_path(predictions_dir, model, dataset, system):
    bm25 = 3 if model == "gpt" else (6 if system == "ircot_qa" else 15)
    if system == "nor_qa":
        folder = f"nor_qa_{model}_{dataset}____prompt_set_1"
        return os.path.join(predictions_dir, folder,
                            f"prediction__{dataset}_to_{dataset}__test_subsampled.json")
    folder = (f"{system}_{model}_{dataset}____prompt_set_1"
              f"___bm25_retrieval_count__{bm25}___distractor_count__1")
    return os.path.join(predictions_dir, folder,
                        f"prediction__{dataset}_to_{dataset}__test_subsampled_chains.txt")

def get_ground_truth_path(predictions_dir, model, dataset):
    bm25 = 3 if model == "gpt" else 6
    folder = (f"ircot_qa_{model}_{dataset}____prompt_set_1"
              f"___bm25_retrieval_count__{bm25}___distractor_count__1")
    return os.path.join(predictions_dir, folder,
                        f"ground_truth__{dataset}_to_{dataset}__test_subsampled.json")

def get_classifier_pred_path(classifier_dir):
    for root, dirs, files in os.walk(os.path.join(classifier_dir, "outputs")):
        for f in files:
            if f == "dict_id_pred_results.json":
                return os.path.join(root, f)
    return None


def parse_chains_file(chains_path):
    questions = {}
    with open(chains_path, "r") as f:
        content = f.read()
    blocks = content.strip().split("\n\n")
    for block in blocks:
        lines = [l.strip() for l in block.strip().split("\n") if l.strip()]
        if not lines:
            continue
        qid = lines[0]
        question_text = ""
        steps = []
        final_answer = ""
        prev_titles = []
        all_pids = []
        all_lines = lines[1:]
        for idx, line in enumerate(all_lines):
            if line.startswith("Q: ") and "[EOQ]" not in line:
                question_text = line[3:]
            elif line.startswith('A: "') and idx + 1 < len(all_lines) and all_lines[idx + 1] == "Q: [EOQ]":
                final_answer = line[4:].strip().strip('"')
            elif line.startswith('A: ["pid___'):
                try:
                    pids = json.loads(line[3:])
                    all_pids.extend(pids)
                except:
                    pass
            elif line.startswith("A: [") and not line.startswith('A: ["pid___'):
                try:
                    titles = json.loads(line[3:])
                    if isinstance(titles, list) and titles and isinstance(titles[0], str):
                        new_titles = [t for t in titles if t not in prev_titles]
                        if new_titles:
                            steps.append({"titles": new_titles, "cot": "", "pids": []})
                        prev_titles = titles
                except:
                    pass
            elif (line.startswith("A: ") and not line.startswith("A: [")
                  and not line.startswith("A: Exit?") and not line.startswith('A: "')):
                if steps:
                    steps[-1]["cot"] = line[3:]
        if qid and question_text:
            questions[qid] = {
                "question": question_text,
                "steps": steps,
                "final_answer": final_answer,
                "all_pids": all_pids
            }
    return questions


def fetch_passages_for_titles(titles, dataset, max_titles=5):
    corpus = dataset if dataset in ["hotpotqa", "musique", "2wikimultihopqa"] else "wiki"
    passages = {}
    url = f"{args.retriever_host}:{args.retriever_port}/retrieve/"
    for title in titles[:max_titles]:
        params = {
            "retrieval_method": "retrieve_from_elasticsearch",
            "query_text": title,
            "allowed_titles": [title],
            "max_hits_count": 3,
            "corpus_name": corpus,
            "document_type": "paragraph_text",
        }
        try:
            resp = requests.post(url, json=params, timeout=10)
            if resp.status_code == 200:
                results = resp.json().get("retrieval", [])
                if results:
                    passages[title] = results[0].get("paragraph_text", "")
        except:
            pass
        time.sleep(0.05)
    return passages


def score_passage(query, passage):
    if len(passage.split()) < 4:
        return -1.0
    input_content = query + " [SEP] " + passage
    inputs = evaluator_tokenizer(input_content, return_tensors="pt",
                                  padding="max_length", truncation=True, max_length=512)
    try:
        with torch.no_grad():
            outputs = evaluator_model(inputs["input_ids"].to(args.device),
                                       attention_mask=inputs["attention_mask"].to(args.device))
        return float(outputs["logits"].cpu())
    except:
        return -1.0

def get_crag_verdict(query, passages_dict):
    if not passages_dict:
        return "incorrect", -999.0
    scores = [score_passage(query, text) for text in passages_dict.values()]
    max_score = max(scores) if scores else -999.0
    if max_score > args.upper_threshold:
        return "correct", max_score
    elif max_score < args.lower_threshold:
        return "incorrect", max_score
    else:
        return "ambiguous", max_score


def crag_knowledge_refinement(question, passages_dict):
    all_strips = []
    for title, text in passages_dict.items():
        strips = extract_strips_from_psg(title + ": " + text, mode="selection")
        all_strips.extend(strips)
    if not all_strips:
        return ""
    refined, _ = select_relevants(
        strips=all_strips, query=question,
        tokenizer=evaluator_tokenizer, model=evaluator_model,
        device=args.device, top_n=3
    )
    return refined


def crag_web_search_and_refine(question):
    search_query = "Wikipedia, " + question
    search_results = Search(
        queries=[search_query],
        search_path="None",
        search_key=args.serper_key
    )
    tmp_output = os.path.join(args.output_dir, "_tmp_web_result.txt")
    try:
        results = visit_pages(
            questions=[question],
            web_results=search_results,
            output_file=tmp_output,
            model_name=args.evaluator_path,
            device=args.device,
            mode="wiki",
            tokenizer=evaluator_tokenizer,
            model=evaluator_model
        )
        if results and results[0]:
            return results[0]
    except Exception as e:
        print(f"  web search error: {e}")
    return ""


def main():
    print(f"\n{'='*60}")
    print(f"CRAG Pass 1: Retrieval + Web Search")
    print(f"Dataset: {args.dataset} | Model: {args.model}")
    print(f"{'='*60}\n")

    clf_path = get_classifier_pred_path(args.classifier_dir)
    clf_preds = {}
    if clf_path:
        with open(clf_path) as f:
            clf_preds = json.load(f)

    print("Loading chains...")
    ircot_qs = parse_chains_file(get_chains_path(args.predictions_dir, args.model, args.dataset, "ircot_qa"))
    oner_qs  = parse_chains_file(get_chains_path(args.predictions_dir, args.model, args.dataset, "oner_qa"))
    with open(get_chains_path(args.predictions_dir, args.model, args.dataset, "nor_qa")) as f:
        nor_preds = json.load(f)
    with open(get_ground_truth_path(args.predictions_dir, args.model, args.dataset)) as f:
        ground_truth = json.load(f)
    print(f"Loaded {len(ircot_qs)} IRCoT, {len(oner_qs)} OneR\n")

    qids = [q for q, info in clf_preds.items() if info.get("dataset_name") == args.dataset]
    if not qids:
        qids = list(ircot_qs.keys())
    if args.max_questions:
        qids = qids[:args.max_questions]
    print(f"Processing {len(qids)} questions...\n")

    contexts = {}  # qid -> {question, original_answer, context, action, label}

    for i, qid in enumerate(qids):
        label = clf_preds.get(qid, {}).get("prediction", "C") if clf_preds else "C"

        if label == "A":
            qdata = ircot_qs.get(qid) or oner_qs.get(qid)
            original_answer = nor_preds.get(qid, "")
            steps, question = [], qdata["question"] if qdata else ""
        elif label == "B":
            qdata = oner_qs.get(qid) or ircot_qs.get(qid)
            original_answer = qdata["final_answer"] if qdata else nor_preds.get(qid, "")
            steps = qdata["steps"] if qdata else []
            question = qdata["question"] if qdata else ""
        else:
            qdata = ircot_qs.get(qid) or oner_qs.get(qid)
            original_answer = qdata["final_answer"] if qdata else nor_preds.get(qid, "")
            steps = qdata["steps"] if qdata else []
            question = qdata["question"] if qdata else ""

        if not question or label == "A" or not steps:
            contexts[qid] = {
                "question": question,
                "original_answer": original_answer,
                "context": "",
                "action": "kept_no_retrieval",
                "label": label
            }
            continue

        passages = {}
        for step in steps:
            for title in step["titles"]:
                if title not in passages and step.get("cot", ""):
                    passages[title] = step["cot"]
        if not passages:
            all_titles = []
            for step in steps:
                all_titles.extend([t for t in step["titles"] if t not in all_titles])
            passages = fetch_passages_for_titles(all_titles, args.dataset, max_titles=10)

        if not passages:
            contexts[qid] = {
                "question": question,
                "original_answer": original_answer,
                "context": "",
                "action": "kept_no_passages",
                "label": label
            }
            continue

        verdict, score = get_crag_verdict(question, passages)
        print(f"[{i+1}/{len(qids)}] score={score:.3f} verdict={verdict} | {question[:50]}...")

        if verdict == "correct":
            refined = crag_knowledge_refinement(question, passages)
            context = refined if refined else " ".join(passages.values())
            action = "correct_refined"
        elif verdict == "incorrect":
            web_ctx = crag_web_search_and_refine(question)
            context = web_ctx if web_ctx else ""
            action = "incorrect_web" if web_ctx else "incorrect_no_web"
        else:  
            refined = crag_knowledge_refinement(question, passages)
            web_ctx = crag_web_search_and_refine(question)
            context = (refined + " " + web_ctx).strip()
            action = "ambiguous_combined" if context else "ambiguous_no_context"

        contexts[qid] = {
            "question": question,
            "original_answer": original_answer,
            "context": context,
            "action": action,
            "label": label
        }
        time.sleep(0.05)

    out_path = os.path.join(args.output_dir, f"pass1_contexts_{args.dataset}_{args.model}.json")
    with open(out_path, "w") as f:
        json.dump({"contexts": contexts, "ground_truth": ground_truth}, f, indent=2)
    print(f"\nSaved {len(contexts)} contexts to {out_path}")

    action_counts = {}
    for v in contexts.values():
        a = v["action"]
        action_counts[a] = action_counts.get(a, 0) + 1
    print("Action breakdown:")
    for a, c in sorted(action_counts.items(), key=lambda x: -x[1]):
        print(f"  {a}: {c}")


if __name__ == "__main__":
    main()
