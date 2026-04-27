# CRAG-Enhanced Adaptive-RAG

This project implements a CRAG-enhanced inference pipeline on top of Adaptive-RAG. The goal is to keep Adaptive-RAG's query-complexity routing while adding retrieval quality verification and evidence correction before final answer generation.

The current implementation uses a two-pass workflow:

* `crag_pass1_retrieve.py` parses Adaptive-RAG prediction chains, aggregates evidence from all retrieval steps, evaluates retrieval quality with a T5-based evaluator, and constructs CRAG-processed contexts.
* `crag_pass2_generate.py` generates final answers from the CRAG-processed contexts and reports EM, F1, and answer accuracy.
* `external_knowledge_preparation.py` performs Serper-based web search and extracts page-level evidence for cases where external knowledge is needed.

## Project Structure

```text
.
|-- crag_pass1_retrieve.py              # Retrieval quality assessment and evidence correction
|-- crag_pass2_generate.py              # Answer generation and evaluation
|-- external_knowledge_preparation.py   # Web search and page evidence extraction
|-- retriever_server/                   # Local retriever server
|-- llm_server/                         # Local generation server
|-- classifier/                         # Query complexity classifier utilities
`-- predictions/                        # Adaptive-RAG prediction outputs
```

## Setup

Create a conda environment and install the required packages:

```bash
conda create -n adaptiverag python=3.8
conda activate adaptiverag
pip install torch==1.13.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
pip install -r requirements.txt
```

This project also requires:

* A running Elasticsearch index and retriever server.
* A running LLM server for answer generation.
* Adaptive-RAG prediction chains and classifier outputs.
* A T5-based CRAG retrieval evaluator checkpoint.
* CRAG utility scripts containing `internal_knowledge_preparation.py` and `utils.py`.
* A Serper API key for external web search.

## Start Servers

Start Elasticsearch first, then start the retriever server:

```bash
uvicorn serve:app --port 8000 --app-dir retriever_server
```

Start the LLM server:

```bash
MODEL_NAME=flan-t5-xl uvicorn serve:app --port 8010 --app-dir llm_server
```

## Prepare Adaptive-RAG Outputs

Before running CRAG-enhanced inference, generate the Adaptive-RAG prediction chains and classifier predictions. The CRAG scripts expect:

* Prediction chains for retrieval-based Adaptive-RAG strategies.
* Direct-answer predictions for no-retrieval cases.
* Ground-truth files under the same prediction directory.
* Classifier predictions under `classifier/outputs/`, including `dict_id_pred_results.json`.

If these files have already been generated, place them under `./predictions` and `./classifier` or pass their locations through the command-line arguments below.

## Run CRAG-Enhanced Inference

The first pass performs retrieval quality assessment and evidence correction. It collects evidence from all retrieval steps in the selected Adaptive-RAG prediction chain. When intermediate reasoning text is available, it is used as evidence associated with the retrieved titles; otherwise, the script fetches passages for all unique retrieved titles from the retriever server.

The aggregated evidence is scored by the T5-based retrieval evaluator. Reliable evidence is refined, unreliable evidence triggers external web search, and ambiguous evidence combines internal refinement with web evidence.

```bash
python ./crag_pass1_retrieve.py \
  --predictions_dir ./predictions \
  --classifier_dir ./classifier \
  --crag_scripts_dir /path/to/crag/scripts \
  --evaluator_path /path/to/t5_crag_evaluator \
  --output_dir ./crag_outputs \
  --dataset hotpotqa \
  --model flan_t5_xl \
  --serper_key YOUR_SERPER_API_KEY \
  --retriever_host http://localhost \
  --retriever_port 8000 \
  --device cuda:0
```

The first pass writes:

```text
./crag_outputs/pass1_contexts_{dataset}_{model}.json
```

The second pass generates answers from the CRAG-processed contexts and compares the results with the original Adaptive-RAG predictions.

```bash
python ./crag_pass2_generate.py \
  --contexts_file ./crag_outputs/pass1_contexts_hotpotqa_flan_t5_xl.json \
  --predictions_dir ./predictions \
  --output_dir ./crag_outputs \
  --dataset hotpotqa \
  --model flan_t5_xl \
  --llm_port 8010
```

The second pass writes:

```text
./crag_outputs/crag_pred_{dataset}_{model}.json
./crag_outputs/results_{dataset}_{model}.json
```

The result file reports EM, F1, and answer accuracy for both the original Adaptive-RAG predictions and the CRAG-enhanced predictions.

## Acknowledgements

This project builds on the Adaptive-RAG codebase and uses CRAG-style retrieval evaluation, knowledge refinement, and web evidence correction.
