# When Should an LLM Retrieve?
## Lightweight Active RAG for Scientific Claim Verification

Omid Ghadami — CS882, Module 8, final individual project

This archive contains the inference code, data/checkpoint setup, recorded compact
evidence and analysis scripts. The full online model evaluation was completed on
Wahab; the CPU replay below reproduces the report's paired statistics from the
recorded results without downloading model weights. Model weights and the full
raw SciFact dataset are not redistributed in this archive.

### 1. Reproduce the reported analysis (CPU, no download)

Extract the archive and run from the extracted directory:

```bash
python -m pip install numpy
python analyze_export.py evidence/observed_final.json evidence/recomputed.json
python retrieval_budget.py --source evidence/module5_budgets.json
```

The first command after installation validates the 300 gold/three-prediction
tuples, every accuracy and class F1 value, retrieval counts and route counts,
then computes 2,000 paired bootstrap replicates and 1,000 matched-rate random
allocations. It recomputes the timing means from three recorded repeat averages.
The output should match evidence/final_evidence.json (minor floating-point or
library-version variation is possible). Expected main metrics:

| Condition | Accuracy | Macro-F1 | Retrievals of 300 | Mean repeated time (s) |
|---|---:|---:|---:|---:|
| No Retrieval | 0.4433 | 0.4281 | 0 | 0.1408 |
| Standard RAG | 0.6967 | 0.6677 | 300 | 1.2544 |
| Active RAG | 0.5600 | 0.5461 | 133 | 0.5019 |

The evidence JSON was exported from the completed Wahab runs, not generated
from these table values. Each consecutive five-digit entry in `paired` is one
claim in ascending claim ID order: gold, claim-only prediction, standard
prediction, active prediction, and whether active retrieved (0/1). Label codes
are 0=SUPPORT, 1=CONTRADICT, 2=NOT_ENOUGH_INFO. Document-recall aggregates, examples,
and repeat-level timing means come from the full run files. This compact export
does not contain the full raw per-request timing and document-ID logs.

### 2. Recreate inputs and the full GPU experiment

Public data: [SciFact](https://github.com/allenai/scifact), official data release
<https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz>.
See the originating repository for terms and attribution. It contains 5,183
abstracts, 809 training claims, and 300 development claims. No official test
labels were used. The model cards and exact checkpoint revisions are:

- [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct),
  `a09a35458c702b33eeacc393d103063234e8bc28`
- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2),
  `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`

Reference environment: ODU Wahab `transformers/4.44.2` container, PyTorch
2.0.1+cu117, four allocated NVIDIA Tesla V100-SXM2-16GB GPUs per final job,
8 CPU threads, 64 GB host RAM. Python 3.10+ and CUDA-capable PyTorch are
recommended elsewhere. Install compatible CUDA-enabled PyTorch for your
driver first, followed by transformers==4.44.2, accelerate, huggingface_hub,
safetensors and numpy. A single GPU with sufficient memory or equivalent
model sharding can run the evaluation, but latency is hardware-specific.
The reference run used FP32, eager attention, no TensorFloat-32, batch size 1,
and automatic device mapping with at most 76% of each GPU's memory allocated
as a model-placement limit. No model weights were fitted or fine-tuned.

Download on a network-enabled node. On Wahab, use the container command:

```bash
module load transformers/4.44.2
crun.transformers python prepare_inputs.py download
```

The download is approximately 15 GB for Qwen's checkpoint plus the retriever
and data. GPU jobs use the inputs locally. To rebuild the full dense index
(11,139 chunks in the original preparation), run inside a GPU allocation:

```bash
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
crun.transformers python prepare_inputs.py index
```

The cache contains chunk text, document mapping, embeddings and the configuration.
For an existing project, the original cache can be reused if the corpus and
checkpoint match. The portable wrapper updates model paths for the current
working directory. On other Linux GPU environments, replace
`crun.transformers python` with the appropriate Python command. GPU execution
requires a scheduled allocation; do not execute model inference on a shared
login node.

Then run the main and timing experiments in separate four-GPU allocations
with the same exported thread settings:

```bash
crun.transformers python run_wahab.py dev
crun.transformers python run_wahab.py timing
```

Example Slurm resources for the main run: partition `timed-gpu`, 4 GPUs,
8 CPUs, 64 GB RAM, and enough wall time to complete 300 claims and load model
shards; checkpoint loading depends on storage. For the timing job the recorded
limit was 25 minutes. Both scripts print a run directory, progress and a
completion message. The dev job saves 900 condition records, while the timing
job saves 270 records. The two output paths have timestamped names:
`results/module8_v100_dev_*` and `results/module8_v100_timing_*`.

On Dec 10, 2026, original Wahab jobs 8334173 and 8334196 completed:

- `results/module8_v100_dev_20261210_191905`
- `results/module8_v100_timing_20261210_193339`

The submitted runner source reflects those protocols; descriptive headers and
timing metadata have been clarified for readability. Source provenance is
recorded in each run's config. The historical raw logs remain in those
directories. Both final runs reused the Module 4 dense cache, not a newly
trained retriever. Minor numerical differences from rebuilding the cache
on a different GPU may change borderline predictions.

To export and recompute newly generated output, replace the timestamps in
these commands with your run directories:

```bash
python export_evidence.py results/module8_v100_dev_YYYYMMDD_HHMMSS results/module8_v100_timing_YYYYMMDD_HHMMSS evidence/new_export.json
python analyze_export.py evidence/new_export.json evidence/new_analysis.json
```

### 3. Design and prior calibration

The encoder splits the concatenated title and abstract into 220-token
windows, advancing 180 tokens. It mean-pools non-padding hidden states
and L2-normalizes vectors. Query and cached document vectors use exact
cosine search in NumPy. Search returns three distinct documents; classifier
context is restricted to the first 384 Qwen tokens of each title and abstract.
Qwen receives the system instruction in `prepare_inputs.py` and selects
the largest softmax score over the three single-token labels A/B/C.
This softmax is restricted to those three letters, not all vocabulary.

The initial Module 4 pilot used 15 balanced training examples selected with
seed 42. The earlier Module 5 experiment excluded them from two balanced
training subsets (60 each). It drew 40 claims per class, allocated 20 to
calibration and 20 to progress, and exhausted the candidate cutoffs
`0, .5, .7, .8, .9, .95, .99, .995, .999, .9995, .9999, 1.000001`.
The last cutoff is an implementation sentinel for "always retrieve."
The historical sweep can be recomputed with `module5_calibration.py`
via `python run_wahab.py calibration` (the reference Module 5 hardware was
an A100; the supplied calibration runner supports the four-GPU setup).
The saved empirical calibration sweep is included so that a new GPU run is
not required to check the chosen cutoff. The budget selector yields 0.995
for a maximum of 30 calls among the 60 calibration claims, achieving 29
calls and macro-F1 0.6508. The cutoff is frozen for the final development
experiments regardless of observed development quality.

The dev job evaluates all 300 official labeled development claims in ascending
claim ID order and shuffles condition order using seed 43. The timing job
uses seed 44 to select 30 fixed claims and to independently shuffle their
order in each repeat, while condition order uses seed 43. Warmup precedes
measurement. All visible GPUs are synchronized before and after each timed
request. Clock time includes tokenization, query encoding and exact search
when triggered, plus all classifier passes. It excludes queue, model loading,
index building, and warmup.

Each full job writes config.json, progress_predictions.jsonl, summary.json,
and report_evidence.json. The JSONL records gold, predicted labels, model
scores, retrieved document IDs, recall, model passes, tokens and wall time.
The timing run's claims repeat by design; do not interpret its summary as
an independent 90-claim quality evaluation.

### 4. Metrics and scope

Accuracy is exact label agreement; F1 is the harmonic mean of precision and
recall. Macro-F1 equally averages the three per-label scores. Document
Recall@3, averaged only over claims with annotated evidence, is the fraction of
gold evidence abstracts among the three retrieved documents. End-to-end
recall counts skipped evidence-bearing cases as zero; conditional recall
considers only evidence-bearing cases where search was triggered. It does
not measure sentence-level evidence coverage.

The paired 95% percentile intervals resample claims within gold labels
2,000 times (NumPy random seed 142). The random control replays observed
claim-only and standard predictions on 1,000 random sets of exactly 133
claims (seed 242), matching the active call count. It has no measured online
time. The active online outputs matched this deterministic routing replay on
all 300 claims. The random allocation range is not a confidence interval
on a new population. The timing sample is 30 claims over three repeats,
not 90 independent claims. All experiments use a single frozen classifier
and benchmark; no claims of calibrated probabilities or test-set performance
are made.

This project is an inference-only, claim-level adaptation of uncertainty-guided
retrieval, not a reproduction of FLARE or Self-RAG training. See the PDF for
the complete scientific discussion and citations.
