# When Should an LLM Retrieve?
### Lightweight Active RAG for Scientific Claim Verification

**Omid Ghadami** · CS882 Final Project (individual)

📄 Full report: [`report/Omid_Ghadami_CS882_Final_Project_Report.pdf`](report/Omid_Ghadami_CS882_Final_Project_Report.pdf) · 💻 Code & reproduction guide: [`code/`](code/) · 📊 Figures: [`figures/`](figures/)

---

## TL;DR

Retrieval-augmented generation (RAG) usually searches for evidence on **every** input. This project asks whether a frozen LLM's own confidence can decide **when** retrieval is worth it. On all 300 official SciFact development claims, with Qwen2.5-7B-Instruct as a frozen classifier:

| | Accuracy | Macro-F1 | Retrievals / 300 | Seconds / claim |
|---|---:|---:|---:|---:|
| No Retrieval (claim only) | 44.3% | 0.428 | 0 | 0.141 |
| Standard RAG (always retrieve) | **69.7%** | **0.668** | 300 | 1.254 |
| **Active RAG** (confidence gate) | 56.0% | 0.546 | 133 | **0.502** |

- The confidence gate cut retrieval calls by **55.7%** and latency by **60%** relative to Standard RAG...
- ...but it cost **0.122 macro-F1** (95% CI [−0.175, −0.066]).
- A *random* gate making the same number of calls scores 0.535 on average, only 0.011 below the confidence gate. Most of the gate's value is **saved work**; confidence does not reliably pick out the claims that need evidence.

![Quality and latency of the three policies](figures/fig1_quality_vs_cost.png)

---

## 1. Motivation

A scientific claim can sound plausible while contradicting the studies it refers to. When asked to judge such a claim, an LLM may answer from pretraining patterns even if it has never seen the relevant abstract. Scientific claim verification makes the evidence requirement explicit: given the literature, is the claim **Supported**, **Contradicted**, or is there **Not Enough Information (NEI)**?

RAG puts potentially relevant documents in the model's input. Extra passages can supply a missing fact or qualify a finding, but they can also distract the model or miss the key sentence. Standard RAG pays the search and long-context cost on every claim. If some claims are already handled well, or need evidence that search is unlikely to find, a **selective** policy could save that work. The challenge is spotting those cases *before* paying for the search.

**Research questions**

1. Does a confidence gate give a useful trade-off between verification quality and processing cost?
2. Does confidence choose *better* claims to retrieve for than random selection at the same call budget?

The gate is deliberately cheap: no extra trained model. That also exposes a testable failure mode. Confidence says how strongly the model favors a label, so a **wrong but confident** prediction never receives evidence.

## 2. Method

Three inference policies share the same frozen retriever and classifier:

| Policy | What it does |
|---|---|
| **No Retrieval** | Score the claim alone (1 classifier pass). |
| **Standard RAG** | Always retrieve top-3 abstracts, then score once (1 longer pass). |
| **Active RAG** | Score the claim alone; if the top normalized label score is **< 0.995**, retrieve and re-score (1 or 2 passes). |

```
claim ──► Qwen2.5-7B (claim only) ──► max softmax(A,B,C) ≥ 0.995 ? ──yes──► answer
                                              │ no
                                              ▼
                          MiniLM dense search → top-3 abstracts → Qwen2.5-7B (claim + evidence) ──► answer
```

**Retriever.** [`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) encodes title + abstract in overlapping 220-token windows (stride 180), mean-pools non-padding states and L2-normalizes. Exact cosine search over 11,139 chunks returns the top **3 distinct abstracts**, each capped at **384 classifier tokens**.

**Classifier.** [`Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) is instructed to map the three labels to the letters A/B/C. The next-token logits of those three letters are softmax-normalized and the arg-max is the prediction. The max score is a confidence *score*, not a calibrated probability. **No weights were trained or fine-tuned.**

**Choosing the gate (frozen before evaluation).** On a disjoint, balanced set of **60 training claims** (20 per label), I swept cutoffs from 0 to "always retrieve". Under a **50% budget** (≤ 30 calls), the best macro-F1 came from cutoff **0.995** (29 calls, macro-F1 0.651). This cutoff was then frozen for the development run. The development retrieval rate (44.3%) is an *outcome*, not a tuned value.

![Calibration sweep](figures/fig3_calibration_sweep.png)

## 3. Experimental setup

| Item | Setting |
|---|---|
| Benchmark | [SciFact](https://github.com/allenai/scifact) [1]: 5,183-abstract corpus; all **300 official dev claims** (124 Support / 64 Contradict / 112 NEI); claims without annotated evidence → NEI. Official test labels never used. |
| Calibration data | 60 balanced training claims, disjoint from evaluation |
| Classifier | Qwen2.5-7B-Instruct, rev. `a09a354`, FP32, eager attention, batch size 1 |
| Retriever | all-MiniLM-L6-v2, rev. `1110a24`; exact NumPy cosine search |
| Hardware | ODU Wahab cluster, 4 × Tesla V100-SXM2-16GB, Transformers 4.44.2, PyTorch 2.0.1 |
| Metrics | Accuracy; per-label and macro-F1; Document Recall@3 (end-to-end and conditional on retrieval) |
| Uncertainty | 2,000 paired bootstrap resamples stratified by gold label; random-gate control with 1,000 random sets of exactly 133 retrievals |
| Latency | 30 fixed dev claims × 3 shuffled repeats (90 timed requests per policy). Includes tokenization, query encoding/search when triggered and all classifier passes; excludes model loading, index build, queueing and warm-up |
| Seeds | 42 (pilot), 43 (condition order), 44 (timing sample), 142 (bootstrap), 242 (random control) |

## 4. Results

### 4.1 Quality per label and evidence coverage

| Method | Support F1 | Contradict F1 | NEI F1 | Recall@3 (all) | Recall@3 (when retrieved) |
|---|---:|---:|---:|---:|---:|
| No Retrieval | 0.522 | 0.365 | 0.397 | 0.000 | n/a |
| Standard RAG | 0.761 | 0.537 | 0.705 | 0.832 | 0.832 |
| Active RAG | 0.627 | 0.491 | 0.521 | 0.367 | 0.842 |

Always retrieving helped every label, most of all **NEI**. When Active RAG did search, it found 84% of the annotated abstracts. Counting skipped claims as zero, coverage drops to 37%, so the conditional number hides a large coverage loss.

![Per-label F1](figures/fig2_per_label_f1.png)

### 4.2 Is confidence better than chance?

| Comparison | Macro-F1 | 95% interval / range |
|---|---:|---:|
| Active − Standard RAG | −0.122 | [−0.175, −0.066] |
| Active − No Retrieval | +0.118 | [+0.063, +0.172] |
| Random gate, 133 calls (mean) | 0.535 | [0.494, 0.572] |

The paired interval against Standard RAG stays below zero. **27.7%** of random allocations with the same call count matched or beat the confidence gate.

![Random-gate control](figures/fig4_random_control.png)

### 4.3 Latency

| Method | Repeat 1 | Repeat 2 | Repeat 3 | Mean (s/claim) |
|---|---:|---:|---:|---:|
| No Retrieval | 0.140 | 0.141 | 0.141 | 0.141 |
| Standard RAG | 1.251 | 1.255 | 1.258 | 1.254 |
| Active RAG | 0.500 | 0.503 | 0.503 | 0.502 |

Active RAG always pays for a short claim-only pass, and adds search plus a second pass only when it retrieves (1.44 passes per claim on average). Standard RAG makes one pass, but that pass is long. Averaged over the 300 claims, Active RAG processed **558 prompt tokens per claim vs. 1,036** for Standard RAG.

### 4.4 Where the gate helps and hurts

Compared with claim-only answers, retrieval **fixed 101 errors** and **broke 25 correct answers**. The gate retrieved for 48 of the fixable claims and skipped 53. Of the 25 claims retrieval would break, it retrieved for 13 and skipped 12.

![Routing outcomes](figures/fig5_routing_outcomes.png)

| Case | Claim (abridged) | Gold | Claim-only | Standard | Active |
|---|---|---|---|---|---|
| Retrieved & fixed (48) | High microerythrocyte count raises vulnerability to severe anemia in homozygous α+-thalassemia… | Contradict | NEI | Contradict | Contradict |
| Skipped a fix (53) | Vitamin B12 deficiency increases blood levels of homocysteine. | NEI | Support | NEI | Support |
| Retrieved & broke (13) | 1,000 Genomes project enables mapping of rare variants with larger penetrance effects… | Support | Support | Contradict | Contradict |

The vitamin B12 claim shows the overconfidence failure: the model's initial score was nearly 1.0, so it never looked up evidence, but the benchmark label disagrees. (Gold NEI means that SciFact holds no annotated evidence for the claim. It says nothing about whether the claim is true in the world.)

## 5. Discussion

The key distinction is between *whether evidence helps* and *whether the gate knows when it will help*. Evidence clearly helps: +0.240 macro-F1 from always retrieving. The confidence gate recovers about half of that gain (+0.118 over claim-only, −0.122 vs. always retrieving), but beats a matched random gate by only 0.011. **Its main demonstrated value is saving compute, not identifying the claims that need evidence.** I would not use the faster policy for high-stakes verification without an explicit quality target: the time saving is large, and so are the extra errors.

Context and earlier results:

- On the 60-claim training subset from the mid-project stage, the numbers were higher (macro-F1 0.512 without retrieval and 0.728 with it). The drop on the held-out set shows why held-out evaluation matters. The two sets differ in composition, so the gap is not a controlled estimate.
- **FLARE** [3] triggers retrieval from low-probability tokens in a draft sentence during long-form generation. Here the system makes one claim-level decision and the query is always the original claim. That avoids generating queries, but it gives up FLARE's ability to ask about a specific uncertain span.
- **Self-RAG** [4] *trains* the model to decide when to retrieve. This project isolates an inference-only rule under a frozen classifier and a fixed budget, which makes it easier to examine.
- The results agree with known calibration problems of modern networks [5]: a high normalized score can sit on a wrong label.

## 6. Limitations and future work

- One benchmark, one corpus, one frozen model. The calibration budget came from a small balanced training subset whose label mix differs from dev.
- The claim-level bootstrap conditions on the current label mix. Claims may share source documents.
- Recall@3 counts documents. It cannot show that the rationale sentences survived the 384-token cap, or that the classifier used them.
- Timing covers batch size 1 with a pre-loaded model on one cluster. It leaves out queueing, startup and concurrent requests.
- **Next steps:** compare the confidence gate with score-margin and retrieval-similarity gates at matched budgets. Measure sentence-level rationale coverage in the actual prompt, and time larger batches. Longer term: test other scientific domains, and learn a gate that predicts whether retrieval will *improve* the answer.

---

## Repository structure

```
.
├── README.md                  ← this summary
├── report/
│   └── Omid_Ghadami_CS882_Final_Project_Report.pdf
├── figures/                   ← generated by code/plot_results.py
└── code/
    ├── README.md              ← detailed reproduction guide (GPU + CPU)
    ├── requirements.txt
    ├── prepare_inputs.py      ← download SciFact/checkpoints, build dense index
    ├── run_wahab.py           ← entry point: dev | timing | calibration
    ├── module5_calibration.py ← confidence-cutoff sweep on 60 training claims
    ├── module8_v100_dev.py    ← main 300-claim dev evaluation (3 policies)
    ├── module8_v100_timing.py ← repeated latency study
    ├── export_evidence.py     ← compact export of raw run directories
    ├── analyze_export.py      ← CPU re-validation, bootstrap, random control
    ├── retrieval_budget.py    ← budget → threshold selection table
    ├── plot_results.py        ← draws the figures in figures/
    └── evidence/              ← recorded results from the Wahab runs
```

## Quick start

**Reproduce every reported statistic and figure on CPU** (no model download):

```bash
cd code
pip install numpy matplotlib
python analyze_export.py evidence/observed_final.json evidence/recomputed.json
python retrieval_budget.py --source evidence/module5_budgets.json
python plot_results.py --out ../figures
```

`evidence/observed_final.json` stores the 300 paired predictions (gold, claim-only, standard, active, gate decision) exported from the GPU runs. `analyze_export.py` checks every metric against them and recomputes the bootstrap and random-gate statistics.

**Re-run the full GPU experiment** (about 15 GB of downloads):

```bash
cd code
python prepare_inputs.py download
python prepare_inputs.py index
python run_wahab.py dev       # 300 claims × 3 policies
python run_wahab.py timing    # 30 claims × 3 repeats × 3 policies
```

On ODU Wahab these commands are prefixed with `crun.transformers` inside a `module load transformers/4.44.2` container. `run_wahab.py` and `prepare_inputs.py` use the current directory as the project root (or `--root <dir>`). See [`code/README.md`](code/README.md) for exact checkpoint revisions, Slurm resources, seeds and export commands. Model weights and the raw SciFact data are not redistributed here.

## References

1. Wadden, D., Lin, S., Lo, K., Wang, L. L., van Zuylen, M., Cohan, A., and Hajishirzi, H. (2020). **Fact or Fiction: Verifying Scientific Claims.** EMNLP. <https://aclanthology.org/2020.emnlp-main.609/>
2. Lewis, P., et al. (2020). **Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.** NeurIPS. <https://arxiv.org/abs/2005.11401>
3. Jiang, Z., Xu, F. F., Gao, L., Sun, Z., Liu, Q., Dwivedi-Yu, J., Yang, Y., Callan, J., and Neubig, G. (2023). **Active Retrieval Augmented Generation (FLARE).** EMNLP. <https://aclanthology.org/2023.emnlp-main.495/>
4. Asai, A., Wu, Z., Wang, Y., Sil, A., and Hajishirzi, H. (2024). **Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection.** ICLR. <https://arxiv.org/abs/2310.11511>
5. Guo, C., Pleiss, G., Sun, Y., and Weinberger, K. Q. (2017). **On Calibration of Modern Neural Networks.** ICML. <https://arxiv.org/abs/1706.04599>
6. Reimers, N., and Gurevych, I. (2019). **Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.** EMNLP-IJCNLP. <https://arxiv.org/abs/1908.10084>
7. Yang, A., et al. (2024). **Qwen2.5 Technical Report.** arXiv:2412.15115. <https://arxiv.org/abs/2412.15115>

## Citation

```bibtex
@misc{ghadami2026activerag,
  author = {Omid Ghadami},
  title  = {When Should an LLM Retrieve? Lightweight Active RAG for Scientific Claim Verification},
  year   = {2026},
  note   = {CS882 Final Project},
  howpublished = {\url{https://github.com/OmidGhadami95/active-rag-scifact}}
}
```
