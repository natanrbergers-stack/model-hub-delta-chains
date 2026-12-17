# Delta chains for model hubs

**Which model should each model be stored against?** An operations research look at delta storage for families of fine-tuned LLMs.

Model hubs like Hugging Face now store hundreds of petabytes of LLMs, and most of it is fine-tuned variants that differ only slightly from a base model. Recent systems work stores a model as a compressed XOR difference ("delta") against a similar model, which cuts storage by half or more ([ZipLLM](https://arxiv.org/abs/2505.06252), NSDI '26; [TensorDex](https://arxiv.org/abs/2604.17104), SOSP '26, [code](https://github.com/ds2-lab/TensorDex); earlier preprint versions were titled TensorHub). TensorDex stores base tensors in full and every other tensor as a delta against a base, and frames choosing the bases as a facility location problem.

This repo asks how much more you save if a model may reference another model that is itself stored as a delta, as long as no model needs more than *L* deltas to rebuild.

**Preliminary result** (125 models from the Qwen2.5-0.5B family, 8 sampled tensors each, each tensor planned separately): chains of up to 3 deltas save a further **5.0%** of storage compared with the optimal one-hop plan, and the gain is proven to be at most **5.9%**. Two levels already give about 4.3%. Choosing a base per tensor instead of per model adds only about 1.5%.

> This is one family of small models and sampled slices, not whole models. Treat it as a data point, not a general claim.

## The model

Models (or tensors) are nodes $1,\dots,n$, plus a virtual root $r$.

* $f_j$ = compressed size of model $j$ stored in full.
* $d_{ij}$ = compressed size of $w_i \oplus w_j$, the XOR of the two models' BF16 bit patterns. This is the cost of storing $j$ as a delta against $i$. XOR is lossless and symmetric.

A storage plan gives every model a parent: the root (stored in full) or another model. Rebuilding is only possible if every model's chain of parents reaches the root, so **a plan is a spanning arborescence rooted at $r$**. Its storage is the sum of the costs of the arcs it uses. A model's *level* is the number of deltas needed to rebuild it.

| Chain limit | Problem | How it is solved here |
|---|---|---|
| none | min-cost arborescence | Edmonds' algorithm (exact, polynomial). Also a **lower bound** for every limited case. |
| $L = 1$ (one hop) | uncapacitated facility location | strong MILP formulation, proven optimal in seconds |
| $L \ge 2$ | hop-constrained min-cost arborescence (NP-hard) | hop-indexed MILP (HiGHS), plus a local-search heuristic |

**Arc pruning.** An arc $i \to j$ with $d_{ij} \ge f_j$ is never needed: storing $j$ in full instead costs no more and only lowers the levels below $j$. These arcs are dropped (about 20% of them here).

**Hop-indexed formulation.** $z_{j,h} = 1$ if model $j$ sits at level $h$ ($h=0$: stored in full); $x_{a,h} = 1$ if arc $a=(i,j)$ is used with $j$ at level $h$.

```math
\begin{aligned}
\min\quad & \sum_j f_j\, z_{j,0} + \sum_{a,h} d_a\, x_{a,h} \\
\text{s.t.}\quad & \textstyle\sum_{h=0}^{L} z_{j,h} = 1 && \forall j \\
& z_{j,h} = \textstyle\sum_{a \text{ into } j} x_{a,h} && \forall j,\ h \ge 1 \\
& x_{(i,j),h} \le z_{i,h-1} && \forall (i,j),\ h \ge 1 \\
& x, z \in \{0,1\}
\end{aligned}
```

A parent always sits exactly one level lower than its child, so cycles are impossible without any big-M constraint. The linking constraint has the same strong per-arc form as facility location, so the LP relaxation is tight. With $L = 1$ the model reduces exactly to facility location.

**Why the formulation mattered.** A first version used depth variables with a big-M constraint (MTZ style), $u_j \ge u_i + 1 - (L+1)(1-x_{ij})$, with 15 candidate parents per model and a time limit. Its LP bound is weak, the solver timed out, and the chain gain came out at only 2.0–3.6%. The hop-indexed model on the same kind of data gives 5.0–5.9% with proven bounds.

**Heuristic.** Start from the optimal one-hop plan. Local search re-parents one model at a time within the chain limit, or stores it in full. Random kicks store a few models in full and re-optimize. It gets within about 1% of the MILP in about a second, and warm-starts the solver with `--solver highspy`.

Related OR work on the same storage-versus-rebuild trade-off for dataset versioning: [Bhattacherjee et al., VLDB 2015](https://arxiv.org/abs/1505.05211) and [Guo et al., 2024](https://arxiv.org/abs/2402.11741).

## Results

From [`results/plan_results.json`](results/plan_results.json). Sizes are compressed bytes of the sampled slices (8 tensors × 262,144 values per model), not whole models.

**Per tensor (each tensor picks its own base; identical tensors stored once):**

| Plan | MB | Proven lower bound | Saving vs best one-hop |
|---|---|---|---|
| Delta from declared parent | 156.58 | – | (one-hop saves 25.9% over this) |
| Best one-hop | 116.06 | 116.06 (optimal) | – |
| Chains ≤ 2 | 111.10 | 110.70 | 4.3–4.6% |
| Chains ≤ 3 | 110.36 | 109.18 | 4.9–5.9% |
| No chain limit | 109.18 | 109.18 (optimal) | 5.9% |

A longer local-search run on the same cost data found a chains ≤ 3 plan of 110.28 MB (5.0%), so the true optimum lies between 5.0% and 5.9%.

**Whole model (one base per model):** best one-hop 117.88 MB (optimal); chains ≤ 2 113.52 MB (3.7–5.3%); chains ≤ 3 113.15 MB (4.0–6.9%); no limit 109.77 MB.

### Checks

* The one-hop optimum was re-solved independently from the saved cost matrices and matched.
* The upper end of each range comes from Edmonds' algorithm, independent of the MILP.
* A separate heuristic search lands at 4.75–5.0% for chains ≤ 3, consistent with the MILP.
* The declared-parent plan reproduces the earlier scripts' figure.

## Running it

```bash
pip install -r requirements.txt
python hf_delta_plan.py                         # fetch slices, compute costs, solve (~20 min)
python hf_delta_plan.py --from-tensor-costs results/tensor_costs.npz   # re-solve the saved costs, no downloads
python hf_delta_plan.py --selftest              # synthetic model family, no network needed
```

Useful options: `--max-chain 3`, `--milp-seconds 60`, `--solver highspy` (warm start), `--knn K` (exact costs only for each model's K most similar candidates, for large families), `--blocks B` (sample B evenly spaced blocks per tensor instead of the first 256K values).

In Colab or Jupyter, paste the file into a cell and set `NOTEBOOK_ARGS` near the top for options. An optional `HF_TOKEN` environment variable raises Hugging Face rate limits. Slices are read with HTTP range requests, so no model is downloaded in full.

**Files**

* `hf_delta_plan.py`: fetching, cost matrices, all solvers and the report.
* `selection.json`: the 130 model ids with lineage category and declared parents (5 had no readable safetensors weights at run time, leaving 125).
* `results/tensor_costs.npz`: per-tensor cost matrices (`full`, `delta`, `reps`, `ids`), so anyone can re-solve without downloading.
* `results/plan_results.json`: every plan, bound and timing from the run above.

## Caveats

* One family (Qwen2.5-0.5B), picked to cover each lineage category, which may overrepresent chains. A whole-hub metadata check found that about 46% of derived-model storage has more than one plausible base, so the situation is common, but other families still need testing.
* Each tensor is sampled from its first 256K values (`--blocks` exists to check for bias from this).
* Costs use zstd on byte-split XOR deltas, not ZipLLM's BitX coder; absolute sizes will differ, the relative comparison should be close.
* Rebuild cost is measured as chain length only, not bytes read or download popularity.
* The `--knn` pruning has only been tested on synthetic data.
* Not peer-reviewed.

## Disclosure

The code was written with Claude (Anthropic). Results were cross-checked with independent methods (exact MILP, Edmonds lower bound, local search) as described above.

## License

MIT, see [LICENSE](LICENSE).
