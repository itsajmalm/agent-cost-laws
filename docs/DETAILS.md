# Details

This is the full reference for the code behind Sect. 5 of *From Generation to Agency: A Unified Foundation, Inference Cost Laws and Trajectory Evidence for Resource-Aware Agentic AI*.

- [1. What is tested](#1-what-is-tested)
- [2. Data](#2-data)
- [3. Pipeline](#3-pipeline)
- [4. Method](#4-method)
- [5. Outputs](#5-outputs)
- [6. Where each paper number comes from](#6-where-each-paper-number-comes-from)
- [7. Options](#7-options)
- [8. Reproducibility](#8-reproducibility)
- [9. Limitations](#9-limitations)

---

## 1. What is tested

At step $t$ an agent reads a prompt of $I_t = s + (t-1)\delta$ tokens. Here $s$ is the fixed part (system prompt, tools, goal) and $\delta$ is the history added per step.

| Claim (paper) | Statement | Test here |
|---|---|---|
| Prop. 1 | Episode input $I(T) = sT + \delta T(T-1)/2 = \Theta(T^2)$ | Quadratic vs. constant-per-step fit, in-sample and held-out |
| Prop. 1 | Elasticity $\varepsilon(T) = \frac{s+\delta(T-1/2)}{s+\delta(T-1)/2}$ | Compared with the measured log–log slope of $I$ on $T$ |
| Prop. 2 | Attention dominates prefill above $c^\star \approx 12d$ tokens | Share of calls with prompts above 32k / 50k / 100k tokens |
| Prop. 4 | Caching price $\kappa_{\text{eff}} = \kappa + q(1-\kappa)$ | Observed cache reads vs. ideal append-only caching |
| Sect. 4 | Bounded memory $W$ makes cost $\Theta(T)$ | Replay of logged prompts with a cap of $s+W$ |
| Eq. (4) | Escalate only if $p_{k+1}/p_k > C_{k+1}/C_k$ | Pairs of runs that differ in agency level or reasoning effort |

## 2. Data

The source is the **Holistic Agent Leaderboard (HAL)** traces (Kapoor et al., ICLR 2026) at `huggingface.co/datasets/agent-evals/hal_traces`.

Each trace is an encrypted zip that holds every model call (W&B Weave log) with its token usage, plus HAL's accuracy and cost for the run.

The 49 runs in `data/runs.txt`:

| Benchmark | Scaffold | Agency | Runs |
|---|---|---|---|
| τ-bench airline | tool-calling | L2 | 12 |
| SWE-bench Verified Mini | HAL generalist | L2 | 5 |
| AssistantBench | HAL generalist | L2 | 10 |
| SciCode | zero-shot | L1 | 10 |
| SciCode | tool-calling | L2 | 9 |
| SciCode | HAL generalist | L2 | 3 |

There are nine models: Claude 3.7 Sonnet, Claude Opus 4.1, GPT-4.1, GPT-5, o3, o4-mini, DeepSeek V3, DeepSeek R1 and Gemini 2.0 Flash. Some runs use low or high reasoning effort.

After filtering: **2,628 trajectories, 46,005 agent calls, 362M input tokens, 35M output tokens.**

## 3. Pipeline

```
data/runs.txt ──► 1 extract ──► cache/rows/*.csv, cache/runs/*.json
                                   │
                  2 analyze  ◄─────┘──► results/*.csv, summary.json
                  3 escalate ◄── runs.csv ──► results/escalation.csv
                  4 figures  ◄── calls + runs.csv ──► results/figure_data.tex
```

| Step | Module | Does |
|---|---|---|
| 1 | `agentcost/extract.py` | Downloads each zip, decrypts it in memory (PBKDF2-SHA256 with 480k iterations, then Fernet, using HAL's published password), keeps leaf model calls, writes one CSV per run |
| 2 | `agentcost/analyze.py` | Builds trajectories and runs every test in §1 |
| 3 | `agentcost/escalate.py` | Applies the escalation rule to run pairs |
| 4 | `agentcost/figures.py` | Writes pgfplots coordinates for Fig. 2 |

Step 1 is cached: a run is skipped if `cache/runs/<run>.json` already exists.

## 4. Method

**Leaf calls.** A call counts only if it reports token usage. If a child call logs the same usage (a litellm wrapper), the parent is dropped, so nothing is counted twice.

**Token fields.** OpenAI style: `prompt_tokens` (incl. cached), `completion_tokens`, `cached_tokens`, `reasoning_tokens`. Anthropic style: `input_tokens + cache_read + cache_write`. Both are normalised to `prompt, completion, cache_read, cache_write, reasoning`.

**Agent calls.** Calls by the agent's own model only. This excludes τ-bench's simulated user (gpt-4o).

**Trajectory.** A trajectory is the calls of one run and one task, sorted by `started_at`, with step index $t = 1..T$.

**Accuracy and cost.** These come from HAL. For AssistantBench, HAL's `average_score` is used. Cost per task is total cost divided by the number of tasks, and $\eta = \text{accuracy} / \text{cost per task}$.

**Analyses**

| Name | How | Output |
|---|---|---|
| Global form | Across trajectories, regress $I$ on $[T,\ T(T-1)/2]$ (quadratic) and on $T$ (flat); compare $R^2$ | `global_form.csv` |
| Held-out | Fit $s,\delta$ on the first $\lceil T/2\rceil$ steps; predict the summed prompt of the rest; flat baseline = mean first-half prompt; trajectories with $T\ge 6$ | `heldout*.csv` |
| Exponent | OLS slope of $\log I$ on $\log T$ ($T\ge2$); 95% CI from 500 bootstrap resamples, seed 0 | `exponents.csv` |
| Per-trajectory fit | OLS $I_t = s + (t-1)\delta$ per trajectory ($T\ge4$) | `fits.csv`, `eq2_fit.csv` |
| Counterfactual | Bounded memory: $\sum_t \min(I_t, I_1+W)$ for $W$ = 4k / 8k / 16k. Ideal caching: new tokens are $\max(0, I_t-I_{t-1})$ and the rest cost $\kappa=0.1$. Observed caching uses the logged `cache_read` at the same $\kappa$ | `counterfactual*.csv` |
| Runs | Accuracy, cost, tokens, input share, $\eta$ per run | `runs.csv` |
| Escalation | SciCode zero-shot → tool-calling / generalist (same model and effort); effort low → default → high (same benchmark, scaffold and model) | `escalation.csv` |

## 5. Outputs

| File | One row per | Key columns |
|---|---|---|
| `summary.json` | dataset | `n_runs`, `n_trajectories`, `n_agent_calls`, token totals, all summaries |
| `runs.csv` | run | `model`, `effort`, `accuracy`, `cost_per_task`, `eta`, `tokens_per_task`, `input_share` |
| `tasks.csv` | trajectory | `T`, `I` (input), `O` (output), `R` (reasoning), `C` (cache read) |
| `global_form.csv` | benchmark × scaffold | `s_hat`, `delta_hat`, `r2_eq2`, `r2_linear` |
| `heldout_summary.csv` | benchmark × scaffold | `med_err_growth`, `med_err_flat` |
| `exponents.csv` | benchmark × scaffold | `exponent`, `ci_lo`, `ci_hi`, `median_T`, `p95_T` |
| `counterfactual_summary.csv` | benchmark × scaffold | `save_W4k/8k/16k`, `save_cache_ideal`, `save_cache_obs` |
| `escalation.csv` | run pair | `p_ratio`, `c_ratio`, `tok_ratio`, `eta_up` |
| `figure_data.tex` | figure series | `\data<name>`, `\pts<bench><scaffold>` |

## 6. Where each paper number comes from

| Paper | Source |
|---|---|
| Table 2: $n$, $\hat s$, $\hat\delta$, $R^2$ | `global_form.csv` |
| Table 2: $T$ (p95) and $\hat\varepsilon$ [CI] | `exponents.csv` |
| Table 2: $\varepsilon$ | Prop. 1 at `median_T` with `s_hat`, `delta_hat` |
| Table 2: held-out | `heldout_summary.csv` |
| Table 2: cache and $W$ | `counterfactual_summary.csv` (`save_cache_obs` / `save_cache_ideal`, `save_W8k`) |
| Fig. 2a | `figure_data.tex` → `\datatau`, `\dataswe`, `\dataweb`, `\datascizero` |
| Fig. 2b | `figure_data.tex` → `\pts scicode *` |
| Finding 2: 0.4% of calls > 50k | agent calls with `prompt > 50000` |
| Finding 4: 10 of 12 and 4 of 11 | `escalation.csv` (`kind`, `eta_up`) |
| Table 3 example | `tasks.csv` and `runs.csv`, run `swebench_verified_mini_hal_generalist_agent_claude37sonnet20250219_1744644286` |
| Totals (2,628 / 46,005 / 362M) | `summary.json` |

## 7. Options

| Flag / variable | Effect |
|---|---|
| `--runs FILE` | Use another run list |
| `--skip-download` | Analyse what is already in `cache/` |
| `-v` | Print result tables |
| `AGENTCOST_CACHE` | Cache location (default `./cache`) |
| `AGENTCOST_RESULTS` | Results location (default `./results`) |

Disk use: about 3.5 GB of zips in `cache/raw`, plus 11 MB of extracted rows. Raw traces are never committed.

## 8. Reproducibility

- The pipeline is deterministic: runs are read in sorted order and the bootstrap seed is fixed.
- Outputs are written with LF line endings and read back with exact float round-trips, so they are byte-identical across operating systems and pandas versions.
- Running `python run.py` from a fresh clone reproduces `results/` byte for byte, and `git status` stays clean.
- Tested with Python 3.13, pandas 2.3 and 3.1, numpy 2.5, cryptography 46 and huggingface_hub 0.35.
- Use `--runs` for a smaller run list. If a subset has no comparable pairs, `escalation.csv` is empty.

## 9. Limitations

- **Observational.** The agents were not run here, so the prefix-invalidation rate $q$ is not varied directly.
- **Cost, not energy.** HAL logs tokens and dollars but not hardware or watts.
- **Small SciCode signal.** It has 65 problems and 0–9% accuracy, so individual escalation pairs are noisy.
- **Counterfactuals are token replays.** Bounded memory and ideal caching are computed on logged prompt sizes; their effect on accuracy is not measured.
- **Context resets.** SciCode L2 scaffolds reset context between subproblems, which lowers $\hat\delta$.
