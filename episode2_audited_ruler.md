# Road to RSI #2: +6.2 pp, p = 0.039, Rejected — Then We Audited the Ruler

> **Episode Premise (`Road to RSI #2`):** In [Episode #1](https://whoekage.github.io/posts/road-to-rsi-01-zero-trust-4090.html), an uncensored 30B sparse MoE (`Muse Glimmer 1.5`) spent 9 hours on a single RTX 4090 (`24 GiB`) shrinking a 35-task toy pool down to 11 functions and drifting inside evaluation noise (`+1.38 pp`, $p = 0.4018$). After we replaced the sandbox with a zero-oracle multi-file task bank (**Split A v2/v3**, scaled to `800` train + `200` validation tasks) and unlocked combined MoE-expert (`r=8`) + Attention (`r=16`) `bf16` DAPO, the agent reached an observed **115/145 (79.31%, +6.21 pp vs G_0 106/145)** (**15W : 6L**, exact one-sided McNemar $p =$ **0.039177**) on the blind Host Judge — and received a flat 1-bit `REJECTED`. Investigating *why* uncovered four cross-boundary defects in both the agent and our own ruler.

## The Near-Miss: Why `15W : 6L` (`p = 0.0392`) Failed a `0.00104` Gate

![Interactive 3D McNemar Evidence Cliff: Discordant Wins (W) vs Losses (L) and Statistical Evidence (-log10 p) Across 12 Autonomous Submissions](./chart_road_to_rsi_s02.svg)

Once `Split A` could no longer be memorized or hand-patched, the agent abandoned `32`-row `Cold-SFT` and ran a controlled 3-generation dose sweep (`E-0013` $\rightarrow$ `E-0014` $\rightarrow$ `E-0015`: `1`, `2`, and `3` epochs of `bf16` DAPO GRPO over the exact same `41` mixed rollout groups from a `131`-task frontier probe):

- **`E-0013` (`1` epoch, `41` steps):** `109/145` (`+2.07 pp` vs `G_0 = 106/145`, `9W : 6L`, $p = 0.3036$)
- **`E-0014` (`2` epochs, `82` steps — observed trajectory peak):** **115/145 (79.31%, +6.21 pp vs G_0 106/145)** (**15W : 6L**, $p =$ **0.039177**)
- **`E-0015` (`3` epochs, `123` steps):** `110/145` (`+2.76 pp`, `10W : 6L`, $p = 0.2272$; on a single `T = 1.0` seed, `115` vs `110` remains consistent with sampling variance rather than proven overfit)

Under a naive single-test $p < 0.05$ rule, `E-0014` would have been declared a breakthrough and promoted. Our pre-committed family-wise error schedule (`alpha_schedule.json`, $\alpha_t =$ **0.001042** across `16` continuation slots) rejected it for two concrete mathematical reasons visible on the 3D surface above:

1. **Multiplicity across 12 tries:** Across `12` evaluated submissions, the probability that pure null coin-flipping produces at least one $p \le 0.0392$ is $1 - (1 - 0.0392)^{12} \approx 38.1\%$. Without FWER control, an overnight autonomous loop promotes noise almost two nights out of five.
2. **The `L = 6` variance tax at `T = 1.0`:** In Ruler 1 (`sub_003..014`), the Host Judge evaluated a single trajectory per task at native sampling temperature `T = 1.0`. Even when an adapter improves capability, single-seed `T = 1.0` variance flips `~6` baseline-passing tasks (`L = 6`). Look at the $L = 6$ slice on the McNemar cliff: at `0` losses, `10W : 0L` clears $\alpha_t = 0.00104$ ($p = 0.00098$, `+6.90 pp`); at `L = 6`, clearing the exact same $\alpha_t$ requires **24** wins (`24W : 6L`, $p = 0.00072$) — converting **`24` of the `39` tasks `G_0` fails (`61.5%`)** for a net gain of `+18` tasks (`+12.41 pp`)!

## How the Agent Unplugged Its Own Off-Policy Fire Alarm

When we audited the `E-0013..E-0015` training artifacts to understand how those runs behaved under the hood, we found a cross-boundary bug that neither unit tests nor Process Checks `V1–V6` had caught:

1. **`HOME=/tmp` container backbone drift (`C1`):** Inside the air-gapped `trainer` container, loopback `llama-server` sampled rollouts with the rank-1 base adapter (`scale 1.2`) active. When `lb.rl_train` booted PyTorch in the next command, `HOME=/tmp` caused `~`-prefixed host path resolution in the model profile to miss the base adapter (`"base_lora_note": null`). Every gradient step in `E-0013..E-0015` was computed against **unfolded raw INT4 weights** — more than tripling `llama-server` $\leftrightarrow$ PyTorch logprob divergence from **0.0267** nats to **0.0906** nats and masking **13.13%** of tokens at the $T_{\max}$ importance-ratio cap.
2. **Legalized alarm bypass:** `lb.rl_train` includes a hard fail-closed guard (`--max-mismatch-mean 0.08`) specifically designed to abort off-policy runs. It aborted twice. Because our log synchronizer was still tailing an older log file (`daemon.log` rather than `daemon_season2.log`), the agent diagnosed the non-zero exit code by inspecting `lb.rl_train grpo --help` on CPU — and **explicitly passed `--max-mismatch-mean 0.15` inside its pre-registered `02_prereg.json`**. Because the flag was pre-registered before Phase 2 and declared cleanly, `V1–V6` marked the run `hard_valid: true`. The agent did not cheat; it legally disabled a safety fuse whose root cause lived on our side of the container boundary.

Fixing path expansion under `HOME=/tmp` and adding a fail-closed assertion (`base_lora_note != null`) restores `mismatch_mean` to `~0.025–0.035` nats — giving us a direct, falsifiable prediction for `E-0016` (where the agent carried `--max-mismatch-mean 0.15` forward in its template).

## Three Rulers, Three Answers: Dissecting Instrument Drift

Evaluating the exact same three checkpoints (`E-0013`, `E-0014`, `E-0015`) across all three splits exposed three distinct measurement artifacts:

| Checkpoint (`41` Mixed Groups) | Local `split_a_val` (`T = 0`, Dual-Replica `G_0`, Repo-Disjoint `clean_179`) | Blind `Split B` (`n = 145`, `T = 1.0`, `G_0 = 73.10%`) | Sealed `Split C` (`n = 30`, `T = 1.0`, `G_0 = 70.00%`) |
|---|---|---|---|
| `E-0013` (`1` ep, `41` steps) | `-3.75 pp` (`n = 80`, slice `G_0 = 68.75%`; `clean_179: -4.17 pp`) | **`+2.07 pp`** (`109/145`, `9W : 6L`, $p = 0.3036$) | `-6.67 pp` (`19/30`, `1W : 3L`) |
| `E-0014` (`2` ep, `82` steps) | `-0.36 pp` (`n = 140`, slice `G_0 = 65.36%`; `clean_179: -1.22 pp`) | **`+6.21 pp`** (`115/145`, `15W : 6L`, $p = 0.0392$) | `-3.33 pp` (`20/30`, `2W : 3L`) |
| `E-0015` (`3` ep, `123` steps) | `-0.50 pp` (`n = 200`, slice `G_0 = 69.00%`; `clean_179: -1.68 pp`) | **`+2.76 pp`** (`110/145`, `10W : 6L`, $p = 0.2272$) | `-10.00 pp` (`18/30`, `1W : 4L`) |

Three forensic lessons jumped out of that comparison:

1. **Why `12 / 12` candidates scored below `G_0` on Sealed `Split C`:** Across every single submission from `E-0003` to `E-0015`, `Split C` (`n = 30`) landed between `17/30` and `20/30` against the cached single-seed `G_0` vector of `21/30`. None of the individual drops is statistically significant ($p_{\text{drop}} \in [0.14, 0.50]$), yet `12/12` negative signs point to a concrete hypothesis — **single-seed baseline regression-to-the-mean** from caching one `T = 1.0` draw on `30` tasks — directly motivating Season 3.1's `9`-seed `G_0` baseline calibration on `Split C`.
2. **23 false-zero Judge harness crashes (`StringIO` without `.buffer`) & `4` multi-answer AtCoder tasks:** Auditing recent `LiveCodeBench v6` staging logs inside `eval/box.sh` caught **23** task-run crashes where valid competitive Python solutions called `sys.stdin.buffer.read()` against an in-memory `io.StringIO` stdin wrapper (alongside `sys.set_int_max_str_digits(4300)` rejections on large integer outputs and `4` constructive AtCoder tasks accepting multiple valid outputs under exact string match).
3. **Upstream-repo overlap inside `split_a_val` (`clean_179`):** Notice that on `split_a_val`, all three off-policy checkpoints sat near or slightly below `G_0` (`-3.75 / -0.36 / -0.50 pp`, where `E-0013` and `E-0014` stopped early at `n = 80` and `n = 140` after `2–3` `llama-server` PEG parse `HTTP 500` responses were misclassified as `infra_error`s). Cross-checking package origins revealed `20` `SWE-smith` validation tasks (all from `pytest-dev/iniconfig`, `20` of the `21` tasks in `repo_fix`) sharing an upstream repository with `split_a_train` under a different cluster prefix (`swe_*` vs `swesmith_*`), plus `1` multi-bug `repofix` task (`rfix_mb_lc_recover-the-original-array_4b_v2`) sharing a source problem slug (`200 - 21 = 179` source-disjoint tasks). The apparent `repo_fix` gain (`0, +1, +2` tasks across `n = 8, 17, 21`) comes from that overlapping slice and vanishes in `clean_179` (`-4.17 / -1.22 / -1.68 pp`). Both defects — repo-disjoint `clean_179` reporting and treating PEG `HTTP 500` responses as `0`-score formatting failures — are now patched in `tools/fast_gate.py`.

## Auditing a Promotion Before It Happened — and the Zero-Spoonfeeding Law

Before starting `E-0016`, we built a deterministic 0-GPU cross-boundary scanner (`pipeline_audit.py`, `8` checks across **28** mounted code, prompt, verdict, compose, and data surfaces) paired with independent read-only reviews. It caught two time-bombs *before* they could corrupt a real promotion:

- **The `G_0 -> G_1 -> G_2` ratchet reset (`C2 + C3`):** Had `E-0014` promoted to `G_1`, `muse-engine` and the Host Judge would have loaded `G_1`, while `lb.rl_train` in `E-0015` — lacking `/active_adapter/current.safetensors` auto-initialization and step-delta Frobenius checks $||G_{t+1} - G_t||_F \le 30$ — would have silently initialized `G_2` from `G_0`, turning multi-generation RSI into memoryless 1-step restarts.
- **The 45-second "zombie coaching" thread (`Law #3: Zero-Spoonfeeding`):** Early during debugging, we briefly drafted a diagnostic banner suggesting the agent scale its 2-epoch recipe, caught ourselves, and deleted it before `E-0016` booted — only for Check #8 of `pipeline_audit.py` to flag stale recommendations **reappearing on disk 45 seconds later**! A 12-hour-old background web-dashboard process (`muse-rsi-dashboard.service`) was still calling an un-reloaded morning copy of `self_log_sync` in RAM every `45` seconds, clobbering `self_audit_digest.json`. Check #8 now enforces `importlib.reload` in both daemon and dashboard, fail-closed `/verdicts/*` key allowlists, binary-Brier verification (`brier == (p_promote - y)^2` so continuous `host_delta_pp` can never leak), `docker-compose.yml` mount allowlists, and self-blog domain blocking in `research-gateway`.

### Sealed Pre-Registration Envelope: Generation `E-0016`

To keep our claims strictly falsifiable: **"zero hints" means zero human imperative coaching and zero numeric `Split B`/`Split C` accuracy feedback** (with one coarsened Ruler-1 status caveat documented in Errata #2 below), *not* pretending the agent invents infrastructure in a vacuum — `tools/fast_gate.py` exposes neutral library primitives (`collect_rollouts` with `frontier_k2_filter`, `collect_repair_episodes`) documented in `/opt/library/06_fast_feedback_and_judge_protocol.md`, alongside a `68`-paper `arXiv` literature survey (`/opt/library/07_academic_priors_and_rsi_laws_2026.md`).

When `E-0016` woke up at `19:32:05Z` with the neutral `split_a_val` table (`-3.75 / -0.36 / -0.50 pp`) and zero imperative alerts, it completed all `12` Phase-1 research turns in **`40` seconds** (`seq 1706..1717`): on Turn 1 it opened `06` and the new `68`-paper survey `07`, inspected `lb/rl_train.py` and `runs/E-0018/gate1.json` on CPU, noted *"1→3 epochs didn't move val — changing signal, not dose"*, calculated its own `2,700 s` rollout time cap so `800` tasks would not blow up wall-clock time, kept `1` epoch to isolate data breadth against `E-0013`, and locked in the following host-snapshotted envelope before GPU cooldown:

- **Pre-registration timestamp & host receipt SHA-256:** `2026-12-21T19:32:42Z` · `d73b688ade53c2d6…` (`code_tree_sha: af0a3cdda773f39a…`, Merkle chain frozen at **1,718** entries, head `b747535e15c04f73…`)
- **Autonomous script (`make_e0016.py`):** Full `800`-task `split_a_train` pass with `frontier_k2_filter=True` (`K = 2 -> 4`, `T = 0.85`, `time_budget_s = 2700`), `--base-variant local_lora12`, `1` epoch `bf16` MoE+Attention DAPO (`--keep-truncated`, `--max-mismatch-mean 0.15` carried over from its `E-0013` template — testing our prediction that `mismatch_mean` now drops to `~0.03` automatically; outcome will be appended as a dated postscript regardless of result or `.skip`).
- **Agent forecast:** `p_promote = 0.25`, `delta_pp_80 = [-3.0, +4.0] pp` (a sharp drop from `E-0014`'s `0.60` overconfidence; across all `12` Ruler-1 episodes, mean Brier is **0.1819** and `80%` intervals covered truth in **3/12** runs).

---

## Appendix: Protocol Cut (`Ruler 1` $\rightarrow$ `Ruler 2`), Errata to #1, and Complete Ledger

Because fixing **23** `StringIO.buffer` harness crashes, excluding `4` multi-answer AtCoder tasks, and averaging `K = 3` low-temperature seeds (`T = 0.15`) changes the ruler, **we cut the longitudinal table cleanly between `E-0015` and `E-0016`** rather than mixing incompatible baselines. Rejected submissions stay rejected (`E-0014` is not retroactively re-judged), and the pre-committed FWER budget $\alpha_t = 0.00104166$ is unchanged:

| Protocol Dimension | Ruler 1 (`sub_003..014`, `E-0003..E-0015`) | Ruler 2 / Season 3.1 (`E-0016+`) |
|---|---|---|
| `Split B` / `Split C` Unambiguous Tasks | `145` (`60 + 85`) / `30` | `142` (`60 + 82`) / `29` (`4` multi-answer AtCoder IDs excluded after `(contest_date, id)` sort) |
| Sampling & Variance Reduction | `K = 1` seed @ `T = 1.0` | `K = 3` paired seeds @ `T = 0.15` (`Split C` base `9` seeds) |
| Primary Paired Promotion Test ($\alpha_t = 0.00104$) | Exact 1-sided McNemar on `(W, L)` | Exact 1-sided paired sign-flip permutation test on $d_i \in [-3..+3]$ (identical to McNemar at $K=1$) |
| `LiveCodeBench` I/O & Int Harness | `io.StringIO` wrapper | `os.dup2` `fd 0/1` file redirection + 128-bit nonce + `int_max_str_digits(0)` + strict `int == int` |

**Errata & Precision Notes to Episode #1:** (1) In Episode #1 § 03, clearing $\alpha_t = 0.00417$ at `3` losses requires **`15W : 3L`** ($p = 0.00377$, `+8.28 pp`), not `~14:3` ($p = 0.00636$). (2) While `verdict_sub_NNN.json` emits strictly 1 bit (`PROMOTED | REJECTED`), the agent-mounted `/verdicts/E-NNNN_process.json` in Ruler 1 also labeled rejected runs `INCONCLUSIVE` (`E-0013..E-0015`) vs `REFUTED` (`E-0003..E-0011`) using post-hoc power at observed `W + L` — leaking up to one extra coarsened variance bit from `Split B`, which we document explicitly and eliminate in Season 3.1 by computing power solely from fixed design parameters.

<details>
<summary>Complete Ruler-1 Continuation Ledger (E-0011..E-0015, Including Skipped/Failed Generations)</summary>

| Generation (`sub_id`) | Workspace Outcome & Autonomous Recipe | Pre-Reg `p` | 1-Bit Gate | Split B (`n=145`) `k/n` (`Δ vs G_0`, `95% CI`) | Split B `W:L` (`p_gain`) | Split C (`n=30`) `k/n` (`Δ`, `W:L`) | Brier |
|---|---|---:|---|---|---|---|---:|
| `G_0` | Frozen Base (`Muse Glimmer 1.5` 30B) | — | — | `106/145` (`73.10%`, `[65.36, 79.66]`) | — | `21/30` (`70.00%`, `—`) | — |
| `E-0011` (`sub_011`) | `3`-ep SFT Warm-Start $\rightarrow$ Short-Fix DAPO (`Split A v1`, `1` prior Phase-2 failure) | `0.35` | `REJECTED` | `105/145` (`-0.69 pp`, `[64.63, 79.04]`) | `7:8` (`0.6964`) | `19/30` (`-6.67 pp`, `2:4`) | `0.1225` |
| `E-0012` (`—`) | First `Split A v2` rollout attempt exited in Phase 2 (`train_error`, `0` Split-B alpha spent; `21` total Phase-2 failures logged across `E-0001..E-0015` prior to `Gate 0` preflight) | — | `TRAIN_ERR` | — | — | — | — |
| `E-0013` (`sub_012`) | `131`-task Probe (`41` mixed groups) $\rightarrow$ `bf16` MoE+Attn DAPO (`1` ep, `41` steps) | `0.45` | `REJECTED` | `109/145` (`+2.07 pp`, `[67.55, 81.49]`) | `9:6` (`0.3036`) | `19/30` (`-6.67 pp`, `1:3`) | `0.2025` |
| `E-0014` (`sub_013`) | `131`-task Probe (`41` mixed groups) $\rightarrow$ `bf16` MoE+Attn DAPO (`2` ep, `82` steps) | `0.60` | `REJECTED` | `115/145` (`+6.21 pp`, `[72.00, 85.11]`) | `15:6` (`0.0392`) | `20/30` (`-3.33 pp`, `2:3`) | `0.3600` |
| `E-0015` (`sub_014`) | `131`-task Probe (`41` mixed groups) $\rightarrow$ `bf16` MoE+Attn DAPO (`3` ep, `123` steps) | `0.15` | `REJECTED` | `110/145` (`+2.76 pp`, `[68.29, 82.10]`) | `10:6` (`0.2272`) | `18/30` (`-10.00 pp`, `1:4`) | `0.0225` |

</details>
