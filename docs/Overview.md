# TPN Subnet Overview (Miner Perspective)

## What you compete on

TPN rewards **quantized GGUF versions of a base model** that are small and still accurate. Each competition is a continuous **king of the hill**: the best model so far holds the hill and takes the competition's whole emission share until someone beats it by enough.

A competition fixes a base model (`model_repo`), a set of benchmarks with minimum scores, a benchmark preset, a KL corpus, and one of two types:

| `competition_type` | Gates (pass/fail) | The hill is taken on |
|---|---|---|
| `memory_gated` (default) | Every benchmark ≥ its `min_score`; KL score ≥ `min_kl_score` if set | **Lower measured GPU memory** |
| `gpu_memory_ceiling` | Measured GPU memory ≤ `max_gpu_memory_kb` | **Higher score**: your weakest benchmark × the KL multiplier |

In `gpu_memory_ceiling` a model is only as good as its weakest benchmark: a strong result on one cannot make up for a weak one on another.

**Memory** is measured by the benchmark service in your KL run: the GPU **weights + KV cache** llama.cpp reports when it loads your model. The runner's compute buffer and tensors kept in host RAM do not count. The KV cache is set by the runner (context length, f16), so it is the same for every model of the base's architecture: only your weights move the figure.

`tpn competitions` lists the competitions (the leader serves them at `GET /v1/competitions`).

## Lifetime of a competition

- A competition is **live** from `start_block` until `end_block` (exclusive). No `end_block` means open-ended; an admin closes it by setting one.
- Competitions have **versions**. A new version (same `id`, `version + 1`) can change the rules and starts with an **empty hill**; the previous version closes where the new one starts. Only one version is live at a time, and you submit to that one.
- A version usually starts with a **seed king** (`seed_king`): the team's own model, verified like any submission when the version is created and made public right after. It is the model to beat. Its share goes to `seed_king.hotkey`, or burns if that is unset or not registered.
- An admin can **pause** a version: submissions are still accepted and queued, but none is evaluated until it resumes. The king keeps its share meanwhile.

## Taking the hill

A submission that passes every gate dethrones the king only if it improves on it by at least the **required improvement**:

```
required = max(min_improvement, last_leap × (1 − blocks_since_king_submitted / improvement_decay_blocks))
```

- `last_leap` is how much the current king improved on its predecessor. A king without one (the seed, or the first king) only has to be beaten by `min_improvement`.
- The bar decays linearly over `improvement_decay_blocks` (default 21,600 blocks, 72 h) down to `min_improvement` (default 1%).
- Improvement is relative: `(new − king) / king` on score for `gpu_memory_ceiling`, `(king − new) / king` on memory for `memory_gated`.
- The bar is measured at **your submission's block**, not when the leader evaluates it. A tie never dethrones.

Example: the king beat its predecessor by 20%. Submitted right away you need +20%; 36 h later +10%; after 72 h +1%.

## Miner flow

Commands are in [Miner Operations](Miner.md).

1. **Register** your hotkey (`tpn register`).
2. **Upload** your `.gguf` to a private HuggingFace repo (`tpn upload`). The CLI records repo, filename, the **commit SHA** (revision) and the file's **sha256**.
3. **Benchmark** it on the benchmark service (`tpn benchmark`, paid by you): every benchmark plus the `kl` run. **Wait until every run has completed.**
4. **Submit** (`tpn submit`) while the version is live. The CLI signs this payload with your hotkey and posts it to the leader:
   ```json
   {"competition_id":"…","version":1,"repository":"user/repo","file":"model.gguf",
    "file_sha256":"…","huggingface_revision":"<sha>","runs":[{"b":"ifeval","r":"r1234"},{"b":"kl","r":"r1235"}]}
   ```
   For a private repo add a **read** token (`--hf-token`). The leader uses it to check the file and, if you win, to copy it; it is deleted once your submission is decided and never shown by the API.
5. **Monitor** with `tpn status`, or `GET /v1/submissions/{id}` and `GET /v1/state/competitions/{id}` on the leader.

Limits: one pending submission per hotkey; 5 signed submission attempts per hotkey per minute; a file (sha256) can be submitted once per version, earliest wins, unless that submission was rejected.

## What happens to a submission

The leader evaluates pending submissions **one at a time, in submission order**, each against the king at that moment:

1. **Verify runs.** The leader reads each run id from the benchmark coordinator. Every run must:
   - have status `completed`;
   - have measured your repo (case-insensitive), your exact **revision** and your **file**, with a matching sha256 where HF exposes one.

   A benchmark run must also cover that benchmark with a score, be ordered with the competition's **preset id and version**, and not be a Fluid practice run.

   The `kl` run must be a complete `fidelity-v1` comparison with a `transformers` reference, against `model_repo`, on the competition's platform corpus, and report a P99 KL and the weights/KV memory breakdown.

   Any unverified run → **rejected**, with the reason.
2. **Gates**: benchmark floors, the memory cap (`gpu_memory_ceiling`), the KL gate (`memory_gated` with `min_kl_score`), and a score above 0 (`gpu_memory_ceiling`).
3. **Compare with the king** using the rule above → `evaluated` (the king holds; the reason states the improvement needed) or crowned.
4. **Copy.** A new king's file is copied into the TPN HuggingFace org as a private repo `{id}-v{version}-w{n}` (e.g. `tpn-011-v1-w1`) (the version's n-th miner king), with a model card. If the file can no longer be read (repo deleted, token revoked, hash differs) the submission is rejected instead; so it is if the copy fails 3 times for another reason. The copy is made public `king_private_blocks` (default 7,200, ~24 h) after crowning, dethroned or not.

If the coordinator or HuggingFace is unreachable the queue waits; nobody is rejected for an outage. A submission made while a version was live is still decided after it closes, but no longer earns.

## The KL check

Every competition requires one **comparison** run, submitted under the name `kl`: your model against the base (`model_repo`) on the competition's private platform corpus. `tpn benchmark` orders it with the others.

```
kl_norm = exp(−KL_p99)
```

KL is the P99 in nats on the `control_to_candidate` pairing. The control is the base converted to F16 and run through the same engine on the same pod, so engine noise cancels and only quantization damage remains. Measured anchors: Q4_K_M ≈ 0.146 → ×0.865; Q2_K ≈ 1.30 → ×0.27.

- `gpu_memory_ceiling`: `kl_norm` multiplies your weakest benchmark score.
- `memory_gated`: `kl_norm` must reach `min_kl_score` when set.

## Weights

Every validator pays each live competition's `emission_weight` to its current king and burns the rest to uid 0. That includes the share of a seed king without a payout hotkey, an empty hill, or a king whose hotkey deregistered. With no live competition everything burns. Validators fall back to stake-weighted consensus weights from chain only when a weight round fails (e.g. a follower cannot reach the leader).

The **leader** evaluates submissions; **followers** read the live kings from it (`GET /v1/follower/kings`) and set the same weights. No validator runs inference; the leader downloads a model only to copy a new king.

## Ways to lose

| Failure | Consequence |
|---|---|
| Unsigned or unregistered hotkey, version not live, missing run, file unreadable, rate limit | Refused at submit |
| Pending submission for your hotkey, or the same file already submitted | Refused at submit |
| Run not completed, or it measured another repo/revision/file, preset or base/corpus | Rejected |
| Below a floor, over the memory cap, KL below the gate | Rejected |
| Not enough improvement over the king | Evaluated, the king holds |
| File unreadable when the leader copies it | Rejected |

## Practical tips

- Submit exactly the revision and file you benchmarked; a new upload needs new runs.
- Wait for every run, the KL run included, to complete before submitting.
- Give the leader a **read-only** token, never a write token.
- Memory is GPU memory at full offload; don't compare it with a CPU-side RAM figure.
