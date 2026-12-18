# TPN Subnet Overview (Miner Perspective)

## What you compete on

TPN rewards miners for producing **quantized GGUF versions of a base model** that are small and still accurate. Each competition is a continuous **king of the hill**: the best model so far holds the hill and takes the competition's whole emission share until someone beats it by enough.

Each competition defines a base model (`model_repo`), a set of benchmarks with minimum scores, and one of two types:

| `competition_type` | Gates (pass/fail) | The hill is taken on |
|---|---|---|
| `memory_gated` (default) | Every benchmark ≥ its `min_score`; KL score ≥ `min_kl_score` if set | **Lower measured GPU memory** |
| `gpu_memory_ceiling` | Measured GPU memory ≤ `max_gpu_memory_kb` | **Higher score**: your weakest benchmark × the KL fidelity multiplier |

In `gpu_memory_ceiling`, a model is only as good as its weakest benchmark: a strong result on one cannot make up for a weak result on another.

**Memory is measured by the benchmark service**, not by you and not by the validator: it is your model's GPU weights + KV cache as llama.cpp reports them in the KL run. The runner's compute buffer does not count.

Competitions are served by the leader validator (`GET /v1/competitions`); `tpn competitions` lists them.

## Lifetime of a competition

- A competition is **live** from `start_block` until `end_block` (exclusive). No `end_block` means open-ended; an admin closes it by setting one.
- Competitions have **versions**. A new version (same `id`, `version + 1`) can change the rules and starts with an **empty hill**; the previous version is closed where the new one starts. Only one version of a competition is live at a time, and you submit to that one.
- A version usually comes with a **seed king** in its spec (`seed_king`): the team's own model in a public repo, verified like any submission when the version is created. It is the model to beat; while it holds the hill its emission share goes to the optional `seed_king.hotkey`, or is burned without one (or if that hotkey is not registered).

## Taking the hill

A submission that passes every gate dethrones the king only if it improves on it by at least the **required improvement**:

```
required = max(min_improvement, last_leap × (1 − blocks_since_king_submitted / improvement_decay_blocks))
```

- `last_leap` is how much the current king improved on its own predecessor. With no predecessor (the first king, or the first challenger of a seed king) only `min_improvement` applies.
- The bar decays linearly over `improvement_decay_blocks` (default 72 h) back down to `min_improvement` (default 1%). Right after a big leap you need a big leap too; later, 1% is enough.
- "Improvement" is relative: `(new − king) / king` on score for `gpu_memory_ceiling`, `(king − new) / king` on memory for `memory_gated`.
- The bar is measured at **your submission's block**, not when the leader gets round to it. A tie never dethrones.

Example: the king beat its predecessor by 20%. Submitted right away you need +20%; 36 hours later +10%; after 72 hours +1%.

## Miner flow

1. **Register** your hotkey on the subnet (`tpn register`).
2. **Upload** your `.gguf` to a HuggingFace repo (`tpn upload`, private by default). The CLI records repo, filename, the **immutable commit SHA** (revision) and the file's **sha256**.
3. **Benchmark** it yourself on the benchmark service (`tpn benchmark`, paid by you). For a private repo, store a HuggingFace read token on the service's Tokens page and pass its id with `--hf-token-id`. **Wait until every run has completed**: an unfinished run gets the submission rejected.
4. **Submit** (`tpn submit`) while the competition is live. The CLI signs the payload with your hotkey and posts it to the leader:
   ```json
   {"competition_id":"…","version":1,"repository":"user/repo","file":"model.gguf",
    "file_sha256":"…","huggingface_revision":"<sha>","runs":[{"b":"mmlu","r":"r1234"}, …]}
   ```
   For a private repo pass a **read** token with `--hf-token` (or `TPN_HF_TOKEN`); the leader uses it to check the file and, if you win, to copy it. It is never stored after your submission is decided and never shown by the API.
5. **Monitor** with `tpn status`, or `GET /v1/submissions/{id}` and `GET /v1/state/competitions/{id}` on the leader.

One submission per hotkey can be pending at a time. The same file (sha256) can be submitted only once per competition version: the earliest submission wins. A rejected file may be submitted again.

## What happens to a submission

The leader evaluates pending submissions **one at a time, in submission order**, each against the king at that moment:

1. **Verify runs.** For each benchmark (and the `kl` run when the competition has a KL check) the leader fetches your run id from the benchmark coordinator and accepts it only if:
   - status is `completed`
   - repo matches yours (case-insensitive) and it used exactly your **revision**
   - your **file** is among the run's loaded model files
   - where HF exposes an LFS sha256, it matches your `file_sha256`
   - the run covers that benchmark, the benchmark completed, and it has a score
   - a benchmark run was ordered with the competition's **preset id and version**, and it is not a Fluid practice run

   Any unverified run → **rejected**, with the reason.
2. **Gates**: benchmark floors, a measured memory figure exists, the memory cap (`gpu_memory_ceiling`), the KL gate (`memory_gated` with `min_kl_score`), and a score above 0.
3. **Compare with the king** using the rule above → `evaluated` (king holds, with the improvement it needed) or crowned.
4. **Copy.** A new king's file is copied into the TPN HuggingFace org as a private repo (`tpn-{id}-v{version}-w{n}`, the version's n-th winner) with a model card. If the file can no longer be read (repo deleted, token revoked, hash differs) the submission is rejected instead, and so it is if the copy fails 3 times in a row for any other reason (an HF outage). The copy is made public `king_private_blocks` after crowning, even if the king has been dethroned by then.

If the benchmark coordinator or HuggingFace is unreachable, the queue waits and retries; nobody is rejected for an outage. A submission made while a version was live is still decided after the version closes; it just no longer earns anything.

## The KL check

A competition with a `kl_corpus_id` requires one extra run: a **comparison** of your model against the competition's base model (`model_repo`) on the competition's private platform corpus. Run it with `tpn benchmark` like any other and submit its run id under the name `kl`.

```
kl_norm = exp(−KL_p99)
```

P99 on the `control_to_candidate` pairing, in nats. The control is the base converted to F16 on the same pod and run through the same engine, so engine noise cancels and only quantization damage is left. Measured anchors: a Q4_K_M reaches 0.146 nats at P99 → ×0.865; a Q2_K around 1.30 → ×0.27.

- `gpu_memory_ceiling`: `kl_norm` multiplies your weakest benchmark score.
- `memory_gated`: `kl_norm` must reach `min_kl_score`.

## Weights

Every validator pays each live competition's `emission_weight` to its current king and burns the rest to uid 0: the share of a seed king without a payout hotkey, an empty hill, or a king whose hotkey has deregistered. When no competition is live, everything burns to uid 0. Validators copy stake-weighted consensus weights from chain only when a weight round fails, e.g. a follower cannot reach the leader.

The **leader** evaluates submissions and serves the result; **followers** read the live kings from the leader (`GET /v1/follower/kings`) and set the same weights. Neither downloads a model or runs inference to score; the leader only downloads a new king's file to copy it.

## Ways to lose

| Failure | Consequence |
|---|---|
| Unsigned, unregistered hotkey, competition not live, missing run, file unreadable | Refused at submit |
| Already a pending submission for your hotkey / same file already submitted | Refused at submit |
| Run not completed, or benchmarked a different repo/revision/file | Rejected |
| Below a floor, over the memory cap, KL below the gate, no memory figure | Rejected |
| Not enough improvement over the king | Evaluated, the king holds |
| File unreadable when the leader copies it | Rejected |

## Practical tips

- Submit exactly the revision and file you benchmarked; don't push to the repo after benchmarking.
- Wait for every run, including the KL run, to complete before submitting.
- Give the leader a **read-only** token; never your write token.
- Memory is **GPU memory at full offload**, not comparable to a CPU-side RAM number.
- Right after a big leap the bar is high; once it has decayed, a 1–2% gain is enough. `tpn competitions` shows the rule.
