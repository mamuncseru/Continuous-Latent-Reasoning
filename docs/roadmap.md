# Roadmap

All ten phases (0–9) of the project are complete. The source roadmap lives in
[ROADMAP.md](https://github.com/mamuncseru/Continuous-Latent-Reasoning/blob/main/ROADMAP.md).

## Phase status

| Phase | Scope | Status |
| --- | --- | --- |
| **0 — Scaffold** | Git repo, `.venv`, pinned deps, package skeleton, pytest config, GPU/SLURM smoke test | ✅ Done |
| **1 — Data layer** | `ReasoningExample`, GSM8k-Aug and ProsQA download-once loaders, seeded synthetic mirrors, special tokens, stage-aware encoding, collator | ✅ Done |
| **2 — The Coconut model** | `CoconutLM` wrapper, KV-cache reuse, ragged per-example latent counts, BPTT gradient & equivalence tests | ✅ Done |
| **3 — Baselines** | `cot`, `nocot`, and `pause` arms behind one unified interface | ✅ Done |
| **4 — Curriculum trainer** | Multi-stage schedule, optimizer reset, stage mixing, length bucketing, mixed precision, resumable checkpoints | ✅ Done |
| **5 — Generation & evaluation** | Latent-aware greedy decoding, answer extraction, tokens emitted & forward-pass accounting | ✅ Done |
| **6 — Experiment harness** | Config-driven runs, `arm × dataset` matrix, K sweep, SLURM submission scripts | ✅ Done |
| **7 — Training runs on A40** | 24 GPT-2 runs (4 arms × 2 datasets × 3 seeds) re-scored on held-out test splits | ✅ Done |
| **8 — Analysis, report, docs** | Tradeoff / depth / K-sweep / curriculum figures (light + dark), error analysis, adaptation procedure, findings | ✅ Done |
| **9 — Scale check** | 8 Qwen2.5-0.5B (494M) runs with the identical recipe to test whether the helps-vs-hurts split survives 4× scale | ✅ Done |

## Summary of findings

- **GPT-2 (124M, 3 seeds):** Latent reasoning beats CoT on ProsQA (+10.3 pts
  at 5.7× fewer tokens) and loses on GSM8k-Aug (0.087 vs. 0.216). Static
  `<pause>` tokens match `coconut` on ProsQA (0.917 vs. 0.906) at 60% of the
  forward passes; continuous feedback adds a consistent +1.2 pts on GSM8k
  (3/3 seeds).
- **Qwen2.5-0.5B (494M, 1 seed):** The arithmetic gap widens (CoT 0.481 vs.
  `coconut` 0.137, level with `nocot` 0.147). ProsQA saturates (`coconut`
  1.000, `pause` 0.998, `cot` 0.978, `nocot` 0.904), so testing search at scale
  requires a harder graph benchmark.
