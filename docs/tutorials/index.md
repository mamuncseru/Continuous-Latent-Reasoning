# Tutorials

Every tutorial runs offline on a laptop CPU using synthetic datasets
(`synthetic_arithmetic` and `synthetic_graph`) and miniature GPT-2 models. No
GPU or network download is needed.

| # | Tutorial | What you build / verify | Runtime |
| --- | --- | --- | --- |
| **01** | [Inside the latent loop](latent-loop.md) | Inspect `CoconutLM`'s column-by-column forward pass and prove `<latent>` is overwritten while `<pause>` is read | ~5 s (CPU) |
| **02** | [Curriculum encoding & batching](curriculum-encoding.md) | Watch a synthetic example move through stages 0–3, inspect loss masks, and see `align_latents` in action | ~5 s (CPU) |
| **03** | [Offline four-arm demo](offline-demo.md) | Train all four arms end-to-end on synthetic arithmetic and read the token vs. forward-pass accounting table | ~60 s (CPU) |
| **04** | [K-sweeps & rescoring checkpoints](k-sweep-rescore.md) | Inspect resolved CLI configs, run a K-sweep, and re-score a saved checkpoint at any split or `K` without retraining | ~15 s (CPU) |
