import torch, statistics, time
from latentreason.config import ModelConfig
from latentreason.data import *
from latentreason.models import build_model, build_tokenizer
from latentreason.models.coconut import _find_trunk_attr

M = "Qwen/Qwen2.5-0.5B"
tok = build_tokenizer(M)
model = build_model(ModelConfig(base_model=M, arm="coconut"), tok)
print("trunk attr:", _find_trunk_attr(model.base), "| head:", type(model.base.get_output_embeddings()).__name__)
print("params", sum(p.numel() for p in model.parameters())/1e6, "M | hidden", model.config.hidden_size, "| vocab", len(tok))

# scale mismatch, the thing that bit GPT-2
ids = torch.randint(0, 100000, (1, 8))
with torch.no_grad():
    h = model.trunk(input_ids=ids).last_hidden_state
    e = model.base.get_input_embeddings()(ids)
print(f"||h_last||={float(h.norm(dim=-1).mean()):.1f}  ||wte||={float(e.norm(dim=-1).mean()):.2f}  ratio={float(h.norm(dim=-1).mean()/e.norm(dim=-1).mean()):.1f}x")

# sequence lengths under Qwen's tokenizer
for name, split, lim, ml in (("gsm8k","train",2000,256), ("prosqa","valid",300,640)):
    ex = load_dataset(name, split, limit=lim)
    spec = CurriculumSpec(arm="cot", stage=0, max_length=4096)
    L = [len(encode_example(e, spec, tok)) for e in ex]
    print(f"{name}: median {statistics.median(L):.0f} p99 {sorted(L)[int(.99*len(L))]} max {max(L)} (current max_length {ml})")
