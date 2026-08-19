import time, torch, json, sys
from latentreason.config import ExperimentConfig
from latentreason.experiment import run_experiment

transform = sys.argv[1]
cfg = ExperimentConfig(run_id=f"probe-qwen-{transform}", output_dir="results_probe")
cfg.model.base_model = "Qwen/Qwen2.5-0.5B"
cfg.model.arm = "coconut"; cfg.model.thoughts_per_step = 2
cfg.model.feedback_transform = transform
cfg.data.name = "gsm8k"; cfg.data.train_size = 3200; cfg.data.eval_size = 200
cfg.data.max_length = 256
cfg.train.max_stage = 6; cfg.train.epochs_per_stage = 1
cfg.train.batch_size = 32; cfg.train.lr = 1e-5
cfg.train.eval_every_stage = False
cfg.eval.batch_size = 32; cfg.eval.max_new_tokens = 32
t = time.time()
m = run_experiment(cfg, device="cuda")
print(f"[{transform}] acc={m['final']['accuracy']:.3f} toks={m['final']['mean_tokens_emitted']:.1f} "
      f"train={m['train_seconds']/60:.1f}min mem={torch.cuda.max_memory_allocated()/1e9:.1f}GB")
print("   stage losses:", [round(s['train_loss'],3) for s in m['train_report']['stages']])
