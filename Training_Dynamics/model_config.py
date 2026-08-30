model = 'meta-llama/Meta-Llama-3.1-8B-Instruct'

lr = 2e-5
lr_scheduler = 'cosine'
warmup_ratio = 0.03
weight_decay = 0.0
max_grad_norm = 1.0
epochs = 3
seed = 42
optimizer = 'adamw_torch'      # or paged_adamw_8bit if VRAM-bound
bf16 = True

lora_rank = 32
lora_alpha = 64                # α = 2r  →  scale 2.0
lora_dropout = 0.05
lora_bias = 'none'
use_rslora = True              # see note below
target_modules = ['q_proj','k_proj','v_proj','o_proj',
                  'gate_proj','up_proj','down_proj']