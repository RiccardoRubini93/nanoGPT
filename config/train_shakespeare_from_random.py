# train the untrained model of out-random on Shakespeare (GPT-2 tokens, data/shakespeare/prepare.py)
# 1. python experiments/random_init.py --like=out-tinystories-mac --out_dir=out-random
# 2. mkdir -p out-shakespeare && cp out-random/ckpt.pt out-shakespeare/
# 3. python train.py config/train_shakespeare_from_random.py
# same architecture as the TinyStories model (8 layers, 256 dims, ~19M params), ~13 min on the Mac

out_dir = 'out-shakespeare'
init_from = 'resume' # starts from the random weights copied from out-random (iteration 0)
dataset = 'shakespeare'

# tiny dataset: 301,966 training tokens = one pass every ~37 iterations with this batch,
# so the model overfits: evaluate regularly and keep only the checkpoint with the best val loss
eval_interval = 100
eval_iters = 20
log_interval = 20
always_save_checkpoint = False

wandb_log = False

batch_size = 32
block_size = 256 # fixed by the checkpoint
gradient_accumulation_steps = 1

dropout = 0.2 # more regularization than on TinyStories, the data is ~1500x smaller

learning_rate = 6e-4
max_iters = 800
lr_decay_iters = 800
warmup_iters = 100
min_lr = 6e-5
