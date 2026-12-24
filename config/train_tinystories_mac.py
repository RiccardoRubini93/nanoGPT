# train a small GPT (~19M params) from scratch on TinyStories, on a MacBook (mps)
# prepare the data first: python data/tinystories/prepare.py
# measured on a MacBook Air M4 16GB: ~870 ms/iter -> ~6 hours for 24000 iters

out_dir = 'out-tinystories'
eval_interval = 1000
eval_iters = 50
log_interval = 20
# always_save_checkpoint stays True (default): a checkpoint every eval_interval,
# so an interrupted run loses at most ~15 minutes and can go on with --init_from=resume

wandb_log = False

dataset = 'tinystories' # not in the original spec: without it train.py defaults to openwebtext
gradient_accumulation_steps = 1
batch_size = 32
block_size = 256

# model
n_layer = 8
n_head = 8
n_embd = 256
dropout = 0.0
bias = False

# optimizer and lr schedule
learning_rate = 6e-4
max_iters = 24000
lr_decay_iters = 24000 # make equal to max_iters usually
min_lr = 6e-5 # learning_rate / 10 usually
warmup_iters = 1000

# system
device = 'mps'
dtype = 'float32'
compile = False
