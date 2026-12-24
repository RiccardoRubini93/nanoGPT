# fine-tune the TinyStories model to answer like Yoda
# 1. python data/yoda/prepare.py
# 2. python experiments/finetune_init.py --src_dir=out-tinystories-gcp --dst_dir=out-yoda
# 3. python train.py config/finetune_yoda.py
# runs on the Mac in a few minutes (device, dtype and compile are chosen automatically)

out_dir = 'out-yoda'
init_from = 'resume' # loads out-yoda/ckpt.pt, prepared by experiments/finetune_init.py
dataset = 'yoda'

# the dataset is tiny (~55k training tokens = ~13 iterations per epoch with this batch),
# so the model overfits quickly: evaluate often and save only when val loss improves
eval_interval = 20
eval_iters = 20
log_interval = 5
always_save_checkpoint = False

wandb_log = False

batch_size = 16
block_size = 256 # must match the TinyStories model
gradient_accumulation_steps = 1

dropout = 0.1 # some regularization, the model sees each example ~15 times

# small learning rate: adapt the style without forgetting the language learned on TinyStories
learning_rate = 1e-4
max_iters = 200
lr_decay_iters = 200
warmup_iters = 20
min_lr = 1e-5
