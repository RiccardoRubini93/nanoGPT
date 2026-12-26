# batch size experiment, run D: model A with a 4x larger batch, everything else equal
# 128 x 256 = 32768 tokens per iteration (A: 8192), 6000 iterations -> same 197M tokens as A
# warmup, decay and evaluations are scaled by 4 too, so they happen at the same token counts as in A;
# eval_iters 13 x 128 sequences ~ the same 1600 sequences A uses (50 x 32)
# measures: iterations per second, GPU usage, and final val loss vs A at the same learning rate
# python train.py config/batch_d_bs128.py
exec(open('config/arch_a_baseline.py').read())

out_dir = 'out-batch-d'
batch_size = 128
max_iters = 6000
lr_decay_iters = 6000
warmup_iters = 250
eval_interval = 250
eval_iters = 13
log_interval = 5
