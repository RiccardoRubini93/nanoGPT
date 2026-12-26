# fine-tune model B of the architecture comparison (n_embd 384, the best per token) to answer like Yoda,
# on the dataset with the synthetic examples (data/yoda/generate.py) and without dolly
# 1. python data/yoda/generate.py && python data/yoda/prepare.py
# 2. python experiments/finetune_init.py --src_dir=out-arch-b-gcp --dst_dir=out-yoda-b
# 3. python train.py config/finetune_yoda_b.py
exec(open('config/finetune_yoda.py').read())

out_dir = 'out-yoda-b'

# 142k training tokens / (16 x 256 tokens per iteration) = ~35 iterations per epoch: 400 iterations are
# ~11 epochs; only the checkpoint with the best val loss is saved, so going on too long costs time, not
# quality (first run: best val loss at iteration 200, ~6 epochs, then overfitting)
max_iters = 400
lr_decay_iters = 400
