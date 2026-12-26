# as finetune_yoda_b.py, on the mixed dataset: half of the training tokens are TinyStories stories,
# so the model keeps practising its original task while it learns Yoda's style (less forgetting)
# 1. python data/yoda/prepare.py --replay=0.5           (writes data/yoda_mix)
# 2. python experiments/finetune_init.py --src_dir=out-arch-b-gcp --dst_dir=out-yoda-b-mix --dataset=yoda_mix
# 3. python train.py config/finetune_yoda_b_mix.py
exec(open('config/finetune_yoda_b.py').read())

out_dir = 'out-yoda-b-mix'
dataset = 'yoda_mix' # val.bin is Yoda only: val loss stays comparable with out-yoda-b

# twice the tokens of out-yoda-b (~70 iterations per epoch): 700 iterations give the Yoda examples
# about as many passes as the 400 of out-yoda-b
max_iters = 700
lr_decay_iters = 700
