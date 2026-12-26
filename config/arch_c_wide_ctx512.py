# architecture comparison, run C (wider + longer context): as B, with a context of 512 tokens
# 8 layers x 384 dims, context 512, ~33.6M parameters; 19% of the stories are longer than 256 tokens
# batch_size is halved so that every step still sees 16 x 512 = 8192 tokens, as in A and B:
# same tokens per step, same total tokens (~197M), only the length of each window changes
# python train.py config/arch_c_wide_ctx512.py
exec(open('config/train_tinystories_gpu.py').read())

out_dir = 'out-arch-c'
n_embd = 384
block_size = 512
batch_size = 16
