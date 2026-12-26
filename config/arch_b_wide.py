# architecture comparison, run B (wider): as A, but vectors of 384 numbers instead of 256
# 8 layers x 384 dims (8 heads of 48), context 256, ~33.5M parameters (14.2M in the blocks)
# the only change from A is n_embd: same data, iterations and learning rate schedule
# python train.py config/arch_b_wide.py
exec(open('config/train_tinystories_gpu.py').read())

out_dir = 'out-arch-b'
n_embd = 384
