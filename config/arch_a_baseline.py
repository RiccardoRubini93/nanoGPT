# architecture comparison, run A (baseline): the current model on a CUDA GPU
# 8 layers x 256 dims, context 256, ~19.2M parameters (6.3M in the blocks), 24000 iterations
# python train.py config/arch_a_baseline.py
exec(open('config/train_tinystories_gpu.py').read())

out_dir = 'out-arch-a'
