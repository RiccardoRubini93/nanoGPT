# same model and schedule as config/train_tinystories_mac.py, for a CUDA GPU
# (planned target: Google Cloud g2-standard-4, 1x NVIDIA L4, which supports bfloat16)
exec(open('config/train_tinystories_mac.py').read())

# system: override the mac settings (mixed precision + torch.compile on CUDA)
device = 'cuda'
dtype = 'bfloat16'
compile = True
