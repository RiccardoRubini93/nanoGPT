# batch size experiment, run E: as D, with the learning rate doubled (sqrt(4) = 2, the usual
# adjustment when the batch grows 4x: less noisy gradients allow larger steps)
# D vs E separates the effect of the batch from the effect of the learning rate
# python train.py config/batch_e_bs128_lr2x.py
exec(open('config/batch_d_bs128.py').read())

out_dir = 'out-batch-e'
learning_rate = 1.2e-3
min_lr = 1.2e-4 # learning_rate / 10, as in the other runs
