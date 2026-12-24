# saves the TinyStories dataset (roneneldan/TinyStories) to binary files for training.
# same structure as data/openwebtext/prepare.py: GPT-2 BPE tokens, <|endoftext|>
# after every story (so it separates consecutive stories), uint16 memmap output.

import os
from tqdm import tqdm
import numpy as np
import tiktoken
from datasets import load_dataset # huggingface datasets

# number of workers in .map() call
# good number to use is ~order number of cpu cores // 2
num_proc = min(8, os.cpu_count())

enc = tiktoken.get_encoding("gpt2")

if __name__ == '__main__':
    # downloads ~1GB of parquet files (~1.9GB once in the huggingface .cache dir)
    # about 2.1M stories: train 2,119,719 / validation 21,990
    dataset = load_dataset("roneneldan/TinyStories", num_proc=num_proc)

    # TinyStories already ships a validation split, use it as 'val'
    split_dataset = {'train': dataset['train'], 'val': dataset['validation']}

    # tokenize with the gpt2 bpe, appending the end of text token to every story
    def process(example):
        ids = enc.encode_ordinary(example['text']) # encode_ordinary ignores any special tokens
        ids.append(enc.eot_token) # 50256, separates this story from the next one
        out = {'ids': ids, 'len': len(ids)}
        return out

    for split, dset in split_dataset.items():
        tokenized = dset.map(
            process,
            remove_columns=['text'],
            desc=f"tokenizing {split}",
            num_proc=num_proc,
        )

        # concatenate all the ids into one large file we can use for training
        arr_len = np.sum(tokenized['len'], dtype=np.uint64)
        filename = os.path.join(os.path.dirname(__file__), f'{split}.bin')
        dtype = np.uint16 # (can do since enc.max_token_value == 50256 is < 2**16)
        arr = np.memmap(filename, dtype=dtype, mode='w+', shape=(arr_len,))
        total_batches = min(1024, len(tokenized))

        idx = 0
        for batch_idx in tqdm(range(total_batches), desc=f'writing {filename}'):
            # Batch together samples for faster write
            batch = tokenized.shard(num_shards=total_batches, index=batch_idx, contiguous=True).with_format('numpy')
            arr_batch = np.concatenate(batch['ids'])
            # Write into mmap
            arr[idx : idx + len(arr_batch)] = arr_batch
            idx += len(arr_batch)
        arr.flush()
        print(f"{split} has {int(arr_len):,} tokens")

    # to read the bin files later, e.g. with numpy:
    # m = np.memmap('train.bin', dtype=np.uint16, mode='r')
