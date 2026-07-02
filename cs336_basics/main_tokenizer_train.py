
import os
import tokenizer


rootdir = '/home/sgozel/versioned/standford-cs336/cs336-assignment1-basics/'

# input_path = "simple_input.txt"
# input_path = os.path.join(rootdir, 'cs336_basics', input_path)

input_path = "TinyStoriesV2-GPT4-valid.txt"
input_path = os.path.join(rootdir, 'data', input_path)

special_tokens = ["<|endoftext|>"]

vocab, merges = tokenizer.train_bpe(input_path, int(300), special_tokens)

