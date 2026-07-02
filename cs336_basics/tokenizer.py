"""
Simple implementation from scratch of Byte-Pair Encoding (BPE)
"""

import regex as re
from collections import Counter
import warnings



def split_on_special_tokens(text: str, special_tokens: list[str]) -> list[str]:
    """
    Split text on occurrences of special tokens, keeping the special
    tokens themselves as separate elements in the output list.

    Parameters
    ----------
    test : str
        input string
    special_tokens : list[str]
        list of special string tokens to exclude from pre-tokenization
    
    Returns
    -------
    out : list[str]
        list of substrings of the input text, where special tokens are separated

    Example
    -------
    >> out = split_on_special_tokens("Hello world<|endoftext|>Goodbye world", ["<|endoftext|>"])
    ['Hello world', '<|endoftext|>', 'Goodbye world']
    """

    if not special_tokens:
        return [text]
    sorted_tokens = sorted(special_tokens, key=len, reverse=True)
    pattern = "(" + "|".join(re.escape(tok) for tok in sorted_tokens) + ")"
    return re.split(pattern, text)



# for pattern, use for instance:
# pattern = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
# see : https://github.com/openai/tiktoken/pull/234/changes
def pretokenize(text: str, special_tokens: list[str], pattern: re.Pattern) -> Counter:
    """
    Split text into pre-tokens (words) using the given regex pattern,
    skipping special tokens, and convert each pre-token into a tuple
    of single bytes -- the initial symbol sequence BPE merges operate on.

    Word counts are aggregated via Counter so that the merge-counting
    step (next stage of training) only needs to process each unique
    word once, weighted by its frequency, instead of every occurrence.

    Parameters
    ----------
    text : str
        input text string
    special_tokens : list[str]
        list of special string tokens to exclude from pre-tokenization
    pattern : re.Pattern
        compiled regex pattern used to split text into pre-tokens
        (words / word-fragments), applied only to non-special chunks

    Returns
    -------
    word_freqs : collection.Counter
        maps each pre-token, represented as a tuple of single-byte
        `bytes` objects (e.g. (b'l', b'o', b'w')), to the number of
        times it occurred in the input text
    """
    
    # identify and split the special tokens
    chunks = split_on_special_tokens(text, special_tokens)
    
    word_freqs = Counter()

    for chunk in chunks:
        if chunk in special_tokens:
            continue  # skip special tokens themselves -- not fed into BPE merging
        # use the input pattern to split the chunk into "words"
        words = pattern.finditer(chunk)
        for match in words:
            word = match.group() # extract string element
            word_bytes = word.encode("utf-8") # word_bytes is a sequence of bytes
            # list(word_bytes) ---> the actual sequence of integers (bytes), each element 0<=x<=255
            # 
            # CAUTION ! word_bytes[0] ---> returns an INT, not a byte object !
            # Thus, need to care about the syntax below

            # Now split each individual byte from the bytes into a tuple of "length-1" bytes
            symbol_tuple = tuple(bytes([b]) for b in word_bytes)
            
            # count the occurence frequency of this tuple of "length-1" bytes
            word_freqs[symbol_tuple] += 1

    return word_freqs



def get_pair_counts(word_freqs: Counter) -> Counter:
    """
    Count occurrences of every adjacent symbol pair across all words,
    weighted by each word's frequency in the corpus.

    Parameters
    ----------
    word_freqs : collections.Counter
        maps each word, represented as a tuple of `bytes` symbols,
        to the number of times it occurred in the corpus

    Returns
    -------
    pair_counts : collections.Counter
        maps each adjacent symbol pair (bytes, bytes) to its total
        weighted frequency across the corpus
    """
    pair_counts = Counter()
    for word, freq in word_freqs.items():
        for i in range(len(word) - 1):
            pair = (word[i], word[i + 1])
            pair_counts[pair] += freq
    return pair_counts



def merge_pair(pair: tuple[bytes, bytes], word_freqs: Counter) -> Counter:
    """
    Replace every adjacent occurrence of `pair` with its merged symbol,
    across all words in word_freqs.

    Parameters
    ----------
    pair : tuple[bytes, bytes]
        the two adjacent symbols to merge, e.g. (b'l', b'o')
    word_freqs : collections.Counter
        maps each word, represented as a tuple of `bytes` symbols,
        to the number of times it occurred in the corpus

    Returns
    -------
    new_word_freqs : collections.Counter
        word_freqs with every adjacent occurrence of `pair` replaced
        by the single merged symbol (pair[0] + pair[1])
    """
    merged_symbol = pair[0] + pair[1] # concatenation
    new_word_freqs = Counter()

    for word, freq in word_freqs.items():
        new_word = []
        i = 0
        while i < len(word):
            # check if pair occurs at this position
            if i < len(word) - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
                new_word.append(merged_symbol)
                i += 2
            else:
                new_word.append(word[i])
                i += 1
        new_word_freqs[tuple(new_word)] = freq

    return new_word_freqs



def get_best_pair(pair_counts: Counter) -> tuple[bytes, bytes]:
    """
    Identify the pair to merge next: the pair with the highest frequency,
    breaking ties by preferring the lexicographically greater pair.

    Parameters
    ----------
    pair_counts : collections.Counter
        maps each adjacent symbol pair (bytes, bytes) to its total
        weighted frequency across the corpus

    Returns
    -------
    best_pair : tuple[bytes, bytes]
        the pair to merge next
    """
    return max(pair_counts.items(), key=lambda item: (item[1], item[0]))[0]



def train_bpe(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str],
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    Train a byte-level BPE tokenizer on the contents of a text file.

    Parameters
    ----------
    input_path : str
        path to a text file containing the training corpus
    vocab_size : int
        desired final vocabulary size (includes the 256 base byte
        tokens, all special tokens, and every merge performed)
    special_tokens : list[str]
        list of special token strings (e.g. "<|endoftext|>") to add
        to the vocabulary as atomic units, never split or merged

    Returns
    -------
    vocab : dict[int, bytes]
        mapping from token ID to token bytes
    merges : list[tuple[bytes, bytes]]
        ordered list of BPE merges performed during training,
        in the order they were learned
    """

    if vocab_size < 256 + len(special_tokens):
        raise RuntimeError('vocab_size is too small : allow for at least 256 + len(special_tokens)')

    # read the corpus
    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()

    # initialize vocab with the 256 base byte tokens
    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    # this makes sure that any UTF-8 string will decompose into 
    # a sequence of elements of the vocabulary

    # reserve IDs for special tokens right after the base bytes
    for special_token in special_tokens:
        new_id = len(vocab)
        vocab[new_id] = special_token.encode("utf-8")

    # pre-tokenize the corpus into word_freqs
    # 
    # for the regex, see:
    #   https://github.com/openai/tiktoken/pull/234/changes
    pattern_str = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    pattern = re.compile(pattern_str)
    word_freqs = pretokenize(text, special_tokens, pattern)

    # iteratively merge the most frequent pair until vocab_size is reached
    merges: list[tuple[bytes, bytes]] = []

    num_merges = vocab_size - len(vocab)
    for _ in range(num_merges):

        # count the frequency of each pair
        pair_counts = get_pair_counts(word_freqs)
        if not pair_counts:
            break  # no more pairs left to merge (corpus exhausted)

        # extract the pair to be merged : most frequent one and lexicographically largest one
        best_pair = get_best_pair(pair_counts)
        
        # add the best pair to the list of pairs
        merges.append(best_pair)

        # identify the integer ID
        new_id = len(vocab)

        # add the pair to the vocabulary as a single bytes object
        vocab[new_id] = best_pair[0] + best_pair[1] # concatenation of bytes objects

        # merge all occurences of the best pair in the word_freqs
        word_freqs = merge_pair(best_pair, word_freqs)

    if len(vocab) < vocab_size:    
        warnings.warn(
            f"Corpus exhausted: only reached vocab_size={len(vocab)}, "
            f"requested {vocab_size}. No more mergeable pairs remain."
        )

    return vocab, merges
