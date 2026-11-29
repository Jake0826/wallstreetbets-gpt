import re
import pandas as pd 
import pickle
import yaml
from tqdm import tqdm 
from pathlib import Path
from collections import Counter

class Tokenizer:

    # Ordered list (not a set) so special-token IDs are stable across runs:
    # <|unk|>=256, <|endoftext|>=257, <|startoftext|>=258, <|body|>=259, <|title|>=260
    SPECIAL_TOKENS = [
        "<|unk|>", "<|endoftext|>", "<|startoftext|>", "<|body|>", "<|title|>"
    ]

    def __init__(self):
        self.merges = {} 
        self.vocab = {} 
        self.special_token_to_id = {token: 256 + i for i, token in enumerate(self.SPECIAL_TOKENS)}
        self._build_vocab()

    @classmethod
    def from_file(cls, csv_path: str, vocab_size: int, max_chars: int = 10_000_000):
        tokenizer = cls()
        training_text = cls._load_data(csv_path, max_chars)
        tokenizer.train(training_text, vocab_size)
        return tokenizer

    @classmethod
    def load(cls, directory: str = ''):
        tokenizer = cls()
        with open(Path(directory) / 'tokenizer.pkl', 'rb') as f:
            data = pickle.load(f)
        tokenizer.vocab = data['vocab']
        tokenizer.merges = data['merges']
        if 'special_token_to_id' in data:
            tokenizer.special_token_to_id = data['special_token_to_id']
        tokenizer._build_vocab()
        return tokenizer 

    def train(self, text: str, vocab_size: int):
        ids = list(text.encode('utf-8'))
        num_merges = vocab_size - 256 - len(self.SPECIAL_TOKENS)
        for i in tqdm(range(num_merges)):
            pair_frequencies = self._compute_pair_frequencies(ids) 
            most_common_pair =  max(pair_frequencies, key=pair_frequencies.get)  # type: ignore
            idx = 256 + len(self.SPECIAL_TOKENS) + i 
            ids = self._merge(ids, most_common_pair, idx)
            self.merges[most_common_pair] = idx
        self._build_vocab()

    def save(self, directory: str = '') -> None:
        dir_path = Path(directory)
        dir_path.mkdir(parents=True, exist_ok=True)
        with open(dir_path / 'tokenizer.pkl', 'wb') as f:
            pickle.dump({'vocab': self.vocab, 'merges': self.merges,
                         'special_token_to_id': self.special_token_to_id}, f)
        
    def encode(self, text):
        special_pattern = '(' + '|'.join(re.escape(token) for token in self.SPECIAL_TOKENS) + ')'
        special_chunks = re.split(special_pattern, text)

        ids = []
        for part in tqdm(special_chunks, desc="Encoding", unit="chunk"):
            if part in self.SPECIAL_TOKENS:
                ids.append(self.special_token_to_id[part])
            else:
                ids_chunk = list(part.encode('utf-8'))
                while len(ids_chunk) >= 2:
                    pairs = self._compute_pair_frequencies(ids_chunk)
                    valid_pairs = [p for p in pairs if p in self.merges]
                    if not valid_pairs:
                        break
                    pair = min(valid_pairs, key = lambda p: self.merges[p])
                    idx = self.merges[pair]
                    ids_chunk = self._merge(ids_chunk, pair, idx)
                ids.extend(ids_chunk)
        return ids 
    
    def decode(self, ids):
        ids = b"".join(self.vocab[idx] for idx in ids)
        text = ids.decode('utf-8', errors='replace')
        return text  


    def _build_vocab(self):
        self.vocab = {idx: bytes([idx]) for idx in range(256)}
        for token, idx in self.special_token_to_id.items():
            self.vocab[idx] = token.encode('utf-8')
        for (p0, p1), idx in self.merges.items():
            self.vocab[idx] = self.vocab[p0] + self.vocab[p1]

    @staticmethod
    def _merge(ids, pair, idx):
        new_ids = []
        i = 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i+1] == pair[1]:
                new_ids.append(idx)
                i += 2
            else:
                new_ids.append(ids[i])
                i += 1
        return new_ids
    
    @staticmethod
    def _compute_pair_frequencies(ids):
        return Counter(zip(ids, ids[1:]))

    @staticmethod
    def _load_data(csv_path: str, max_chars = None):
        data = pd.read_csv(csv_path).dropna(subset=['title', 'body']).sample(frac=1, random_state=42) #shuffle
        data['cleaned'] = (
            "<|startoftext|>" +
            "<|title|>" + data['title'].fillna('').astype(str) + 
            "<|body|>" + data['body'].fillna('').astype(str) + 
            "<|endoftext|>"
        )
        training_text = ''.join(data['cleaned'].tolist())
        if max_chars:
            training_text = training_text[:max_chars]

        return training_text
    