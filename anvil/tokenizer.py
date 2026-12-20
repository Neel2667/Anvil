"""A compact educational byte-level BPE tokenizer.

The trainer intentionally favors readability over performance and should only
be used on small corpora. For real multi-billion-token training, reuse the
base model's tokenizer or use a production tokenizer trainer.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable


class BPETokenizer:
    def __init__(self, merges: Iterable[tuple[int, int]] = ()) -> None:
        self.merges = [(int(left), int(right)) for left, right in merges]
        self.pieces: list[bytes] = [bytes((byte,)) for byte in range(256)]
        self.ranks: dict[tuple[int, int], int] = {}
        for rank, pair in enumerate(self.merges):
            left, right = pair
            if left >= len(self.pieces) or right >= len(self.pieces):
                raise ValueError(f"merge {pair} references a token that does not exist yet")
            self.ranks[pair] = rank
            self.pieces.append(self.pieces[left] + self.pieces[right])

    @property
    def vocab_size(self) -> int:
        return len(self.pieces)

    @classmethod
    def train(cls, text: str, vocab_size: int = 512) -> "BPETokenizer":
        if vocab_size < 256:
            raise ValueError("byte-level BPE vocab_size must be at least 256")
        if not text:
            raise ValueError("cannot train a tokenizer on empty text")
        sequences = [list(line.encode("utf-8")) for line in text.splitlines(keepends=True)]
        if not sequences:
            sequences = [list(text.encode("utf-8"))]
        merges: list[tuple[int, int]] = []
        pieces = [bytes((byte,)) for byte in range(256)]

        while len(pieces) < vocab_size:
            counts: Counter[tuple[int, int]] = Counter()
            for sequence in sequences:
                counts.update(zip(sequence, sequence[1:]))
            if not counts:
                break
            # Highest frequency wins; lexicographic tie-break makes training reproducible.
            pair, frequency = min(counts.items(), key=lambda item: (-item[1], item[0]))
            if frequency < 2:
                break
            left, right = pair
            merged_id = len(pieces)
            merged_piece = pieces[left] + pieces[right]
            new_sequences: list[list[int]] = []
            for sequence in sequences:
                result: list[int] = []
                index = 0
                while index < len(sequence):
                    if index + 1 < len(sequence) and sequence[index] == left and sequence[index + 1] == right:
                        result.append(merged_id)
                        index += 2
                    else:
                        result.append(sequence[index])
                        index += 1
                new_sequences.append(result)
            sequences = new_sequences
            merges.append(pair)
            pieces.append(merged_piece)
        return cls(merges)

    def encode(self, text: str) -> list[int]:
        tokens = list(text.encode("utf-8"))
        # Applying merges in learned rank order is the simple reference algorithm.
        for left, right in self.merges:
            merged_id = 256 + self.ranks[(left, right)]
            result: list[int] = []
            index = 0
            while index < len(tokens):
                if index + 1 < len(tokens) and tokens[index] == left and tokens[index + 1] == right:
                    result.append(merged_id)
                    index += 2
                else:
                    result.append(tokens[index])
                    index += 1
            tokens = result
        return tokens

    def decode(self, token_ids: Iterable[int]) -> str:
        raw = bytearray()
        for token_id in token_ids:
            if token_id < 0 or token_id >= len(self.pieces):
                raise ValueError(f"token id {token_id} is outside vocabulary")
            raw.extend(self.pieces[token_id])
        return raw.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        payload = {"format": "anvil-byte-bpe-v1", "merges": self.merges}
        Path(path).write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != "anvil-byte-bpe-v1":
            raise ValueError("unsupported tokenizer format")
        return cls(payload["merges"])
