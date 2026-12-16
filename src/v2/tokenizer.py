"""Pure from-scratch Chinese character tokenizer with atomic structural tags.

Supports atomic special tokens:
  <PAD>, <BOS>, <EOS>, <UNK>,
  <MEM>, </MEM>, <USR>, </USR>, <THINK>, </THINK>, <REPLY>, </REPLY>
so structural boundaries occupy single token slots and are easy to inspect in white-box attention.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable


SPECIAL_TOKENS = [
    "<PAD>",
    "<BOS>",
    "<EOS>",
    "<UNK>",
    "<MEM>",
    "</MEM>",
    "<USR>",
    "</USR>",
    "<THINK>",
    "</THINK>",
    "<REPLY>",
    "</REPLY>",
]

_TAG_PATTERN = re.compile(
    "(" + "|".join(re.escape(tok) for tok in SPECIAL_TOKENS) + ")"
)


class CharTokenizer:
    """Zero-dependency character-level tokenizer with atomic structural tags."""

    def __init__(self, vocab: list[str] | None = None) -> None:
        if vocab is None:
            vocab = list(SPECIAL_TOKENS)
        self.itos: list[str] = list(vocab)
        self.stoi: dict[str, int] = {tok: i for i, tok in enumerate(self.itos)}

        self.pad_id = self.stoi["<PAD>"]
        self.bos_id = self.stoi["<BOS>"]
        self.eos_id = self.stoi["<EOS>"]
        self.unk_id = self.stoi["<UNK>"]
        self.mem_start_id = self.stoi["<MEM>"]
        self.mem_end_id = self.stoi["</MEM>"]
        self.usr_start_id = self.stoi["<USR>"]
        self.usr_end_id = self.stoi["</USR>"]
        self.think_start_id = self.stoi["<THINK>"]
        self.think_end_id = self.stoi["</THINK>"]
        self.reply_start_id = self.stoi["<REPLY>"]
        self.reply_end_id = self.stoi["</REPLY>"]

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @classmethod
    def fit(cls, texts: Iterable[str]) -> "CharTokenizer":
        """Build vocabulary deterministically from a collection of formatted texts."""
        chars: set[str] = set()
        for text in texts:
            parts = _TAG_PATTERN.split(text)
            for part in parts:
                if not part or part in SPECIAL_TOKENS:
                    continue
                for ch in part:
                    chars.add(ch)
        vocab = list(SPECIAL_TOKENS) + sorted(chars)
        return cls(vocab=vocab)

    def tokenize(self, text: str) -> list[str]:
        tokens: list[str] = []
        for part in _TAG_PATTERN.split(text):
            if not part:
                continue
            if part in self.stoi:
                tokens.append(part)
            else:
                tokens.extend(list(part))
        return tokens

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = [self.stoi.get(tok, self.unk_id) for tok in self.tokenize(text)]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: Iterable[int], skip_special: bool = False) -> str:
        out: list[str] = []
        skip_set = {"<PAD>", "<BOS>", "<EOS>"} if skip_special else set()
        for idx in ids:
            tok = self.itos[int(idx)] if 0 <= int(idx) < len(self.itos) else "<UNK>"
            if tok in skip_set:
                continue
            out.append(tok)
        return "".join(out)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"vocab": self.itos}, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(vocab=data["vocab"])
