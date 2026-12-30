"""Xiangliu: a small language identifier. One file, NumPy only.

    from xiangliu_lid import Xiangliu
    model = Xiangliu.load("path/to/model/folder")
    model.identify("Bonjour tout le monde")   # Prediction("fra", "French", 0.99...)

The file format is safetensors, read here without the safetensors package, so
NumPy is the only dependency. `xiangliu.js` is the same model in JavaScript, and
tests/test_parity.py holds the two to the same answers.
"""

from __future__ import annotations

import json
import struct
import sys
import unicodedata
from pathlib import Path
from typing import Iterable, NamedTuple, Sequence

import numpy as np

__all__ = ["Prediction", "Xiangliu", "clean", "ngram_ids"]
__version__ = "1.0.0"

FNV_OFFSET = 2166136261
FNV_PRIME = 16777619
SECOND_PRIME = 2654435761
SPACE = 32
UNDETERMINED = "und"
MAX_CHARACTERS = 100_000  # of the input; nothing past this is read
MAX_LETTERS = 20_000  # of the cleaned text; far more than the answer needs


class _KeepLettersAndMarks(dict):
    """A `str.translate` table: letters and marks stay, anything else is a space."""

    def __missing__(self, codepoint: int) -> int:
        kept = unicodedata.category(chr(codepoint))[0] in "LM"
        self[codepoint] = codepoint if kept else SPACE
        return self[codepoint]


_TABLE = _KeepLettersAndMarks()


def clean(text: str) -> str:
    """Normalize text: NFC, lower case, runs of non-letters become one space."""
    return " ".join(unicodedata.normalize("NFC", text).lower().translate(_TABLE).split())


def _limited(cleaned: str) -> str:
    return cleaned[:MAX_LETTERS].rstrip(" ") if len(cleaned) > MAX_LETTERS else cleaned


def ngram_ids(cleaned: str, orders: int, buckets: int) -> np.ndarray:
    """Hash every character n-gram of length 1 to `orders` to two table rows.

    The text is padded with one space on each side, so word starts and ends count.
    The hash is 32-bit FNV-1a over code points, extended one character at a time. Each
    n-gram reads two rows, taken from different bits of that hash, so two n-grams
    rarely share both. `buckets` is a power of two. At most MAX_LETTERS characters are read.
    """
    cleaned = _limited(cleaned)
    if not cleaned:
        return np.empty(0, dtype=np.int64)
    chars = np.frombuffer(f" {cleaned} ".encode("utf-32-le"), dtype=np.uint32)
    found = []
    hashes = np.full(chars.size, FNV_OFFSET, dtype=np.uint32)
    for order in range(1, orders + 1):
        count = chars.size - order + 1
        if count <= 0:
            break
        hashes = (hashes[:count] ^ chars[order - 1:]) * np.uint32(FNV_PRIME)
        first = (hashes ^ (hashes >> np.uint32(15))) & np.uint32(buckets - 1)
        second = (hashes * np.uint32(SECOND_PRIME) >> np.uint32(9)) & np.uint32(buckets - 1)
        if order == 1:  # A lone space says nothing about the language.
            first, second = first[chars != SPACE], second[chars != SPACE]
        found += [first, second]
    return np.concatenate(found).astype(np.int64)


def _read_safetensors(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    raw = path.read_bytes()
    header_size = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + header_size])
    metadata = header.pop("__metadata__", {})
    kinds = {"I8": np.int8, "F32": np.float32}
    body = 8 + header_size
    tensors = {}
    for name, info in header.items():
        start, end = info["data_offsets"]
        kind = np.dtype(kinds[info["dtype"]])
        tensors[name] = np.frombuffer(raw, dtype=kind, count=(end - start) // kind.itemsize, offset=body + start).reshape(info["shape"])
    return tensors, metadata


class Prediction(NamedTuple):
    code: str
    """ISO 639-3 code, or "und" when the text has no letters."""
    name: str
    probability: float


class Xiangliu:
    """Hashed character n-grams, averaged, then a small network."""

    def __init__(self, folder: str | Path):
        folder = Path(folder)
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        tensors, _ = _read_safetensors(folder / "model.safetensors")
        self.config = config
        self.orders = int(config["ngram_orders"])
        self.buckets = int(config["buckets"])
        self.codes: list[str] = [entry["code"] for entry in config["languages"]]
        self.names: list[str] = [entry["name"] for entry in config["languages"]]
        self._index = {code: i for i, code in enumerate(self.codes)}
        self._embedding = tensors["embedding"]
        self._embedding_scale = float(config["embedding_scale"])
        self._hidden_w = tensors["hidden.weight"].astype(np.float64)
        self._hidden_b = tensors["hidden.bias"].astype(np.float64)
        self._output_w = tensors["output.weight"].astype(np.float64)
        self._output_b = tensors["output.bias"].astype(np.float64)
        self._temp_base = float(config["temperature_base"])
        self._temp_short = float(config["temperature_short"])

    @classmethod
    def load(cls, folder: str | Path | None = None) -> "Xiangliu":
        """Load a model folder. With no argument, the folder holding this file."""
        return cls(Path(folder) if folder is not None else Path(__file__).resolve().parent)

    def _logits(self, cleaned: str) -> np.ndarray | None:
        ids = ngram_ids(cleaned, self.orders, self.buckets)
        if ids.size == 0:
            return None
        pooled = self._embedding[ids].mean(axis=0) * self._embedding_scale
        hidden = np.maximum(self._hidden_w @ pooled + self._hidden_b, 0.0)
        logits = self._output_w @ hidden + self._output_b
        temperature = self._temp_base + self._temp_short / np.sqrt(max(len(cleaned), 1))
        return logits / temperature

    def _allowed(self, only: Iterable[str] | str | None) -> np.ndarray | None:
        if only is None:
            return None
        codes = [only] if isinstance(only, str) else list(only)
        if not codes:
            raise ValueError("only= must name at least one language")
        allowed = np.zeros(len(self.codes), dtype=bool)
        for code in codes:
            if code not in self._index:
                raise KeyError(f"unknown language code: {code!r}")
            allowed[self._index[code]] = True
        return allowed

    def probabilities(self, text: str, only: Iterable[str] | None = None) -> np.ndarray | None:
        """Probability per language, in `self.codes` order. None if the text has no letters."""
        allowed = self._allowed(only)
        logits = self._logits(_limited(clean(text[:MAX_CHARACTERS])))
        if logits is None:
            return None
        if allowed is not None:
            logits = np.where(allowed, logits, -np.inf)
        logits = logits - logits.max()
        weights = np.exp(logits)
        return weights / weights.sum()

    def top(self, text: str, k: int = 3, only: Iterable[str] | None = None) -> list[Prediction]:
        """The `k` most likely languages, best first."""
        if k < 0:
            raise ValueError("k must not be negative")
        probabilities = self.probabilities(text, only)
        if probabilities is None:
            return [Prediction(UNDETERMINED, "Undetermined", 0.0)][:k]
        order = np.argsort(-probabilities, kind="stable")[:k]
        return [Prediction(self.codes[i], self.names[i], float(probabilities[i])) for i in order]

    def identify(self, text: str, only: Iterable[str] | None = None) -> Prediction:
        """The most likely language. `only` restricts the choice to the given codes."""
        return self.top(text, 1, only)[0]


def _read_lines(stream) -> Iterable[str]:
    """Each line's first MAX_CHARACTERS characters; the rest of a longer line is read and dropped."""
    while True:
        line = stream.readline(MAX_CHARACTERS)
        if not line:
            return
        if not line.endswith("\n"):
            while True:
                rest = stream.readline(MAX_CHARACTERS)
                if not rest or rest.endswith("\n"):
                    break
        yield line.rstrip("\n")


def main(argv: Sequence[str] | None = None) -> int:
    """Read lines from stdin, or take text as arguments. Prints code, probability, text."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    # Bad bytes in the input must not stop the rest of it.
    sys.stdin.reconfigure(errors="replace")
    sys.stdout.reconfigure(errors="backslashreplace")
    model = Xiangliu.load()
    lines = [" ".join(arguments)[:MAX_CHARACTERS]] if arguments else _read_lines(sys.stdin)
    for line in lines:
        prediction = model.identify(line)
        print(f"{prediction.code}\t{prediction.probability:.4f}\t{line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
