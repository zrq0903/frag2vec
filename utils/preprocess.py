"""Stream FinaleDB fragments as inputs for a fragment-level masked DNA model.

Input per fragment (BED-style, 0-based, half-open coordinates):
    [CLS] 50-bp left flank [CUT] 70..270-bp body [CUT] 50-bp right flank

Pretraining policy:
    * 50% reverse-complement augmentation (ignore FinaleDB read-pair strand).
    * Keep [CLS] and both [CUT] tokens visible.
    * Mask 30% of nucleotides within 10 bp of either CUT (on both sides).
    * Mask 15% of other nucleotides.
    * Return targets only at masked positions (other targets are -100).
    * Re-mask on every iteration/epoch; do not precompute fixed masks.
    * Optional Tabix-indexed region sampling across files for sample mixing.

Reference:
    - .fa/.fasta/.fna (requires pysam and a matching .fai index)
    - .2bit (requires py2bit)

Requires: numpy, torch, and either pysam or py2bit.

Preview from the command line:
    python preprocess.py --reference hg38.2bit \
        --frags '/path/to/*.hg38.frag.gz' --preview 2

Use as a PyTorch IterableDataset:
    from torch.utils.data import DataLoader
    from preprocess import FragmentMLMDataset, collate_fragments

    ds = FragmentMLMDataset('/path/to/*.hg38.frag.gz', 'hg38.2bit')
    loader = DataLoader(ds, batch_size=32, num_workers=4,
                        collate_fn=collate_fragments)
    for batch in loader:
        # batch: input_ids, attention_mask, labels, fragment_length, sample_id
        ...

Notes:
    - .frag.gz is already one row per fragment; no paired-read reconstruction.
    - .tbi is not required for sequential streaming.
    - Each fragment is kept once, including repeated coordinates (observations).
    - The fourth column (MAPQ) is NOT filtered by default.
    - A genome-build mismatch or incompatible contig naming will skip records.
    - DataLoader workers are assigned different input files. When using a
      single .frag.gz file, set num_workers=0 (or 1) for this implementation.
    - Indexed mode requires .frag.gz.tbi sidecars (BGZF + Tabix BED index).
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import glob
import gzip
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info


# Nucleotide IDs are deliberately compact for storage; use torch.long for MLM.
A, C, G, T = 0, 1, 2, 3
PAD, CLS, CUT, MASK = 4, 5, 6, 7
VOCAB_SIZE = 8
IGNORE_INDEX = -100
ID_TO_TOKEN = ["A", "C", "G", "T", "[PAD]", "[CLS]", "[CUT]", "[MASK]"]

_BASE_LOOKUP = np.full(256, 255, dtype=np.uint8)
for _char, _idx in (("A", A), ("C", C), ("G", G), ("T", T)):
    _BASE_LOOKUP[ord(_char)] = _idx
    _BASE_LOOKUP[ord(_char.lower())] = _idx

_RC_TABLE = str.maketrans("ACGTacgt", "TGCAtgca")


@dataclass(frozen=True)
class Config:
    min_length: int = 70
    max_length: int = 270
    flank: int = 50
    near_cut_bp: int = 20
    mask_prob: float = 0.15
    near_cut_mask_prob: float = 0.30
    reverse_complement_prob: float = 0.50
    min_mapq: Optional[int] = None
    reference_cache_bp: int = 1_000_000
    shuffle_buffer: int = 4096

    def __post_init__(self) -> None:
        if not (1 <= self.min_length <= self.max_length):
            raise ValueError("Require 1 <= min_length <= max_length")
        if self.flank < 0 or self.near_cut_bp < 0:
            raise ValueError("Flank sizes and near_cut_bp must be nonnegative")
        for name in ("mask_prob", "near_cut_mask_prob", "reverse_complement_prob"):
            p = getattr(self, name)
            if not 0 <= p <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.reference_cache_bp < 0 or self.shuffle_buffer < 0:
            raise ValueError("reference_cache_bp and shuffle_buffer must be nonnegative")


def reverse_complement(seq: str) -> str:
    """Reverse complement the full reference window, swapping both flanks."""
    return seq.translate(_RC_TABLE)[::-1]


def encode_fragment_window(window: str, fragment_length: int, flank: int) -> np.ndarray:
    """Encode left flank + body + right flank with visible CLS/CUT markers.

    `window` has already been reverse-complemented, if augmentation selected.
    The result is uint8 with `fragment_length + 2*flank + 3` tokens.
    """
    expected = fragment_length + 2 * flank
    if len(window) != expected:
        raise ValueError(f"Expected window of {expected} bp, got {len(window)}")

    bases = _BASE_LOOKUP[np.frombuffer(window.encode("ascii"), dtype=np.uint8)]
    if np.any(bases == 255):
        raise ValueError("Reference window has non-ACGT nucleotide(s)")

    left_cut = 1 + flank
    right_cut = left_cut + 1 + fragment_length
    ids = np.empty(expected + 3, dtype=np.uint8)
    ids[0] = CLS
    ids[1:left_cut] = bases[:flank]
    ids[left_cut] = CUT
    ids[left_cut + 1:right_cut] = bases[flank:flank + fragment_length]
    ids[right_cut] = CUT
    ids[right_cut + 1:] = bases[flank + fragment_length:]
    return ids


def mask_fragment(
    token_ids: np.ndarray, rng: np.random.Generator, config: Config
) -> tuple[np.ndarray, np.ndarray]:
    """Mask bases near CUT with higher probability; predict masked bases only.

    Every selected base becomes [MASK] (no 80/10/10 replacement policy).
    Returns (masked_input_ids, labels), with IGNORE_INDEX elsewhere.
    """
    cut_positions = np.flatnonzero(token_ids == CUT)
    if len(cut_positions) != 2:
        raise ValueError("Expected exactly two CUT tokens")

    is_base = token_ids <= T
    probabilities = np.full(len(token_ids), config.mask_prob, dtype=np.float32)
    for cut in cut_positions:
        lo = max(0, int(cut) - config.near_cut_bp)
        hi = min(len(token_ids), int(cut) + config.near_cut_bp + 1)
        probabilities[lo:hi] = config.near_cut_mask_prob

    selected = (rng.random(len(token_ids)) < probabilities) & is_base
    if not np.any(selected) and np.any(is_base):
        # Ensure a defined, nonempty MLM loss, including for tiny test inputs.
        candidates = np.flatnonzero(is_base)
        selected[int(rng.choice(candidates))] = True

    labels = np.full(len(token_ids), IGNORE_INDEX, dtype=np.int64)
    labels[selected] = token_ids[selected]
    masked = token_ids.copy()
    masked[selected] = MASK
    return masked, labels


class Genome:
    """Small adapter for indexed FASTA (pysam) and .2bit (py2bit)."""

    def __init__(self, path: str):
        self.path = path
        if path.lower().endswith(".2bit"):
            try:
                import py2bit
            except ImportError as exc:
                raise ImportError("Install py2bit for .2bit references: pip install py2bit") from exc
            self.backend = py2bit.open(path)
            self.sizes = self.backend.chroms()
            self._twobit = True
        else:
            try:
                import pysam
            except ImportError as exc:
                raise ImportError("Install pysam for FASTA references: pip install pysam") from exc
            self.backend = pysam.FastaFile(path)
            self.sizes = dict(zip(self.backend.references, self.backend.lengths))
            self._twobit = False

    def fetch(self, chrom: str, start: int, end: int) -> str:
        if self._twobit:
            return self.backend.sequence(chrom, start, end).upper()
        return self.backend.fetch(chrom, start, end).upper()

    def close(self) -> None:
        self.backend.close()


class ReferenceCache:
    """Cache reference chunks because FinaleDB rows are position-sorted."""

    def __init__(self, genome: Genome, cache_bp: int):
        self.genome = genome
        self.cache_bp = cache_bp
        self.chrom = None
        self.start = 0
        self.end = 0
        self.sequence = ""

    def fetch(self, chrom: str, start: int, end: int) -> str:
        if self.chrom == chrom and self.start <= start and end <= self.end:
            return self.sequence[start - self.start:end - self.start]
        if self.cache_bp <= 0:
            return self.genome.fetch(chrom, start, end)
        size = self.genome.sizes[chrom]
        chunk_start = (start // self.cache_bp) * self.cache_bp
        chunk_end = min(size, max(chunk_start + self.cache_bp, end))
        self.chrom = chrom
        self.start = chunk_start
        self.end = chunk_end
        self.sequence = self.genome.fetch(chrom, chunk_start, chunk_end)
        return self.sequence[start - chunk_start:end - chunk_start]


def _expand_paths(paths: str | Path | Sequence[str | Path]) -> list[str]:
    patterns = [paths] if isinstance(paths, (str, Path)) else paths
    expanded = []
    for pattern in patterns:
        matches = sorted(glob.glob(str(pattern)))
        expanded.extend(p for p in matches if Path(p).is_file())
    expanded = sorted(set(expanded))
    if not expanded:
        raise FileNotFoundError(f"No fragment files match: {patterns}")
    return expanded


def _shuffle_stream(stream: Iterator, rng: random.Random, capacity: int) -> Iterator:
    """Approximate streaming shuffle, without materializing the full dataset."""
    if capacity <= 1:
        yield from stream
        return
    buffer = []
    for item in stream:
        if len(buffer) < capacity:
            buffer.append(item)
        else:
            pick = rng.randrange(len(buffer))
            yield buffer[pick]
            buffer[pick] = item
    rng.shuffle(buffer)
    yield from buffer


class FragmentMLMDataset(IterableDataset):
    """On-the-fly sequence extraction, reverse complement, and dynamic MLM.

    File sharding, not line sharding, is used for DataLoader workers. Use
    num_workers <= number of fragment files, when possible.
    """

    def __init__(
        self,
        fragment_files: str | Path | Sequence[str | Path],
        reference: str | Path,
        config: Config | None = None,
        seed: int = 42,
    ):
        super().__init__()
        self.paths = _expand_paths(fragment_files)
        self.reference = str(reference)
        self.config = config or Config()
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Optional deterministic epoch reset for num_workers=0 only.

        For persistent_workers=True the worker-local RNG is kept alive, so
        epochs naturally consume new RNG states, regardless of this setting.
        """
        self.epoch = epoch
        self._rng_key = None

    def _rngs(self):
        """Worker-local, persistent RNG streams (not reseeded each __iter__)."""
        worker = get_worker_info()
        key = (None, self.epoch) if worker is None else (worker.id, worker.seed)
        if getattr(self, "_rng_key", None) != key:
            seed = (self.seed + self.epoch * 1_000_003) if worker is None else (self.seed + worker.seed)
            self._py_rng = random.Random(seed)
            self._np_rng = np.random.default_rng(seed)
            self._rng_key = key
        return self._py_rng, self._np_rng

    def _records(self, paths: list[str], cache: ReferenceCache, rng: random.Random) -> Iterator:
        cfg = self.config
        rng.shuffle(paths)
        for path in paths:
            sample_id = Path(path).name.split(".")[0]
            opener = gzip.open if path.endswith((".gz", ".bgz")) else open
            with opener(path, "rt") as handle:
                for line in handle:
                    if not line.strip() or line.startswith("#"):
                        continue
                    fields = line.split()
                    if len(fields) < 3:
                        continue
                    chrom = fields[0]
                    try:
                        start, end = int(fields[1]), int(fields[2])
                    except ValueError:
                        continue
                    length = end - start
                    if not (cfg.min_length <= length <= cfg.max_length):
                        continue
                    if cfg.min_mapq is not None:
                        if len(fields) < 4:
                            continue
                        try:
                            if int(fields[3]) < cfg.min_mapq:
                                continue
                        except ValueError:
                            continue

                    # Coordinates are 0-based and half-open, as in BED files.
                    size = cache.genome.sizes.get(chrom)
                    if size is None or start < cfg.flank or end + cfg.flank > size:
                        continue

                    window = cache.fetch(chrom, start - cfg.flank, end + cfg.flank)
                    if len(window) != length + 2 * cfg.flank:
                        continue
                    # FinaleDB strand column encodes sequencing orientation,
                    # NOT which strand the double-stranded molecule belongs to.
                    # Randomize model orientation independently of that field.
                    if rng.random() < cfg.reverse_complement_prob:
                        window = reverse_complement(window)

                    try:
                        token_ids = encode_fragment_window(window, length, cfg.flank)
                    except (ValueError, UnicodeEncodeError):
                        continue
                    yield token_ids, length, sample_id

    def __iter__(self) -> Iterator[dict]:
        worker = get_worker_info()
        if worker is None:
            files = self.paths.copy()
        else:
            files = self.paths[worker.id::worker.num_workers]
        if not files:
            return

        py_rng, np_rng = self._rngs()
        genome = Genome(self.reference)
        try:
            cache = ReferenceCache(genome, self.config.reference_cache_bp)
            source = self._records(files, cache, py_rng)
            source = _shuffle_stream(source, py_rng, self.config.shuffle_buffer)
            for ids, length, sample_id in source:
                masked, labels = mask_fragment(ids, np_rng, self.config)
                yield {
                    "input_ids": torch.from_numpy(masked.astype(np.int64)),
                    "labels": torch.from_numpy(labels),
                    "fragment_length": length,
                    "sample_id": sample_id,
                }
        finally:
            genome.close()


class IndexedFragmentMLMDataset(FragmentMLMDataset):
    """LEAF-1-style short visits to many samples, using FinaleDB .tbi files.

    Each visit samples `fragments_per_visit` fragments distributed over
    `regions_per_visit` independently chosen genomic windows. File visits are
    shuffled every pass. Fragments are sampled uniformly *within each queried
    region*, not uniformly from all fragments genome-wide (important bias).

    One DataLoader epoch yields approximately `fragments_per_epoch` examples
    across all workers; individual workers divide that quota exactly.
    """

    def __init__(
        self,
        fragment_files: str | Path | Sequence[str | Path],
        reference: str | Path,
        config: Config | None = None,
        seed: int = 42,
        *,
        fragments_per_epoch: int = 100_000,
        fragments_per_visit: int = 8,
        regions_per_visit: int = 4,
        region_bp: int = 2_000,
        max_open_files: int = 16,
        autosomes_only: bool = True,
        index_open_errors_only: bool = False,
    ):
        super().__init__(fragment_files, reference, config, seed)
        if min(fragments_per_epoch, fragments_per_visit, regions_per_visit, region_bp, max_open_files) < 1:
            raise ValueError("Indexed sampler parameters must all be positive")
        if regions_per_visit > fragments_per_visit:
            raise ValueError("regions_per_visit cannot exceed fragments_per_visit")
        self.fragments_per_epoch = fragments_per_epoch
        self.fragments_per_visit = fragments_per_visit
        self.regions_per_visit = regions_per_visit
        self.region_bp = region_bp
        self.max_open_files = max_open_files
        self.autosomes_only = autosomes_only
        self.index_open_errors_only = index_open_errors_only
        for path in self.paths:
            if not Path(path + ".tbi").is_file() and not Path(path + ".csi").is_file():
                raise FileNotFoundError(f"Tabix index missing for {path} (.tbi or .csi)")

    def _sample_region(self, tbx, chrom, start, end, k, rng, genome):
        """Reservoir sample up to k eligible rows with midpoints in region."""
        found = []
        n_seen = 0
        cfg = self.config
        for line in tbx.fetch(chrom, start, end):
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                a, b = int(parts[1]), int(parts[2])
                if cfg.min_mapq is not None and (len(parts) < 4 or int(parts[3]) < cfg.min_mapq):
                    continue
            except ValueError:
                continue
            length = b - a
            if not (cfg.min_length <= length <= cfg.max_length):
                continue
            # Tabix fetch returns overlapping records, so restrict midpoints.
            if not (2 * start <= a + b < 2 * end):
                continue
            if a < cfg.flank or b + cfg.flank > genome.sizes[chrom]:
                continue
            n_seen += 1
            record = (chrom, a, b)
            if len(found) < k:
                found.append(record)
            else:
                i = rng.randrange(n_seen)
                if i < k:
                    found[i] = record
        rng.shuffle(found)
        return found

    def _sample_visit(self, tbx, genome, rng):
        """Sample from multiple independently selected genomic regions."""
        autosomes = {f"chr{i}" for i in range(1, 23)} | {str(i) for i in range(1, 23)}
        allow = autosomes if self.autosomes_only else autosomes | {"X", "Y", "chrX", "chrY"}
        chroms = [c for c in tbx.contigs
                  if c in allow and c in genome.sizes and genome.sizes[c] > self.region_bp + 2 * self.config.flank]
        if not chroms:
            return []
        sizes = [genome.sizes[c] for c in chroms]
        out = []
        base, extra = divmod(self.fragments_per_visit, self.regions_per_visit)
        for j in range(self.regions_per_visit):
            quota = base + (j < extra)
            chrom = rng.choices(chroms, weights=sizes, k=1)[0]
            max_start = genome.sizes[chrom] - self.region_bp - self.config.flank
            start = rng.randrange(self.config.flank, max_start + 1)
            out.extend(self._sample_region(tbx, chrom, start, start + self.region_bp, quota, rng, genome))
        rng.shuffle(out)
        return out

    def __iter__(self):
        try:
            import pysam
        except ImportError as exc:
            raise ImportError("Indexed sampling needs pysam: pip install pysam") from exc

        worker = get_worker_info()
        files = self.paths.copy() if worker is None else self.paths[worker.id::worker.num_workers]
        if not files:
            return
        if worker is None:
            quota = self.fragments_per_epoch
        else:
            quota = self.fragments_per_epoch // worker.num_workers
            if worker.id < self.fragments_per_epoch % worker.num_workers:
                quota += 1
        if quota == 0:
            return

        rng, mask_rng = self._rngs()
        genome = Genome(self.reference)
        # Random genomic jumps would defeat the 1-Mb sequential reference cache.
        cache = ReferenceCache(genome, 0)
        open_tbx = OrderedDict()
        emitted = 0
        failed_visits = 0
        paths = []
        try:
            while emitted < quota:
                if not paths:
                    paths = files.copy()
                    rng.shuffle(paths)
                path = paths.pop()
                if path not in open_tbx:
                    index = path + ".tbi" if Path(path + ".tbi").is_file() else path + ".csi"
                    if self.index_open_errors_only:
                        previous_verbosity = pysam.set_verbosity(1)  # HTS_LOG_ERROR
                        try:
                            tbx = pysam.TabixFile(path, index=index)
                        finally:
                            pysam.set_verbosity(previous_verbosity)
                    else:
                        tbx = pysam.TabixFile(path, index=index)
                    open_tbx[path] = tbx
                    if len(open_tbx) > self.max_open_files:
                        _, old = open_tbx.popitem(last=False)
                        old.close()
                else:
                    tbx = open_tbx[path]
                    open_tbx.move_to_end(path)

                records = self._sample_visit(tbx, genome, rng)
                if not records:
                    failed_visits += 1
                    if failed_visits > max(100, 10 * len(files)):
                        raise RuntimeError("No eligible fragments in too many random regions; check indexes, chromosome names, and filters")
                    continue
                failed_visits = 0
                sample_id = Path(path).name.split(".")[0]
                for chrom, start, end in records:
                    try:
                        window = cache.fetch(chrom, start - self.config.flank, end + self.config.flank)
                        if rng.random() < self.config.reverse_complement_prob:
                            window = reverse_complement(window)
                        ids = encode_fragment_window(window, end - start, self.config.flank)
                    except (ValueError, KeyError, UnicodeEncodeError):
                        continue
                    masked, labels = mask_fragment(ids, mask_rng, self.config)
                    yield {
                        "input_ids": torch.from_numpy(masked.astype(np.int64)),
                        "labels": torch.from_numpy(labels),
                        "fragment_length": end - start,
                        "sample_id": sample_id,
                    }
                    emitted += 1
                    if emitted >= quota:
                        break
        finally:
            for tbx in open_tbx.values():
                tbx.close()
            genome.close()


def collate_fragments(examples: list[dict]) -> dict:
    """Right-pad variable fragment lengths; padding is ignored by MLM loss."""
    if not examples:
        raise ValueError("Empty batch")
    batch_size = len(examples)
    max_tokens = max(len(example["input_ids"]) for example in examples)
    inputs = torch.full((batch_size, max_tokens), PAD, dtype=torch.long)
    labels = torch.full((batch_size, max_tokens), IGNORE_INDEX, dtype=torch.long)
    attention = torch.zeros((batch_size, max_tokens), dtype=torch.long)
    for i, example in enumerate(examples):
        n = len(example["input_ids"])
        inputs[i, :n] = example["input_ids"]
        labels[i, :n] = example["labels"]
        attention[i, :n] = 1
    return {
        "input_ids": inputs,
        "attention_mask": attention,
        "labels": labels,
        "fragment_length": torch.tensor(
            [e["fragment_length"] for e in examples], dtype=torch.long
        ),
        "sample_id": [e["sample_id"] for e in examples],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, help="Indexed FASTA or .2bit reference")
    parser.add_argument("--frags", nargs="+", required=True, help=".frag.gz files or quoted glob")
    parser.add_argument("--preview", type=int, default=2, help="Print this many training examples")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-length", type=int, default=70)
    parser.add_argument("--max-length", type=int, default=270)
    parser.add_argument("--flank", type=int, default=50)
    parser.add_argument("--near-cut-bp", type=int, default=20)
    parser.add_argument("--mask-prob", type=float, default=0.15)
    parser.add_argument("--near-cut-mask-prob", type=float, default=0.30)
    parser.add_argument("--rc-prob", type=float, default=0.50)
    parser.add_argument("--min-mapq", type=int, default=None)
    parser.add_argument("--shuffle-buffer", type=int, default=4096)
    parser.add_argument("--sampler", choices=("stream", "indexed"), default="stream",
                        help="Use .tbi files for shuffled, multi-region sample visits")
    parser.add_argument("--fragments-per-epoch", type=int, default=100000)
    parser.add_argument("--fragments-per-visit", type=int, default=8)
    parser.add_argument("--regions-per-visit", type=int, default=4)
    parser.add_argument("--region-bp", type=int, default=2000)
    parser.add_argument("--max-open-files", type=int, default=16)
    parser.add_argument("--include-sex-chromosomes", action="store_true")
    args = parser.parse_args()
    cfg = Config(
        min_length=args.min_length,
        max_length=args.max_length,
        flank=args.flank,
        near_cut_bp=args.near_cut_bp,
        mask_prob=args.mask_prob,
        near_cut_mask_prob=args.near_cut_mask_prob,
        reverse_complement_prob=args.rc_prob,
        min_mapq=args.min_mapq,
        shuffle_buffer=args.shuffle_buffer,
    )
    if args.sampler == "indexed":
        ds = IndexedFragmentMLMDataset(
            args.frags, args.reference, config=cfg, seed=args.seed,
            fragments_per_epoch=args.fragments_per_epoch,
            fragments_per_visit=args.fragments_per_visit,
            regions_per_visit=args.regions_per_visit,
            region_bp=args.region_bp,
            max_open_files=args.max_open_files,
            autosomes_only=not args.include_sex_chromosomes,
        )
    else:
        ds = FragmentMLMDataset(args.frags, args.reference, config=cfg, seed=args.seed)
    print(f"Found {len(ds.paths)} fragment files; {args.sampler} mode; BED-style 0-based half-open intervals")
    from itertools import islice
    seen = 0
    for example in islice(ds, args.preview):
        seen += 1
        ids = example["input_ids"].tolist()
        n_masked = int((example["labels"] != IGNORE_INDEX).sum())
        preview = " ".join(ID_TO_TOKEN[i] for i in ids[:65])
        if len(ids) > 65:
            preview += " ... " + " ".join(ID_TO_TOKEN[i] for i in ids[-25:])
        print(f"\n{example['sample_id']} | fragment length {example['fragment_length']} bp"
              f" | {len(ids)} tokens | {n_masked} masked bases")
        print(preview)
    if not seen:
        raise SystemExit("No fragments passed filters. Verify genome build, contig names, and length range.")


if __name__ == "__main__":
    main()
