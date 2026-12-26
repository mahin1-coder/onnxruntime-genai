# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""GGUF storage metadata for graphs that reference packed weights in place."""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any

import numpy as np


def tensor_nbytes(ggml_type: int, dims: list[int]) -> int:
    block_specs: dict[int, tuple[int, int]] = {
        0: (1, 4),  # F32
        1: (1, 2),  # F16
        2: (32, 18),  # Q4_0
        6: (32, 22),  # Q5_0
        8: (32, 34),  # Q8_0
        11: (256, 110),  # Q3_K
        12: (256, 144),  # Q4_K
        13: (256, 176),  # Q5_K
        14: (256, 210),  # Q6_K
        16: (256, 66),  # IQ2_XXS
        17: (256, 74),  # IQ2_XS
        18: (256, 98),  # IQ3_XXS
        19: (256, 50),  # IQ1_S
        20: (32, 18),  # IQ4_NL
        21: (256, 110),  # IQ3_S
        22: (256, 82),  # IQ2_S
        23: (256, 136),  # IQ4_XS
        26: (1, 4),  # I32
        30: (1, 2),  # BF16
        42: (64, 18),  # Q2_0
        143: (128, 28),  # PTQ1_0
    }
    spec = block_specs.get(ggml_type)
    if spec is None:
        raise ValueError(f"Unsupported GGUF tensor type {ggml_type}")
    block_elems, block_bytes = spec
    if not dims:
        raise ValueError("Tensor dims must be nonempty")
    if dims[0] % block_elems != 0:
        raise ValueError(f"GGUF dim[0]={dims[0]} not divisible by block_elems={block_elems} (type={ggml_type})")
    n_elem = math.prod(dims)
    return (n_elem // block_elems) * block_bytes


def packed_matrix_layout(name: str, tensor: dict[str, Any]) -> tuple[int, int, int]:
    """Return logical K, N and the number of packed bytes per row."""
    dims = tensor["dims"]
    if len(dims) != 2 or min(dims) <= 0:
        raise ValueError(f"{name}: expected positive GGUF matrix dimensions [K, N], got {dims}")
    k_dim, n_dim = dims
    row_bytes = tensor_nbytes(tensor["ggml_type"], [k_dim])
    if row_bytes * n_dim != tensor["n_bytes"]:
        raise ValueError(f"{name}: byte size mismatch ({row_bytes * n_dim} != {tensor['n_bytes']})")
    return k_dim, n_dim, row_bytes


class PackedGGUFReader:
    """Index GGUF weights by byte range, leaving packed tensors in the source file."""

    def __init__(self, path: Path, *, read_tokenizer: bool = False) -> None:
        self.path = Path(path).resolve()
        self.metadata: dict[str, Any] = {}
        self.tensors: dict[str, dict[str, Any]] = {}
        self.data_start = 0
        self.parse(read_tokenizer=read_tokenizer)

    def read_str(self, f) -> str:
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", errors="replace")

    def read_val(self, f, vt: int, skip_large: bool = False):
        if vt == 0:
            return struct.unpack("<B", f.read(1))[0]
        if vt == 1:
            return struct.unpack("<b", f.read(1))[0]
        if vt == 2:
            return struct.unpack("<H", f.read(2))[0]
        if vt == 3:
            return struct.unpack("<h", f.read(2))[0]
        if vt == 4:
            return struct.unpack("<I", f.read(4))[0]
        if vt == 5:
            return struct.unpack("<i", f.read(4))[0]
        if vt == 6:
            return struct.unpack("<f", f.read(4))[0]
        if vt == 7:
            return bool(struct.unpack("<B", f.read(1))[0])
        if vt == 8:
            return self.read_str(f)
        if vt == 9:
            et = struct.unpack("<I", f.read(4))[0]
            cnt = struct.unpack("<Q", f.read(8))[0]
            if skip_large and cnt > 1024:
                if et in (0, 1, 7):
                    f.seek(cnt, 1)
                elif et in (2, 3):
                    f.seek(cnt * 2, 1)
                elif et in (4, 5, 6):
                    f.seek(cnt * 4, 1)
                elif et in (10, 11, 12):
                    f.seek(cnt * 8, 1)
                elif et == 8:
                    for _ in range(cnt):
                        self.read_str(f)
                else:
                    for _ in range(cnt):
                        self.read_val(f, et, skip_large=True)
                return None
            if et == 5:
                return list(struct.unpack(f"<{cnt}i", f.read(4 * cnt)))
            if et == 4:
                return list(struct.unpack(f"<{cnt}I", f.read(4 * cnt)))
            if et == 6:
                return list(struct.unpack(f"<{cnt}f", f.read(4 * cnt)))
            return [self.read_val(f, et, skip_large=skip_large) for _ in range(cnt)]
        if vt == 10:
            return struct.unpack("<Q", f.read(8))[0]
        if vt == 11:
            return struct.unpack("<q", f.read(8))[0]
        if vt == 12:
            return struct.unpack("<d", f.read(8))[0]
        raise ValueError(f"Unsupported GGUF value type {vt}")

    def parse(self, *, read_tokenizer: bool) -> None:
        file_size = self.path.stat().st_size
        with open(self.path, "rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                raise ValueError(f"{self.path} is not a GGUF file (magic={magic!r})")
            version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            if version < 2:
                raise ValueError(f"Unsupported GGUF version {version}")
            for _ in range(n_kv):
                k = self.read_str(f)
                vt = struct.unpack("<I", f.read(4))[0]
                skip = (
                    (not read_tokenizer)
                    and k.startswith("tokenizer.ggml.")
                    and k
                    not in (
                        "tokenizer.ggml.bos_token_id",
                        "tokenizer.ggml.eos_token_id",
                        "tokenizer.ggml.padding_token_id",
                        "tokenizer.ggml.pre",
                    )
                )
                v = self.read_val(f, vt, skip_large=skip)
                if v is not None or not skip:
                    self.metadata[k] = v

            alignment = int(self.metadata.get("general.alignment", 32))
            entries = []
            for _ in range(n_tensors):
                name = self.read_str(f)
                nd = struct.unpack("<I", f.read(4))[0]
                dims = [int(d) for d in struct.unpack(f"<{nd}Q", f.read(8 * nd))]
                ggml_type = int(struct.unpack("<I", f.read(4))[0])
                rel_off = int(struct.unpack("<Q", f.read(8))[0])
                entries.append((name, dims, ggml_type, rel_off))

            pos = f.tell()
            self.data_start = (pos + alignment - 1) & ~(alignment - 1)
            for name, dims, ggml_type, rel_off in entries:
                n_bytes = tensor_nbytes(ggml_type, dims)
                abs_off = self.data_start + rel_off
                if abs_off + n_bytes > file_size:
                    raise ValueError(f"Tensor {name} extends past EOF ({abs_off + n_bytes} > {file_size})")
                self.tensors[name] = {
                    "name": name,
                    "dims": dims,  # GGML order: [K, N]
                    "c_shape": tuple(reversed(dims)),  # C order: [N, K]
                    "ggml_type": ggml_type,
                    "data_offset": abs_off,
                    "n_bytes": n_bytes,
                }

    def read_numpy(self, name: str) -> np.ndarray:
        ti = self.tensors[name]
        gt = int(ti["ggml_type"])
        with open(self.path, "rb") as f:
            f.seek(ti["data_offset"])
            raw = f.read(ti["n_bytes"])
        if gt == 0:
            return np.frombuffer(raw, dtype=np.float32).copy().reshape(ti["c_shape"])
        if gt == 1:
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(ti["c_shape"])
        if gt == 30:
            u16 = np.frombuffer(raw, dtype=np.uint16)
            return (u16.astype(np.uint32) << 16).view(np.float32).copy().reshape(ti["c_shape"])
        if gt == 26:
            return np.frombuffer(raw, dtype=np.int32).copy().reshape(ti["c_shape"])
        raise ValueError(f"read_numpy unsupported for ggml_type={gt} ({name})")
