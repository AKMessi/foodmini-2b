"""Content and perceptual hashing utilities."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import cast


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def dhash_image(path: Path, hash_size: int = 8) -> str:
    try:
        from PIL import Image
    except ImportError as error:
        raise RuntimeError("Pillow is required for perceptual image hashing") from error
    with Image.open(path) as image:
        grayscale = image.convert("L").resize((hash_size + 1, hash_size))
        pixels = [
            cast(int, grayscale.getpixel((column, row)))
            for row in range(hash_size)
            for column in range(hash_size + 1)
        ]
    bits: list[bool] = []
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        bits.extend(
            pixels[offset + column] > pixels[offset + column + 1] for column in range(hash_size)
        )
    value = sum(int(bit) << index for index, bit in enumerate(bits))
    return f"{value:0{hash_size * hash_size // 4}x}"


def phash_image(path: Path, hash_size: int = 8, high_frequency_factor: int = 4) -> str:
    """Return a deterministic DCT perceptual hash without an optional NumPy dependency."""
    try:
        from PIL import Image
    except ImportError as error:
        raise RuntimeError("Pillow is required for perceptual image hashing") from error
    sample_size = hash_size * high_frequency_factor
    with Image.open(path) as image:
        resized = image.convert("L").resize((sample_size, sample_size))
        pixels = [float(value) for value in resized.tobytes()]
    cosine = [
        [
            math.cos(math.pi * (2 * position + 1) * frequency / (2 * sample_size))
            for position in range(sample_size)
        ]
        for frequency in range(hash_size)
    ]
    coefficients: list[float] = []
    for vertical_frequency in range(hash_size):
        for horizontal_frequency in range(hash_size):
            coefficient = 0.0
            for row in range(sample_size):
                vertical = cosine[vertical_frequency][row]
                offset = row * sample_size
                coefficient += vertical * sum(
                    pixels[offset + column] * cosine[horizontal_frequency][column]
                    for column in range(sample_size)
                )
            coefficients.append(coefficient)
    median_source = sorted(coefficients[1:])
    median = median_source[len(median_source) // 2]
    value = sum(
        int(coefficient > median) << index for index, coefficient in enumerate(coefficients)
    )
    return f"{value:0{hash_size * hash_size // 4}x}"


def hamming_distance(first: str, second: str) -> int:
    if len(first) != len(second):
        raise ValueError("perceptual hashes must have equal lengths")
    return (int(first, 16) ^ int(second, 16)).bit_count()
