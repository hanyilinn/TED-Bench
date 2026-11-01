"""NoiseInjectorV2-compatible sampling with explicit artifact provenance."""
from typing import Dict, Optional

import numpy as np

from utils.noise_injector_v2 import NoiseInjectorV2


class ProvenanceNoiseInjector(NoiseInjectorV2):
    """Preserve v3 samples while recording every source/crop/cross-fade draw."""

    def _sample_noise(
        self,
        noise_type: str,
        n_segments: int,
        target_len: int,
        rng: Optional[np.random.RandomState] = None,
    ) -> np.ndarray:
        rng = self.rng if rng is None else rng
        noise_data = self._noise_cache[noise_type]
        original_indices = self._artifact_indices[noise_type]
        n_available, n_points_src = noise_data.shape
        local_sources = []
        overlap_rows = []
        crop_starts = np.zeros(n_segments, dtype=np.int32)

        if n_points_src >= target_len:
            selected = rng.choice(
                n_available, size=n_segments,
                replace=(n_segments > n_available),
            )
            starts = rng.randint(
                0, n_points_src - target_len + 1, size=n_segments,
            )
            sampled = np.array([
                noise_data[selected[index], starts[index]:starts[index] + target_len]
                for index in range(n_segments)
            ], dtype=np.float32)
            local_sources = [[int(index)] for index in selected]
            overlap_rows = [[] for _ in range(n_segments)]
            crop_starts[:] = starts
        else:
            sampled = np.zeros((n_segments, target_len), dtype=np.float32)
            overlap_low = max(1, int(round(.125 * n_points_src)))
            overlap_high = max(overlap_low, int(round(.375 * n_points_src)))
            for segment in range(n_segments):
                first = int(rng.randint(n_available))
                sources = [first]
                overlaps = []
                assembled = noise_data[first].astype(np.float32, copy=True)
                while assembled.size < target_len + n_points_src // 2:
                    following_index = int(rng.randint(n_available))
                    following = noise_data[following_index].astype(
                        np.float32, copy=False,
                    )
                    overlap = int(rng.randint(overlap_low, overlap_high + 1))
                    phase = np.linspace(0.0, np.pi / 2.0, overlap)
                    fade_out = np.cos(phase) ** 2
                    fade_in = np.sin(phase) ** 2
                    transition = (
                        assembled[-overlap:] * fade_out
                        + following[:overlap] * fade_in
                    )
                    assembled = np.concatenate([
                        assembled[:-overlap], transition, following[overlap:],
                    ])
                    sources.append(following_index)
                    overlaps.append(overlap)
                start = int(rng.randint(0, assembled.size - target_len + 1))
                sampled[segment] = assembled[start:start + target_len]
                local_sources.append(sources)
                overlap_rows.append(overlaps)
                crop_starts[segment] = start

        max_sources = max(map(len, local_sources))
        source_matrix = np.full((n_segments, max_sources), -1, dtype=np.int32)
        overlap_matrix = np.full(
            (n_segments, max(0, max_sources - 1)), -1, dtype=np.int16,
        )
        source_count = np.empty(n_segments, dtype=np.int16)
        for row, (sources, overlaps) in enumerate(zip(local_sources, overlap_rows)):
            source_count[row] = len(sources)
            source_matrix[row, :len(sources)] = original_indices[sources]
            if overlaps:
                overlap_matrix[row, :len(overlaps)] = overlaps
        self.last_sampling_provenance: Dict[str, np.ndarray] = {
            "artifact_source_index": source_matrix,
            "source_count": source_count,
            "overlap_points": overlap_matrix,
            "crop_start": crop_starts,
        }
        return sampled

