"""Instance-level memoization for task data loaders.

The benchmark runner builds one loader instance per task and reuses it across
every classifier fold (`run_single_task` in run_benchmark_v2.py). Without a
cache, each subject's raw data is re-read from disk once per fold times per
classifier (e.g. 160 redundant reads for emotion's 32 LOSO folds x 5
classifiers). Memoizing the deterministic subject-loading methods turns that
into a single read per subject per task run.

The cache is keyed by (method name, positional args, keyword args), so calls
with different subject ids / window caps / sessions do not collide. Loaders
must be deterministic (no dependence on the global RNG state); the epilepsy
bounded sampler already uses its own RandomState, and all other subject
loaders are pure functions of their arguments.

CACHING SEMANTICS: cached arrays are returned BY REFERENCE and shared across
every fold and classifier of a run. Consumers must treat them as read-only.
The benchmark protocol never mutates split arrays in place (it copies via
fancy indexing or allocates new buffers), so this is currently safe, but any
future in-place write on a split array would silently corrupt every fold.
"""

from functools import wraps
from typing import Any, Callable


def _make_key(method_name: str, args: tuple, kwargs: dict) -> tuple:
    return (method_name, args, tuple(sorted(kwargs.items())))


def memoize_method(
    cache_attr: str = "_subject_cache",
) -> Callable[[Callable], Callable]:
    """Memoize a loader method against the instance-level cache dict.

    The cache dict is created lazily on the instance, so loaders do not need
    to touch ``__init__`` unless they want to bound or clear it.
    """

    def decorator(method: Callable) -> Callable:
        @wraps(method)
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            cache = getattr(self, cache_attr, None)
            if cache is None:
                cache = {}
                setattr(self, cache_attr, cache)
            key = _make_key(method.__name__, args, kwargs)
            if key not in cache:
                cache[key] = method(self, *args, **kwargs)
            return cache[key]

        return wrapper

    return decorator


def clear_method_cache(self: Any, cache_attr: str = "_subject_cache") -> None:
    """Drop a loader's cached subject data (e.g. after changing params)."""
    cache = getattr(self, cache_attr, None)
    if cache is not None:
        cache.clear()
