# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Zero-dependency property-based testing micro-framework for behavior-benchX.

Provides seeded composable strategies, explicit numerical edge-case injection
(NaN, +/-Inf, -0.0, subnormals, huge magnitudes, non-contiguous/reversed/read-only
NumPy views), automatic counterexample shrinking, and pytest fixture compatibility.
"""

from __future__ import annotations

import functools
import inspect
import math
import os
import random
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np


_DEFAULT_SEED = 20260401


class _AssumptionFailed(Exception):
    """Internal control-flow signal raised by ``assume(False)``."""


def assume(condition: bool) -> None:
    """Discard the current trial if ``condition`` is False."""
    if not condition:
        raise _AssumptionFailed()


class Strategy[T]:
    """Base class for composable randomized input generators with shrinking."""

    def draw(self, rng: random.Random) -> T:
        raise NotImplementedError

    def shrink(self, value: T) -> Iterator[T]:
        return iter(())

    def map[U](self, fn: Callable[[T], U]) -> Strategy[U]:
        return _MappedStrategy(self, fn)

    def filter(self, pred: Callable[[T], bool], *, max_attempts: int = 64) -> Strategy[T]:
        return _FilteredStrategy(self, pred, max_attempts=max_attempts)


class _JustStrategy[T](Strategy[T]):
    def __init__(self, value: T) -> None:
        self._value = value

    def draw(self, rng: random.Random) -> T:
        return self._value


class _MappedStrategy[T, U](Strategy[U]):
    def __init__(self, base: Strategy[T], fn: Callable[[T], U]) -> None:
        self._base = base
        self._fn = fn

    def draw(self, rng: random.Random) -> U:
        return self._fn(self._base.draw(rng))


class _FilteredStrategy[T](Strategy[T]):
    def __init__(self, base: Strategy[T], pred: Callable[[T], bool], *, max_attempts: int = 64) -> None:
        self._base = base
        self._pred = pred
        self._max_attempts = max_attempts

    def draw(self, rng: random.Random) -> T:
        for _ in range(self._max_attempts):
            v = self._base.draw(rng)
            if self._pred(v):
                return v
        raise _AssumptionFailed("filter exceeded max_attempts")

    def shrink(self, value: T) -> Iterator[T]:
        for cand in self._base.shrink(value):
            if self._pred(cand):
                yield cand


class _IntStrategy(Strategy[int]):
    def __init__(self, min_value: int, max_value: int) -> None:
        if min_value > max_value:
            raise ValueError(f"min_value ({min_value}) > max_value ({max_value})")
        self.min_value = int(min_value)
        self.max_value = int(max_value)
        edges = [self.min_value, self.max_value]
        for candidate in (0, 1, -1, 2, -2, 7, 8, 15, 16, 17, 31, 32, 33, 64, 128, 129):
            if self.min_value <= candidate <= self.max_value:
                edges.append(candidate)
        self._edges = tuple(dict.fromkeys(edges))

    def draw(self, rng: random.Random) -> int:
        if self._edges and rng.random() < 0.2:
            return rng.choice(self._edges)
        return rng.randint(self.min_value, self.max_value)

    def shrink(self, value: int) -> Iterator[int]:
        target = 0 if self.min_value <= 0 <= self.max_value else (
            self.min_value if abs(self.min_value) <= abs(self.max_value) else self.max_value
        )
        if value == target:
            return
        seen: set[int] = {value}
        candidates = [target]
        cur = value
        while abs(cur - target) > 1:
            mid = target + (cur - target) // 2
            candidates.append(mid)
            cur = mid
        step = -1 if value > target else 1
        candidates.append(value + step)
        for cand in candidates:
            if self.min_value <= cand <= self.max_value and cand not in seen:
                seen.add(cand)
                yield cand


class _BoolStrategy(Strategy[bool]):
    def draw(self, rng: random.Random) -> bool:
        return bool(rng.getrandbits(1))

    def shrink(self, value: bool) -> Iterator[bool]:
        if value:
            yield False


class _FloatStrategy(Strategy[float]):
    def __init__(
        self,
        min_value: float = -1e6,
        max_value: float = 1e6,
        *,
        allow_nan: bool = False,
        allow_infinity: bool = False,
        allow_subnormal: bool = False,
        allow_neg_zero: bool = True,
        inject_edges: bool = True,
    ) -> None:
        if not (math.isnan(min_value) or math.isnan(max_value)) and min_value > max_value:
            raise ValueError(f"min_value ({min_value}) > max_value ({max_value})")
        self.min_value = float(min_value)
        self.max_value = float(max_value)
        self.allow_nan = bool(allow_nan)
        self.allow_infinity = bool(allow_infinity)
        self.allow_subnormal = bool(allow_subnormal)
        self.allow_neg_zero = bool(allow_neg_zero)
        self.inject_edges = bool(inject_edges)

        edges: list[float] = []
        if inject_edges:
            for e in (0.0, 1.0, -1.0, 0.5, -0.5, self.min_value, self.max_value):
                if self.min_value <= e <= self.max_value:
                    edges.append(float(e))
            if self.allow_neg_zero and self.min_value <= 0.0 <= self.max_value:
                edges.append(-0.0)
            if self.allow_subnormal:
                for sub in (1e-38, -1e-38, 1e-310, -1e-310):
                    if self.min_value <= sub <= self.max_value:
                        edges.append(sub)
            if self.allow_infinity:
                edges.extend((float("inf"), float("-inf")))
            if self.allow_nan:
                edges.append(float("nan"))
        self._edges = tuple(edges)

    def draw(self, rng: random.Random) -> float:
        if self._edges and rng.random() < 0.22:
            return rng.choice(self._edges)
        lo = self.min_value
        hi = self.max_value
        span = hi - lo
        if math.isfinite(span) and span > 0.0:
            # Mix uniform and log-scale draws to cover both tiny and large magnitudes
            if rng.random() < 0.35 and (abs(lo) > 10.0 or abs(hi) > 10.0):
                mag = 10.0 ** rng.uniform(-6.0, math.log10(max(abs(lo), abs(hi), 1.0)))
                val = mag if rng.getrandbits(1) else -mag
                if lo <= val <= hi:
                    return val
            return rng.uniform(lo, hi)
        return lo

    def shrink(self, value: float) -> Iterator[float]:
        if math.isnan(value):
            if self.min_value <= 0.0 <= self.max_value:
                yield 0.0
            return
        if math.isinf(value):
            for cand in (0.0, 1.0, -1.0, self.max_value, self.min_value):
                if self.min_value <= cand <= self.max_value and math.isfinite(cand):
                    yield cand
            return
        cands: list[float] = []
        if value != 0.0:
            cands.append(0.0)
            if value < 0.0:
                cands.append(-value)
            cands.append(float(int(value)))
            cands.append(round(value, 2))
            cands.append(value * 0.5)
        elif math.copysign(1.0, value) < 0.0:
            cands.append(0.0)
        seen: list[float] = []
        for cand in cands:
            if not (self.min_value <= cand <= self.max_value):
                continue
            if cand == value and math.copysign(1.0, cand) == math.copysign(1.0, value):
                continue
            if any(c == cand and math.copysign(1.0, c) == math.copysign(1.0, cand) for c in seen):
                continue
            seen.append(cand)
            yield cand


class _SampledFromStrategy[T](Strategy[T]):
    def __init__(self, elements: Sequence[T]) -> None:
        self._elements = tuple(elements)
        if not self._elements:
            raise ValueError("sampled_from requires a non-empty sequence")

    def draw(self, rng: random.Random) -> T:
        return rng.choice(self._elements)

    def shrink(self, value: T) -> Iterator[T]:
        try:
            idx = self._elements.index(value)
        except ValueError:
            return
        if idx > 0:
            yield self._elements[0]
            if idx > 1:
                yield self._elements[idx // 2]
                yield self._elements[idx - 1]


class _OneOfStrategy(Strategy[Any]):
    def __init__(self, strategies: Sequence[Strategy[Any]]) -> None:
        if not strategies:
            raise ValueError("one_of requires at least one strategy")
        self._strategies = tuple(strategies)

    def draw(self, rng: random.Random) -> Any:
        return rng.choice(self._strategies).draw(rng)


class _ListStrategy[T](Strategy[list[T]]):
    def __init__(
        self,
        elem: Strategy[T],
        *,
        min_size: int = 0,
        max_size: int = 10,
        unique: bool = False,
    ) -> None:
        if min_size < 0 or max_size < min_size:
            raise ValueError(f"invalid list bounds: [{min_size}, {max_size}]")
        self._elem = elem
        self._min_size = min_size
        self._max_size = max_size
        self._unique = unique

    def draw(self, rng: random.Random) -> list[T]:
        if rng.random() < 0.15:
            n = rng.choice((self._min_size, self._max_size))
        else:
            n = rng.randint(self._min_size, self._max_size)
        out: list[T] = []
        seen: list[T] = []
        attempts = 0
        max_attempts = max(64, n * 16)
        while len(out) < n and attempts < max_attempts:
            attempts += 1
            v = self._elem.draw(rng)
            if self._unique and v in seen:
                continue
            out.append(v)
            if self._unique:
                seen.append(v)
        if len(out) < self._min_size:
            raise _AssumptionFailed("could not draw enough unique elements")
        return out

    def shrink(self, value: list[T]) -> Iterator[list[T]]:
        n = len(value)
        if n > self._min_size:
            if self._min_size == 0:
                yield []
            mid = max(self._min_size, n // 2)
            if mid < n:
                yield value[:mid]
                yield value[n - mid :]
            for i in range(n):
                cand = value[:i] + value[i + 1 :]
                if len(cand) >= self._min_size:
                    yield cand
        for i, item in enumerate(value):
            for shrunk_item in self._elem.shrink(item):
                if self._unique and shrunk_item in (value[:i] + value[i + 1 :]):
                    continue
                yield value[:i] + [shrunk_item] + value[i + 1 :]


class _TupleStrategy(Strategy[tuple[Any, ...]]):
    def __init__(self, strategies: Sequence[Strategy[Any]]) -> None:
        self._strategies = tuple(strategies)

    def draw(self, rng: random.Random) -> tuple[Any, ...]:
        return tuple(s.draw(rng) for s in self._strategies)

    def shrink(self, value: tuple[Any, ...]) -> Iterator[tuple[Any, ...]]:
        for i, (strat, item) in enumerate(zip(self._strategies, value)):
            for shrunk in strat.shrink(item):
                yield value[:i] + (shrunk,) + value[i + 1 :]


class _TextStrategy(Strategy[str]):
    def __init__(
        self,
        alphabet: str = "abcdefghijklmnopqrstuvwxyz0123456789_-",
        *,
        min_size: int = 0,
        max_size: int = 20,
    ) -> None:
        if not alphabet:
            raise ValueError("alphabet must be non-empty")
        self._alphabet = alphabet
        self._min_size = min_size
        self._max_size = max_size

    def draw(self, rng: random.Random) -> str:
        n = rng.randint(self._min_size, self._max_size)
        return "".join(rng.choice(self._alphabet) for _ in range(n))

    def shrink(self, value: str) -> Iterator[str]:
        n = len(value)
        if n > self._min_size:
            if self._min_size == 0:
                yield ""
            mid = max(self._min_size, n // 2)
            if mid < n:
                yield value[:mid]
            for i in range(n):
                if n - 1 >= self._min_size:
                    yield value[:i] + value[i + 1 :]
        base_ch = self._alphabet[0]
        for i, ch in enumerate(value):
            if ch != base_ch:
                yield value[:i] + base_ch + value[i + 1 :]


class _NdArrayStrategy(Strategy[np.ndarray]):
    def __init__(
        self,
        dtype: Any,
        shape: tuple[int, ...] | Strategy[tuple[int, ...]],
        *,
        elements: Strategy[Any] | None = None,
        low: float = -10.0,
        high: float = 10.0,
        allow_nan: bool = False,
        allow_infinity: bool = False,
        allow_non_contiguous: bool = False,
        allow_reversed: bool = False,
        allow_transposed: bool = False,
        allow_readonly: bool = False,
    ) -> None:
        self._dtype = np.dtype(dtype)
        self._shape = shape
        self._elements = elements
        self._low = low
        self._high = high
        self._allow_nan = allow_nan
        self._allow_infinity = allow_infinity
        self._allow_non_contiguous = allow_non_contiguous
        self._allow_reversed = allow_reversed
        self._allow_transposed = allow_transposed
        self._allow_readonly = allow_readonly

    def draw(self, rng: random.Random) -> np.ndarray:
        shape = self._shape.draw(rng) if isinstance(self._shape, Strategy) else tuple(self._shape)
        np_rng = np.random.default_rng(rng.getrandbits(64))
        total = int(math.prod(shape)) if shape else 1

        if self._elements is not None:
            flat = [self._elements.draw(rng) for _ in range(total)]
            arr = np.asarray(flat, dtype=self._dtype).reshape(shape)
        elif self._dtype == np.bool_:
            arr = np_rng.random(size=shape) < rng.uniform(0.1, 0.9)
        elif np.issubdtype(self._dtype, np.integer):
            arr = np_rng.integers(int(self._low), int(self._high) + 1, size=shape, dtype=self._dtype)
        else:
            arr = np_rng.uniform(self._low, self._high, size=shape).astype(self._dtype)
            if total > 0 and (self._allow_nan or self._allow_infinity) and rng.random() < 0.35:
                flat_v = arr.reshape(-1)
                n_inject = min(total, rng.randint(1, max(1, min(4, total))))
                specials: list[float] = []
                if self._allow_nan:
                    specials.append(float("nan"))
                if self._allow_infinity:
                    specials.extend((float("inf"), float("-inf")))
                for _ in range(n_inject):
                    flat_v[rng.randrange(total)] = rng.choice(specials)

        if self._allow_non_contiguous and arr.ndim >= 1 and arr.size > 0 and rng.random() < 0.35:
            # Build a strided slice view matching exact target shape
            padded_shape = tuple(d * 2 for d in arr.shape)
            buf = np.empty(padded_shape, dtype=arr.dtype)
            slc = tuple(slice(None, None, 2) for _ in arr.shape)
            buf[slc] = arr
            arr = buf[slc]
        if self._allow_reversed and arr.ndim >= 1 and arr.size > 0 and rng.random() < 0.25:
            axis = rng.randrange(arr.ndim)
            idx = [slice(None)] * arr.ndim
            idx[axis] = slice(None, None, -1)
            arr = arr[tuple(idx)]
        if self._allow_transposed and arr.ndim >= 2 and rng.random() < 0.25:
            # Produce a Fortran-order view preserving exact shape
            arr = np.asfortranarray(arr)
        if self._allow_readonly and rng.random() < 0.25:
            arr = arr.view()
            arr.setflags(write=False)
        return arr

    def shrink(self, value: np.ndarray) -> Iterator[np.ndarray]:
        if value.ndim >= 1 and value.shape[0] > 1:
            yield value[:1].copy()
            mid = value.shape[0] // 2
            if mid > 1:
                yield value[:mid].copy()
        if np.issubdtype(value.dtype, np.floating) and value.size > 0 and np.any(value != 0):
            yield np.zeros_like(value)


class _CompositeStrategy[T](Strategy[T]):
    def __init__(self, fn: Callable[..., T]) -> None:
        self._fn = fn

    def draw(self, rng: random.Random) -> T:
        def _draw(strat: Strategy[Any]) -> Any:
            return strat.draw(rng)

        return self._fn(_draw)


def integers(min_value: int, max_value: int) -> Strategy[int]:
    return _IntStrategy(min_value, max_value)


def floats(
    min_value: float = -1e6,
    max_value: float = 1e6,
    *,
    allow_nan: bool = False,
    allow_infinity: bool = False,
    allow_subnormal: bool = False,
    allow_neg_zero: bool = True,
    inject_edges: bool = True,
) -> Strategy[float]:
    return _FloatStrategy(
        min_value,
        max_value,
        allow_nan=allow_nan,
        allow_infinity=allow_infinity,
        allow_subnormal=allow_subnormal,
        allow_neg_zero=allow_neg_zero,
        inject_edges=inject_edges,
    )


def booleans() -> Strategy[bool]:
    return _BoolStrategy()


def sampled_from[T](elements: Sequence[T]) -> Strategy[T]:
    return _SampledFromStrategy(elements)


def just[T](value: T) -> Strategy[T]:
    return _JustStrategy(value)


def one_of(*strategies: Strategy[Any]) -> Strategy[Any]:
    return _OneOfStrategy(strategies)


def lists[T](
    elem: Strategy[T],
    *,
    min_size: int = 0,
    max_size: int = 10,
    unique: bool = False,
) -> Strategy[list[T]]:
    return _ListStrategy(elem, min_size=min_size, max_size=max_size, unique=unique)


def tuples(*strategies: Strategy[Any]) -> Strategy[tuple[Any, ...]]:
    return _TupleStrategy(strategies)


def text(
    alphabet: str = "abcdefghijklmnopqrstuvwxyz0123456789_-",
    *,
    min_size: int = 0,
    max_size: int = 20,
) -> Strategy[str]:
    return _TextStrategy(alphabet, min_size=min_size, max_size=max_size)


def ndarrays(
    dtype: Any,
    shape: tuple[int, ...] | Strategy[tuple[int, ...]],
    *,
    elements: Strategy[Any] | None = None,
    low: float = -10.0,
    high: float = 10.0,
    allow_nan: bool = False,
    allow_infinity: bool = False,
    allow_non_contiguous: bool = False,
    allow_reversed: bool = False,
    allow_transposed: bool = False,
    allow_readonly: bool = False,
) -> Strategy[np.ndarray]:
    return _NdArrayStrategy(
        dtype,
        shape,
        elements=elements,
        low=low,
        high=high,
        allow_nan=allow_nan,
        allow_infinity=allow_infinity,
        allow_non_contiguous=allow_non_contiguous,
        allow_reversed=allow_reversed,
        allow_transposed=allow_transposed,
        allow_readonly=allow_readonly,
    )


def composite[T](fn: Callable[..., Strategy[T] | T]) -> Callable[..., Strategy[T]]:
    @functools.wraps(fn)
    def _builder(*args: Any, **kwargs: Any) -> Strategy[T]:
        return _CompositeStrategy(lambda draw: fn(draw, *args, **kwargs))

    return _builder


def _short_repr(obj: Any, limit: int = 240) -> str:
    if isinstance(obj, np.ndarray):
        r = f"ndarray(shape={obj.shape}, dtype={obj.dtype}, c={obj.flags.c_contiguous}, w={obj.flags.writeable})"
        if obj.size <= 16:
            r += f"={obj.tolist()}"
        return r
    r = repr(obj)
    return r if len(r) <= limit else r[:limit] + "..."


def _format_kwargs(kw: dict[str, Any]) -> str:
    return ", ".join(f"{k}={_short_repr(v)}" for k, v in kw.items())


def forall(
    *,
    trials: int = 30,
    seed: int | None = None,
    max_shrink_steps: int = 60,
    **strategies: Strategy[Any],
) -> Callable[[Callable[..., Any]], Callable[..., None]]:
    """Run a property-based test over ``trials`` randomized draws with counterexample shrinking.

    Respects ``PROP_TRIALS`` and ``PROP_SEED`` environment variables for deeper fuzzing
    and deterministic reproduction. Preserves pytest fixture injection for any function
    parameters not bound in ``strategies``.
    """
    if not strategies:
        raise ValueError("forall requires at least one strategy keyword argument")

    def decorator(fn: Callable[..., Any]) -> Callable[..., None]:
        sig = inspect.signature(fn)
        missing = [k for k in strategies if k not in sig.parameters]
        if missing:
            raise TypeError(f"{fn.__name__} missing strategy parameter(s): {missing}")

        fixture_params = [p for name, p in sig.parameters.items() if name not in strategies]
        base_seed = _DEFAULT_SEED if seed is None else int(seed)
        # Deterministic per-test seed mix so sibling tests explore distinct streams
        fn_salt = sum((i + 1) * ord(ch) for i, ch in enumerate(fn.__qualname__))

        @functools.wraps(fn)
        def wrapper(*args: Any, **fixture_kwargs: Any) -> None:
            env_trials = os.environ.get("PROP_TRIALS")
            eff_trials = max(1, int(env_trials)) if env_trials else int(trials)
            env_seed = os.environ.get("PROP_SEED")
            eff_seed = int(env_seed) if env_seed is not None else (base_seed ^ fn_salt)
            rng = random.Random(eff_seed)

            completed = 0
            skipped = 0
            max_skips = max(eff_trials * 20, 100)

            while completed < eff_trials:
                try:
                    drawn = {name: strat.draw(rng) for name, strat in strategies.items()}
                except _AssumptionFailed:
                    skipped += 1
                    if skipped > max_skips:
                        raise AssertionError(
                            f"{fn.__name__}: too many unsatisfied assumptions ({skipped}) before {eff_trials} trials"
                        ) from None
                    continue

                try:
                    fn(*args, **fixture_kwargs, **drawn)
                except _AssumptionFailed:
                    skipped += 1
                    if skipped > max_skips:
                        raise AssertionError(
                            f"{fn.__name__}: too many unsatisfied assumptions ({skipped}) before {eff_trials} trials"
                        ) from None
                    continue
                except BaseException as exc:
                    if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                        raise
                    best_kwargs = dict(drawn)
                    best_exc: BaseException = exc
                    steps = 0
                    improved = True
                    while improved and steps < max_shrink_steps:
                        improved = False
                        for name, strat in strategies.items():
                            for cand in strat.shrink(best_kwargs[name]):
                                steps += 1
                                trial_kwargs = dict(best_kwargs)
                                trial_kwargs[name] = cand
                                try:
                                    fn(*args, **fixture_kwargs, **trial_kwargs)
                                except _AssumptionFailed:
                                    continue
                                except BaseException as shrink_exc:
                                    if isinstance(shrink_exc, (KeyboardInterrupt, SystemExit)):
                                        raise
                                    best_kwargs = trial_kwargs
                                    best_exc = shrink_exc
                                    improved = True
                                    break
                                if steps >= max_shrink_steps:
                                    break
                            if improved or steps >= max_shrink_steps:
                                break
                    raise AssertionError(
                        f"Property {fn.__name__} failed on trial {completed + 1}/{eff_trials} "
                        f"(seed={eff_seed}).\n"
                        f"  Minimal failing input: {_format_kwargs(best_kwargs)}\n"
                        f"  Original failing input: {_format_kwargs(drawn)}\n"
                        f"  Error: {type(best_exc).__name__}: {best_exc}"
                    ) from best_exc

                completed += 1

        wrapper.__signature__ = sig.replace(parameters=fixture_params)
        return wrapper

    return decorator
