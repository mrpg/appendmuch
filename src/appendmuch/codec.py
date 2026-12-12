# Copyright Max R. P. Grossmann & Holger Gerhardt, 2026.
# SPDX-License-Identifier: LGPL-3.0-or-later

"""
Extensible type codec for append-only log serialization.

Built-in wire format: 1-byte type ID prefix + UTF-8 JSON payload.
Custom encoders supply their own payload bytes.
This format MUST remain backward compatible across versions.
"""

import base64
import json
import math
import random
from collections.abc import Callable
from dataclasses import fields, is_dataclass
from datetime import date, datetime, time
from decimal import Decimal
from enum import Enum
from typing import Any
from uuid import UUID


def json_value(data: Any) -> Any:
    """Prepare a value for json.dumps, preserving mapping and dataclass field order.

    This applies the same conversions as jd, without sorting keys, encoding
    bytes or applying the top-level type registrations of a Codec.
    """
    return _json_value(data, set())


def _json_value(value: Any, active: set[int]) -> Any:
    if value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite float")
        return value
    if isinstance(value, (date, time)):
        return value.isoformat()
    if isinstance(value, UUID):
        return str(value)

    if id(value) in active:
        raise ValueError("Circular reference in JSON value")
    active.add(id(value))
    try:
        if isinstance(value, dict):
            # json.dumps silently coerces numeric, boolean and None keys to strings.
            result = {}
            for key, item in value.items():
                if not isinstance(key, str):
                    raise TypeError("JSON object keys must be strings")
                result[key] = _json_value(item, active)
            return result
        if isinstance(value, (list, tuple)):
            return [_json_value(item, active) for item in value]
        if isinstance(value, Enum):
            return _json_value(value.value, active)
        if is_dataclass(value) and not isinstance(value, type):
            return {
                field.name: _json_value(getattr(value, field.name), active)
                for field in fields(value)
                if not field.name.startswith("_")
            }
        raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
    finally:
        active.remove(id(value))


def _finite_float(token: str) -> float:
    number = float(token)
    if not math.isfinite(number):
        raise json.JSONDecodeError("Non-finite number", token, 0)
    return number


_JSON_ENCODER = json.JSONEncoder(ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
_JSON_DECODER = json.JSONDecoder(parse_constant=_finite_float, parse_float=_finite_float)


def jd(data: Any) -> bytes:
    """Encode compact, deterministic UTF-8 JSON for built-in and custom encoders."""
    return _JSON_ENCODER.encode(json_value(data)).encode("utf-8")


def jl(data: bytes) -> Any:
    """Decode UTF-8 JSON, rejecting nonstandard constants and float overflow."""
    return _JSON_DECODER.decode(data.decode("utf-8"))


def _finite_decimal(value: Decimal) -> Decimal:
    # Decimals are encoded as strings, so allow_nan=False cannot check them.
    if not value.is_finite():
        raise ValueError("Non-finite Decimal")
    return value


class Codec:
    def __init__(self) -> None:
        # ordered list for isinstance dispatch (order matters: bool before int, etc.)
        self.ordered_encoders: list[tuple[type, int, Callable[[Any], bytes]]] = []
        # predicate-based entries (checked first; empty for the built-in codec)
        self.predicated_encoders: list[tuple[type, int, Callable[[Any], bytes], Callable[[Any], bool]]] = []
        # fast path for exact type match
        self.exact_encoders: dict[type, tuple[int, Callable[[Any], bytes]]] = {}
        # decoder dispatch by type id
        self.decoders: dict[int, Callable[[bytes], Any]] = {}
        # round-trip equality checks for types without a meaningful __eq__
        self.equalities: dict[int, Callable[[Any, Any], bool]] = {}
        # mutability of each registered type
        self.mutability: dict[type, bool] = {}
        self.vigilant = True
        self.vigilant_skip: Callable[[Any], bool] | None = None
        self._immutable_types_cache: tuple[type, ...] | None = None

        self.register_builtins()

    def register(
        self,
        cls: type,
        type_id: int,
        encoder: Callable[[Any], bytes],
        decoder: Callable[[bytes], Any],
        *,
        mutable: bool = False,
        predicate: Callable[[Any], bool] | None = None,
        eq: Callable[[Any, Any], bool] | None = None,
    ) -> None:
        """Register a type for encoding/decoding.

        Args:
            cls: The Python type to register.
            type_id: Unique integer ID (0-255) for wire format.
            encoder: Function that takes a value and returns raw bytes (without type ID prefix).
            decoder: Function that takes raw bytes and returns a value.
            mutable: Whether this type is mutable (affects context manager guards).
            predicate: Optional content-based predicate for disambiguation (e.g., list subtypes).
            eq: Optional equality used by the vigilant round-trip check instead of ``==``.
        """
        if not 0 <= type_id <= 255:
            raise ValueError(f"Type ID {type_id} is outside the range 0-255")

        if type_id in self.decoders:
            raise ValueError(f"Type ID {type_id} already registered")

        if predicate is None and cls in self.exact_encoders:
            raise ValueError(f"{cls.__name__} already registered; use a predicate to refine it")

        self.decoders[type_id] = decoder

        if eq is not None:
            self.equalities[type_id] = eq

        if predicate is not None:
            # a predicate refines an already registered type, whose mutability prevails
            self.mutability.setdefault(cls, mutable)
            self.predicated_encoders.append((cls, type_id, encoder, predicate))
        else:
            self.mutability[cls] = mutable
            self.ordered_encoders.append((cls, type_id, encoder))
            self.exact_encoders[cls] = (type_id, encoder)

        self._immutable_types_cache = None

    def encode(self, data: Any) -> bytes:
        """Encode a value to bytes with type ID prefix."""
        type_id, raw = self.encode_raw(data)
        result = bytes((type_id,)) + raw

        if self.vigilant and not (self.vigilant_skip is not None and self.vigilant_skip(data)):
            decoded = self.decode(result)
            eq = self.equalities.get(type_id)

            if not (decoded == data if eq is None else eq(data, decoded)):
                raise ValueError(f"Value {data!r} failed round-trip encoding.")

        return result

    def encode_raw(self, data: Any) -> tuple[int, bytes]:
        """Encode a value, returning (type_id, raw_bytes) separately."""
        type_id, encoder = self._encoder_for(data)
        raw = encoder(data)
        if not isinstance(raw, bytes):
            raise TypeError(f"Encoder for type ID {type_id} must return bytes, got {type(raw).__name__}")
        return type_id, raw

    def _encoder_for(self, data: Any) -> tuple[int, Callable[[Any], bytes]]:
        # Predicates can refine a built-in type, e.g. list[PlayerIdentifier].
        for cls, type_id, encoder, predicate in self.predicated_encoders:
            if isinstance(data, cls) and predicate(data):
                return type_id, encoder

        # fast path: exact type match (handles most common cases)
        exact = self.exact_encoders.get(type(data))
        if exact is not None:
            return exact

        # slow path: ordered isinstance chain (subclasses of registered types)
        for cls, type_id, encoder in self.ordered_encoders:
            if isinstance(data, cls):
                return type_id, encoder

        raise NotImplementedError(f"{data} has invalid type: {type(data)}")

    def decode(self, allbytes: bytes) -> Any:
        """Decode bytes (with type ID prefix) back to a value."""
        decoder = self.decoders.get(allbytes[0])
        if decoder is None:
            raise NotImplementedError(f"Invalid typeid: {allbytes[0]}")

        return decoder(allbytes[1:])

    def immutable_types(self) -> tuple[type, ...]:
        if self._immutable_types_cache is None:
            self._immutable_types_cache = tuple(cls for cls, mutable in self.mutability.items() if not mutable)

        return self._immutable_types_cache

    def register_builtins(self) -> None:
        """Register all built-in Python types. Order matters for isinstance dispatch."""

        def encode_unordered(items: set[Any] | frozenset[Any]) -> bytes:
            """Encode unordered containers independently of iteration order."""
            encoded_items = sorted(jd(item) for item in items)
            return b"[" + b",".join(encoded_items) + b"]"

        def encode_binary(data: bytes | bytearray) -> bytes:
            return jd(base64.b64encode(data).decode("ascii"))

        def decode_binary(raw: bytes) -> bytes:
            return base64.b64decode(jl(raw), validate=True)

        # Register subclasses before their bases for isinstance dispatch.
        self.register(bool, 5, jd, jl)
        self.register(int, 0, jd, jl)
        self.register(float, 1, jd, jl)
        self.register(str, 2, jd, jl)
        self.register(tuple, 3, jd, lambda r: tuple(jl(r)))
        self.register(bytes, 4, encode_binary, decode_binary)
        self.register(complex, 6, lambda d: jd([d.real, d.imag]), lambda r: complex(*jl(r)))
        self.register(type(None), 7, jd, jl)
        self.register(
            Decimal,
            8,
            lambda d: jd(str(_finite_decimal(d))),
            lambda r: _finite_decimal(Decimal(jl(r))),
        )
        self.register(frozenset, 9, encode_unordered, lambda r: frozenset(jl(r)))
        self.register(datetime, 12, jd, lambda r: datetime.fromisoformat(jl(r)))
        self.register(date, 10, jd, lambda r: date.fromisoformat(jl(r)))
        self.register(time, 11, jd, lambda r: time.fromisoformat(jl(r)))
        self.register(UUID, 13, lambda d: encode_binary(d.bytes), lambda r: UUID(bytes=decode_binary(r)))

        # Mutable types (id >= 128)
        self.register(list, 128, jd, jl, mutable=True)
        self.register(dict, 129, jd, jl, mutable=True)
        self.register(bytearray, 130, encode_binary, lambda r: bytearray(decode_binary(r)), mutable=True)
        self.register(set, 131, encode_unordered, lambda r: set(jl(r)), mutable=True)

        # random.Random
        def encode_random(d: random.Random) -> bytes:
            return jd(d.getstate())

        def decode_random(r: bytes) -> random.Random:
            state = jl(r)
            state = (state[0], tuple(state[1]), state[2])
            rng = random.Random()  # noqa: S311  # nosec B311
            rng.setstate(state)

            return rng

        def random_eq(left: random.Random, right: Any) -> bool:
            return isinstance(right, random.Random) and left.getstate() == right.getstate()

        self.register(random.Random, 133, encode_random, decode_random, mutable=True, eq=random_eq)
