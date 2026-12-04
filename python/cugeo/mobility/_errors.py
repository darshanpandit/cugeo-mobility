# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Structured status codes and refusal classes mirrored from `cugeo-mobility-core`."""

from __future__ import annotations

from enum import Enum
from typing import Callable, TypeVar

from ._rust import PyMobilityError

T = TypeVar("T")


class RefusalClass(str, Enum):
    """Layer rejection category corresponding to `cugeo_mobility_core::RefusalClass`."""

    InvalidInput = "InvalidInput"
    UnsupportedMeaning = "UnsupportedMeaning"
    MissingCapability = "MissingCapability"
    ResourceLimit = "ResourceLimit"


class ErrorCode(str, Enum):
    """Machine-readable status code corresponding to `cugeo_mobility_core::ErrorCode`."""

    EmptyOffsets = "EmptyOffsets"
    NonMonotonicOffsets = "NonMonotonicOffsets"
    LengthMismatch = "LengthMismatch"
    NonFiniteCoordinate = "NonFiniteCoordinate"
    OutOfDomainGeodetic = "OutOfDomainGeodetic"
    DecreasingTimestamp = "DecreasingTimestamp"
    NonPositiveThreshold = "NonPositiveThreshold"
    InvalidParameter = "InvalidParameter"
    CudaDriverUnavailable = "CudaDriverUnavailable"
    NvrtcUnavailable = "NvrtcUnavailable"
    NoCapableGpu = "NoCapableGpu"
    CudaCompilationFailed = "CudaCompilationFailed"
    CudaRuntimeFailure = "CudaRuntimeFailure"
    DeviceMemoryExhausted = "DeviceMemoryExhausted"

    @property
    def refusal_class(self) -> RefusalClass:
        if self in {
            ErrorCode.EmptyOffsets,
            ErrorCode.NonMonotonicOffsets,
            ErrorCode.LengthMismatch,
            ErrorCode.NonFiniteCoordinate,
            ErrorCode.OutOfDomainGeodetic,
            ErrorCode.DecreasingTimestamp,
            ErrorCode.NonPositiveThreshold,
            ErrorCode.InvalidParameter,
        }:
            return RefusalClass.InvalidInput
        if self in {
            ErrorCode.CudaDriverUnavailable,
            ErrorCode.NvrtcUnavailable,
            ErrorCode.NoCapableGpu,
        }:
            return RefusalClass.MissingCapability
        if self is ErrorCode.DeviceMemoryExhausted:
            return RefusalClass.ResourceLimit
        return RefusalClass.UnsupportedMeaning


class MobilityError(ValueError):
    """Structured refusal carrying `code` (`ErrorCode`), `refusal_class` (`RefusalClass`), and `detail`."""

    def __init__(self, code: ErrorCode, detail: str, refusal_class: RefusalClass | None = None):
        self.code = ErrorCode(code)
        self.refusal_class = RefusalClass(refusal_class) if refusal_class is not None else self.code.refusal_class
        self.detail = detail
        super().__init__(f"{self.code.value} ({self.refusal_class.value}): {self.detail}")


def classify_error(exc: BaseException) -> MobilityError:
    """Convert a `_rust.PyMobilityError` into a typed `MobilityError`; fails closed on unrelated exceptions."""
    if isinstance(exc, MobilityError):
        return exc
    if isinstance(exc, PyMobilityError):
        try:
            code = ErrorCode(exc.code)
            rclass = RefusalClass(exc.refusal_class)
        except ValueError as parse_err:
            raise TypeError(
                f"unrecognized cugeo-mobility error code ({exc.code!r}) or refusal class ({exc.refusal_class!r})"
            ) from parse_err
        return MobilityError(code, exc.detail, rclass)
    raise TypeError(f"cannot classify non-mobility exception {type(exc).__name__}: {exc}")


def call_rust(fn: Callable[..., T], *args, **kwargs) -> T:
    """Invoke a `_rust` binding and re-raise structured refusals as `MobilityError`."""
    try:
        return fn(*args, **kwargs)
    except MobilityError:
        raise
    except PyMobilityError as exc:
        raise classify_error(exc) from exc
