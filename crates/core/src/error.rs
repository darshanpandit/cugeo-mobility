// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Status codes and refusal classes for trajectory validation and execution.

use serde::{Deserialize, Serialize};
use std::fmt;

/// High-level rejection category owned by the rejecting layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RefusalClass {
    InvalidInput,
    UnsupportedMeaning,
    MissingCapability,
    ResourceLimit,
}

/// Machine-readable status code; callers branch on `ErrorCode`, never message text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ErrorCode {
    EmptyOffsets,
    NonMonotonicOffsets,
    LengthMismatch,
    NonFiniteCoordinate,
    OutOfDomainGeodetic,
    DecreasingTimestamp,
    NonPositiveThreshold,
    InvalidParameter,
    CudaDriverUnavailable,
    NvrtcUnavailable,
    NoCapableGpu,
    CudaCompilationFailed,
    CudaRuntimeFailure,
    DeviceMemoryExhausted,
}

impl ErrorCode {
    pub const fn refusal_class(self) -> RefusalClass {
        match self {
            Self::EmptyOffsets
            | Self::NonMonotonicOffsets
            | Self::LengthMismatch
            | Self::NonFiniteCoordinate
            | Self::OutOfDomainGeodetic
            | Self::DecreasingTimestamp
            | Self::NonPositiveThreshold
            | Self::InvalidParameter => RefusalClass::InvalidInput,
            Self::CudaDriverUnavailable
            | Self::NvrtcUnavailable
            | Self::NoCapableGpu => RefusalClass::MissingCapability,
            Self::DeviceMemoryExhausted => RefusalClass::ResourceLimit,
            Self::CudaCompilationFailed | Self::CudaRuntimeFailure => RefusalClass::UnsupportedMeaning,
        }
    }
}

/// Structured failure carrying `ErrorCode`, `RefusalClass`, and diagnostic context.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MobilityError {
    pub code: ErrorCode,
    pub refusal_class: RefusalClass,
    pub detail: String,
}

impl MobilityError {
    pub fn new(code: ErrorCode, detail: impl Into<String>) -> Self {
        Self {
            code,
            refusal_class: code.refusal_class(),
            detail: detail.into(),
        }
    }
}

impl fmt::Display for MobilityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?} ({:?}): {}", self.code, self.refusal_class, self.detail)
    }
}

impl std::error::Error for MobilityError {}

pub type Result<T> = std::result::Result<T, MobilityError>;
