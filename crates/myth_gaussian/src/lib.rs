//! Target-independent schemas for Myth Gaussian assets.
//!
//! [`package`] describes a complete Gaussian experience and its companion
//! resources. [`stream`] describes pageable visual data and its physical
//! transports. This crate deliberately contains no filesystem, renderer,
//! scene, asset-server, or offline-cooker code.

#![forbid(unsafe_code)]

pub mod collision;
pub mod conformance;
pub mod package;
pub mod reference_math;
pub mod stream;
