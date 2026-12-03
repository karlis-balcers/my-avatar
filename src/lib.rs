//! my-avatar: a real-time AI stand-in for calls.
//!
//! The core (everything except `devices` and `window`) has no audio or GUI dependencies,
//! so it can be tested anywhere with `cargo test --no-default-features`.

pub mod avatar;
pub mod brain;
pub mod config;
pub mod dsp;
pub mod pipeline;
pub mod player;
pub mod stt;
pub mod text;
pub mod tts;

#[cfg(feature = "app")]
pub mod devices;
#[cfg(feature = "app")]
pub mod window;
