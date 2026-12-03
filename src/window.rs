//! The avatar window. Point OBS (Window Capture) at it and start the OBS virtual camera.

use crate::avatar::Avatar;
use crate::config::AvatarConfig;
use crate::player::Player;
use anyhow::Result;
use minifb::{Key, Window, WindowOptions};
use std::sync::Arc;
use std::time::Instant;

/// Runs on the main thread until the window is closed, Esc is pressed, or `stop()` says so.
pub fn run(cfg: &AvatarConfig, player: Arc<Player>, stop: impl Fn() -> bool) -> Result<()> {
    let mut avatar = Avatar::new(cfg)?;
    let (w, h) = (avatar.width, avatar.height);
    let mut window = Window::new("my-avatar", w, h, WindowOptions::default())?;
    window.set_target_fps(30);
    let mut buf = vec![0u32; w * h];
    let mut last = Instant::now();
    while window.is_open() && !window.is_key_down(Key::Escape) && !stop() {
        let dt = last.elapsed().as_secs_f32();
        last = Instant::now();
        avatar.frame(player.level(), dt, &mut buf);
        window.update_with_buffer(&buf, w, h)?;
    }
    Ok(())
}
