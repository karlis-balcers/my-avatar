//! Draws the avatar frame: either your photo with the jaw dropping in time with the voice,
//! or a built-in cartoon face. Pure pixel work, no window code here.

use crate::config::AvatarConfig;
use anyhow::{Context, Result, bail};

pub struct Avatar {
    pub width: usize,
    pub height: usize,
    background: u32,
    face: Face,
    open: f32,
    time: f32,
}

enum Face {
    Cartoon,
    Photo(Photo),
}

struct Photo {
    /// Photo scaled to the window, RGB.
    pixels: Vec<[f32; 3]>,
    /// Placement of the scaled photo inside the window.
    off_x: usize,
    off_y: usize,
    w: usize,
    h: usize,
    mouth_x: f32,
    mouth_y: f32,
    mouth_w: f32,
    chin_y: f32,
    jaw_w: f32,
    max_open: f32,
}

impl Avatar {
    pub fn new(cfg: &AvatarConfig) -> Result<Self> {
        let width = cfg.width.max(64) as usize;
        let height = cfg.height.max(64) as usize;
        let face = if cfg.image.is_empty() {
            Face::Cartoon
        } else {
            Face::Photo(Photo::load(cfg, width, height)?)
        };
        Ok(Self {
            width,
            height,
            background: cfg.background,
            face,
            open: 0.0,
            time: 0.0,
        })
    }

    /// How open the mouth is right now, 0..1 (after smoothing).
    pub fn openness(&self) -> f32 {
        self.open
    }

    /// Advance by `dt` seconds with the current output loudness and draw into `out` (0RGB).
    pub fn frame(&mut self, level: f32, dt: f32, out: &mut [u32]) {
        self.time += dt;
        let target = level_to_open(level);
        // Open fast, close a bit slower, like a real jaw.
        let speed = if target > self.open { 25.0 } else { 12.0 };
        self.open += (target - self.open) * (speed * dt).min(1.0);

        out.fill(self.background);
        match &self.face {
            Face::Cartoon => draw_cartoon(out, self.width, self.height, self.open, self.time),
            Face::Photo(p) => p.draw(out, self.width, self.open),
        }
    }
}

/// Map RMS loudness (speech is roughly 0.02..0.3) to mouth openness.
pub fn level_to_open(level: f32) -> f32 {
    ((level - 0.01) / 0.15).clamp(0.0, 1.0).powf(0.7)
}

impl Photo {
    fn load(cfg: &AvatarConfig, win_w: usize, win_h: usize) -> Result<Self> {
        let img = image::open(&cfg.image)
            .with_context(|| format!("opening avatar photo {}", cfg.image))?
            .to_rgb8();
        let (iw, ih) = img.dimensions();
        if cfg.mouth_y == 0 || cfg.mouth_width == 0 || cfg.chin_y <= cfg.mouth_y {
            bail!(
                "set avatar.mouth_x, mouth_y, mouth_width and chin_y (pixels in the {iw}x{ih} photo); \
                 chin_y must be below mouth_y"
            );
        }
        let scale = (win_w as f32 / iw as f32).min(win_h as f32 / ih as f32);
        let w = ((iw as f32 * scale).round() as usize).clamp(1, win_w);
        let h = ((ih as f32 * scale).round() as usize).clamp(1, win_h);
        let scaled = image::imageops::resize(
            &img,
            w as u32,
            h as u32,
            image::imageops::FilterType::Triangle,
        );
        let pixels = scaled
            .pixels()
            .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
            .collect();
        let mouth_w = cfg.mouth_width as f32 * scale;
        let jaw_w = if cfg.jaw_width > 0 {
            cfg.jaw_width as f32 * scale
        } else {
            mouth_w * 2.2
        };
        let max_open = if cfg.max_open > 0 {
            cfg.max_open as f32 * scale
        } else {
            (cfg.chin_y - cfg.mouth_y) as f32 * scale * 0.35
        };
        Ok(Self {
            pixels,
            off_x: (win_w - w) / 2,
            off_y: (win_h - h) / 2,
            w,
            h,
            mouth_x: cfg.mouth_x as f32 * scale,
            mouth_y: cfg.mouth_y as f32 * scale,
            mouth_w,
            chin_y: cfg.chin_y as f32 * scale,
            jaw_w,
            max_open,
        })
    }

    fn px(&self, x: usize, y: f32) -> [f32; 3] {
        // Linear interpolation between rows.
        let y = y.clamp(0.0, (self.h - 1) as f32);
        let y0 = y.floor() as usize;
        let y1 = (y0 + 1).min(self.h - 1);
        let f = y - y0 as f32;
        let a = self.pixels[y0 * self.w + x];
        let b = self.pixels[y1 * self.w + x];
        [
            a[0] + (b[0] - a[0]) * f,
            a[1] + (b[1] - a[1]) * f,
            a[2] + (b[2] - a[2]) * f,
        ]
    }

    fn draw(&self, out: &mut [u32], stride: usize, open: f32) {
        let drop = open * self.max_open;
        let x0 = (self.mouth_x - self.jaw_w / 2.0).max(0.0);
        let x1 = (self.mouth_x + self.jaw_w / 2.0).min(self.w as f32 - 1.0);
        let feather = (self.jaw_w * 0.2).max(1.0);
        let new_chin = self.chin_y + drop;
        // Fade the stretch out over a few rows below the chin so the neck doesn't tear.
        let fade = (self.max_open * 1.5).max(1.0);

        for y in 0..self.h {
            let yf = y as f32;
            for x in 0..self.w {
                let mut c = self.pixels[y * self.w + x];
                let xf = x as f32;
                if drop > 0.3 && xf >= x0 && xf <= x1 && yf >= self.mouth_y && yf <= new_chin + fade
                {
                    // Horizontal weight: 1 in the middle of the jaw, 0 at its edges.
                    let edge = (xf - x0).min(x1 - xf);
                    let mut wgt = smoothstep(0.0, feather, edge);
                    // Lower face stretched from [mouth_y, chin_y] to [mouth_y, chin_y + drop].
                    let sy = if yf <= new_chin {
                        self.mouth_y
                            + (yf - self.mouth_y) * (self.chin_y - self.mouth_y)
                                / (new_chin - self.mouth_y)
                    } else {
                        wgt *= 1.0 - (yf - new_chin) / fade;
                        yf - drop * (1.0 - (yf - new_chin) / fade)
                    };
                    let s = self.px(x, sy);
                    c = lerp3(c, s, wgt);

                    // Mouth opening: dark ellipse under the upper lip.
                    let cy = self.mouth_y + drop * 0.45;
                    let rx = self.mouth_w * 0.5 * (1.0 - 0.15 * open);
                    let ry = drop * 0.5;
                    let dx = (xf - self.mouth_x) / rx;
                    let dy = (yf - cy) / ry.max(0.5);
                    let d = (dx * dx + dy * dy).sqrt();
                    if d < 1.0 {
                        let inside = smoothstep(1.0, 0.85, d);
                        // A hint of upper teeth at the top of the opening when it's wide.
                        let teeth = open > 0.35 && dy < -0.45 && dx.abs() < 0.7;
                        let col = if teeth {
                            [215.0, 210.0, 200.0]
                        } else {
                            [45.0, 14.0, 18.0]
                        };
                        c = lerp3(c, col, inside);
                    }
                }
                out[(y + self.off_y) * stride + x + self.off_x] = rgb(c);
            }
        }
    }
}

fn draw_cartoon(out: &mut [u32], w: usize, h: usize, open: f32, time: f32) {
    let cx = w as f32 / 2.0;
    let cy = h as f32 / 2.0;
    let r = w.min(h) as f32 * 0.38;
    let skin = [240.0, 200.0, 170.0];
    ellipse(out, w, h, cx, cy, r * 0.9, r, skin);
    // Blink for 120 ms every ~4 s.
    let blink = (time % 4.2) < 0.12;
    let eye_ry = if blink { r * 0.012 } else { r * 0.085 };
    for side in [-1.0, 1.0] {
        ellipse(
            out,
            w,
            h,
            cx + side * r * 0.33,
            cy - r * 0.2,
            r * 0.075,
            eye_ry,
            [40.0, 40.0, 50.0],
        );
    }
    let mouth_ry = r * 0.025 + open * r * 0.2;
    ellipse(
        out,
        w,
        h,
        cx,
        cy + r * 0.45,
        r * 0.3 * (1.0 - 0.2 * open),
        mouth_ry,
        [120.0, 30.0, 40.0],
    );
}

/// Anti-aliased filled ellipse.
#[allow(clippy::too_many_arguments)]
fn ellipse(out: &mut [u32], w: usize, h: usize, cx: f32, cy: f32, rx: f32, ry: f32, col: [f32; 3]) {
    let ys = ((cy - ry - 2.0).max(0.0) as usize)..((cy + ry + 2.0).min(h as f32) as usize);
    let xs = ((cx - rx - 2.0).max(0.0) as usize)..((cx + rx + 2.0).min(w as f32) as usize);
    for y in ys {
        for x in xs.clone() {
            let dx = (x as f32 + 0.5 - cx) / rx;
            let dy = (y as f32 + 0.5 - cy) / ry;
            // Approximate signed distance in pixels.
            let d = ((dx * dx + dy * dy).sqrt() - 1.0) * rx.min(ry);
            let a = (0.5 - d).clamp(0.0, 1.0);
            if a > 0.0 {
                let i = y * w + x;
                out[i] = rgb(lerp3(unrgb(out[i]), col, a));
            }
        }
    }
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn rgb(c: [f32; 3]) -> u32 {
    let q = |v: f32| v.clamp(0.0, 255.0) as u32;
    (q(c[0]) << 16) | (q(c[1]) << 8) | q(c[2])
}

fn unrgb(p: u32) -> [f32; 3] {
    [
        ((p >> 16) & 255) as f32,
        ((p >> 8) & 255) as f32,
        (p & 255) as f32,
    ]
}

/// Save a frame as PNG (used by the `preview` command to check mouth settings).
pub fn save_png(path: &std::path::Path, frame: &[u32], w: usize, h: usize) -> Result<()> {
    let mut img = image::RgbImage::new(w as u32, h as u32);
    for (i, p) in frame.iter().enumerate() {
        let c = unrgb(*p);
        img.put_pixel(
            (i % w) as u32,
            (i / w) as u32,
            image::Rgb([c[0] as u8, c[1] as u8, c[2] as u8]),
        );
    }
    img.save(path)
        .with_context(|| format!("saving {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mouth_follows_level_with_smoothing() {
        let cfg = AvatarConfig {
            width: 200,
            height: 200,
            ..AvatarConfig::default()
        };
        let mut a = Avatar::new(&cfg).unwrap();
        let mut frame = vec![0u32; 200 * 200];
        a.frame(0.0, 1.0 / 30.0, &mut frame);
        assert_eq!(a.openness(), 0.0);
        let closed = frame.clone();
        for _ in 0..10 {
            a.frame(0.2, 1.0 / 30.0, &mut frame);
        }
        assert!(a.openness() > 0.9, "{}", a.openness());
        assert_ne!(closed, frame, "open mouth should look different");
        for _ in 0..30 {
            a.frame(0.0, 1.0 / 30.0, &mut frame);
        }
        assert!(a.openness() < 0.05);
    }

    #[test]
    fn photo_jaw_moves_only_lower_face() {
        let dir = std::env::temp_dir().join(format!("avatar-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("face.png");
        // Vertical gradient "photo" with a horizontal stripe as the mouth.
        let mut img = image::RgbImage::new(100, 100);
        for (x, y, p) in img.enumerate_pixels_mut() {
            *p = image::Rgb([(y * 2) as u8, 120, (x * 2) as u8]);
        }
        img.save(&path).unwrap();
        let cfg = AvatarConfig {
            image: path.to_string_lossy().into(),
            width: 100,
            height: 100,
            mouth_x: 50,
            mouth_y: 60,
            mouth_width: 20,
            chin_y: 85,
            ..AvatarConfig::default()
        };
        let mut a = Avatar::new(&cfg).unwrap();
        let mut closed = vec![0u32; 100 * 100];
        a.frame(0.0, 0.1, &mut closed);
        let mut open = vec![0u32; 100 * 100];
        for _ in 0..20 {
            a.frame(0.3, 0.05, &mut open);
        }
        // Eyes / forehead untouched, mouth area changed.
        assert_eq!(closed[..55 * 100], open[..55 * 100]);
        assert_ne!(closed[60 * 100..90 * 100], open[60 * 100..90 * 100]);
        // Far left/right columns untouched.
        for y in 0..100 {
            assert_eq!(closed[y * 100 + 2], open[y * 100 + 2]);
        }
        std::fs::remove_dir_all(dir).ok();
    }
}
