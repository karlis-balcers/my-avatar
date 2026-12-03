//! Playback queue shared between the speech generator (producer) and the audio device
//! callback (consumer). Also exposes the current output loudness for the avatar's mouth.

use crate::dsp::Resampler;
use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

pub struct Player {
    rate: u32,
    gain: f32,
    queue: Mutex<Queue>,
    /// Loudness of what is being played right now, f32 bits, 0..~1.
    level: AtomicU32,
}

struct Queue {
    samples: VecDeque<f32>,
    resampler: Option<(u32, Resampler)>,
    /// Bumped on `clear()` so a producer can tell it was interrupted.
    generation: u64,
}

impl Player {
    /// `rate` is the output device's sample rate.
    pub fn new(rate: u32, gain: f32) -> Self {
        Self {
            rate,
            gain,
            queue: Mutex::new(Queue {
                samples: VecDeque::new(),
                resampler: None,
                generation: 0,
            }),
            level: AtomicU32::new(0),
        }
    }

    pub fn rate(&self) -> u32 {
        self.rate
    }

    /// Queue mono audio recorded at `rate`.
    pub fn push(&self, samples: &[f32], rate: u32) {
        let mut q = self.queue.lock().unwrap();
        let needs_new = !matches!(&q.resampler, Some((r, _)) if *r == rate);
        if needs_new {
            q.resampler = Some((rate, Resampler::new(rate, self.rate)));
        }
        let mut out = Vec::with_capacity(samples.len() * self.rate as usize / rate as usize + 2);
        q.resampler.as_mut().unwrap().1.process(samples, &mut out);
        let gain = self.gain;
        q.samples.extend(out.into_iter().map(|s| s * gain));
    }

    /// Stop talking right now (barge-in).
    pub fn clear(&self) {
        let mut q = self.queue.lock().unwrap();
        q.samples.clear();
        q.resampler = None;
        q.generation += 1;
    }

    pub fn generation(&self) -> u64 {
        self.queue.lock().unwrap().generation
    }

    pub fn queued_ms(&self) -> u64 {
        self.queue.lock().unwrap().samples.len() as u64 * 1000 / self.rate as u64
    }

    pub fn is_playing(&self) -> bool {
        !self.queue.lock().unwrap().samples.is_empty()
    }

    pub fn level(&self) -> f32 {
        f32::from_bits(self.level.load(Ordering::Relaxed))
    }

    /// Fill `out` (mono) from the queue, silence when empty. Called from the audio thread.
    pub fn fill(&self, out: &mut [f32]) {
        let mut sum = 0.0f32;
        {
            let mut q = self.queue.lock().unwrap();
            for s in out.iter_mut() {
                *s = q.samples.pop_front().unwrap_or(0.0);
                sum += *s * *s;
            }
        }
        let rms = if out.is_empty() {
            0.0
        } else {
            (sum / out.len() as f32).sqrt()
        };
        self.level.store(rms.to_bits(), Ordering::Relaxed);
    }

    /// Take everything queued (offline / simulate mode).
    pub fn drain_all(&self) -> Vec<f32> {
        self.queue.lock().unwrap().samples.drain(..).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_resamples_and_fill_reports_level() {
        let p = Player::new(48_000, 1.0);
        p.push(&vec![0.5; 2400], 24_000);
        assert!((p.queued_ms() as i64 - 100).abs() <= 1);
        let mut out = vec![0.0; 480];
        p.fill(&mut out);
        assert!((p.level() - 0.5).abs() < 0.05);
        p.clear();
        assert!(!p.is_playing());
        p.fill(&mut out);
        assert_eq!(p.level(), 0.0);
    }
}
