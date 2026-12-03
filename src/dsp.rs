//! Small audio helpers: resampling, levels, and the voice activity detector that cuts
//! the incoming stream into utterances.

use crate::config::VadConfig;
use std::collections::VecDeque;

/// Sample rate everything is converted to before speech recognition.
pub const STT_RATE: u32 = 16_000;

/// Linear-interpolation resampler that keeps state between chunks, so a stream can be fed
/// in pieces without clicks. Good enough for speech.
#[derive(Debug, Clone)]
pub struct Resampler {
    from: u32,
    to: u32,
    /// Position of the next output sample, in input samples, relative to `last`.
    pos: f64,
    last: Option<f32>,
}

impl Resampler {
    pub fn new(from: u32, to: u32) -> Self {
        Self {
            from,
            to,
            pos: 0.0,
            last: None,
        }
    }

    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        if self.from == self.to {
            out.extend_from_slice(input);
            return;
        }
        if input.is_empty() {
            return;
        }
        let step = self.from as f64 / self.to as f64;
        // Virtual signal: [last, input...]; index 0 is `last` (or input[0] on the first call).
        let prev = self.last.unwrap_or(input[0]);
        let at = |i: usize| if i == 0 { prev } else { input[i - 1] };
        let len = input.len() + 1;
        while self.pos + 1.0 < len as f64 {
            let i = self.pos.floor() as usize;
            let frac = (self.pos - i as f64) as f32;
            let a = at(i);
            let b = at(i + 1);
            out.push(a + (b - a) * frac);
            self.pos += step;
        }
        self.pos -= input.len() as f64;
        self.last = Some(input[input.len() - 1]);
    }
}

/// One-shot resample of a whole buffer.
pub fn resample(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    let mut out = Vec::with_capacity(input.len() * to as usize / from.max(1) as usize + 2);
    Resampler::new(from, to).process(input, &mut out);
    out
}

/// Average interleaved channels into mono.
pub fn to_mono(interleaved: &[f32], channels: usize, out: &mut Vec<f32>) {
    if channels <= 1 {
        out.extend_from_slice(interleaved);
        return;
    }
    for frame in interleaved.chunks_exact(channels) {
        out.push(frame.iter().sum::<f32>() / channels as f32);
    }
}

pub fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    (samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32).sqrt()
}

pub fn i16_to_f32(bytes: &[u8], out: &mut Vec<f32>) {
    for pair in bytes.chunks_exact(2) {
        out.push(i16::from_le_bytes([pair[0], pair[1]]) as f32 / 32768.0);
    }
}

/// 16-bit mono WAV in memory.
pub fn wav_bytes(samples: &[f32], rate: u32) -> Vec<u8> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut cursor = std::io::Cursor::new(Vec::new());
    {
        let mut w = hound::WavWriter::new(&mut cursor, spec).expect("wav header");
        for s in samples {
            w.write_sample((s.clamp(-1.0, 1.0) * 32767.0) as i16)
                .expect("wav write");
        }
        w.finalize().expect("wav finalize");
    }
    cursor.into_inner()
}

#[derive(Debug, Clone, PartialEq)]
pub enum VadEvent {
    /// Someone started talking (used for barge-in).
    SpeechStart,
    /// A finished utterance, 16 kHz mono.
    Utterance(Vec<f32>),
}

const FRAME: usize = (STT_RATE / 50) as usize; // 20 ms

/// Energy-based voice activity detector with an adaptive noise floor.
/// Feed it 16 kHz mono audio in any chunk size.
pub struct Vad {
    cfg: VadConfig,
    pending: Vec<f32>,
    preroll: VecDeque<f32>,
    noise: f32,
    in_speech: bool,
    speech_frames: u32,
    silence_frames: u32,
    voiced_frames: u32,
    current: Vec<f32>,
}

impl Vad {
    pub fn new(cfg: VadConfig) -> Self {
        Self {
            cfg,
            pending: Vec::new(),
            preroll: VecDeque::new(),
            noise: 0.0,
            in_speech: false,
            speech_frames: 0,
            silence_frames: 0,
            voiced_frames: 0,
            current: Vec::new(),
        }
    }

    fn ms_to_frames(ms: u32) -> u32 {
        (ms / 20).max(1)
    }

    pub fn is_speaking(&self) -> bool {
        self.in_speech
    }

    /// Drop anything collected so far (e.g. while the avatar itself is talking into the same mic).
    pub fn reset(&mut self) {
        self.pending.clear();
        self.preroll.clear();
        self.in_speech = false;
        self.speech_frames = 0;
        self.silence_frames = 0;
        self.current.clear();
    }

    pub fn push(&mut self, samples: &[f32], events: &mut Vec<VadEvent>) {
        self.pending.extend_from_slice(samples);
        let mut start = 0;
        while self.pending.len() - start >= FRAME {
            let frame: Vec<f32> = self.pending[start..start + FRAME].to_vec();
            start += FRAME;
            self.frame(&frame, events);
        }
        self.pending.drain(..start);
    }

    /// Flush a trailing utterance at end of input.
    pub fn finish(&mut self, events: &mut Vec<VadEvent>) {
        if self.in_speech {
            self.end_utterance(events);
        }
    }

    fn frame(&mut self, frame: &[f32], events: &mut Vec<VadEvent>) {
        let level = rms(frame);
        let threshold = self.cfg.min_rms.max(self.noise * self.cfg.noise_ratio);
        let loud = level > threshold;

        // Noise floor: follow quickly downwards, slowly upwards, and only learn from quiet frames.
        if !loud {
            if self.noise == 0.0 || level < self.noise {
                self.noise = self.noise * 0.7 + level * 0.3;
                if self.noise == 0.0 {
                    self.noise = level;
                }
            } else {
                self.noise = self.noise * 0.995 + level * 0.005;
            }
        }

        if self.in_speech {
            self.current.extend_from_slice(frame);
            if loud {
                self.silence_frames = 0;
                self.voiced_frames += 1;
            } else {
                self.silence_frames += 1;
            }
            let too_long = self.current.len() as u64 * 1000
                >= self.cfg.max_utterance_ms as u64 * STT_RATE as u64;
            if self.silence_frames >= Self::ms_to_frames(self.cfg.end_silence_ms) || too_long {
                self.end_utterance(events);
            }
            return;
        }

        // Not in speech: keep a pre-roll buffer and look for a run of loud frames.
        self.preroll.extend(frame.iter().copied());
        let keep = (self.cfg.preroll_ms as usize * STT_RATE as usize / 1000).max(FRAME);
        while self.preroll.len() > keep {
            self.preroll.pop_front();
        }
        if loud {
            self.speech_frames += 1;
        } else {
            self.speech_frames = 0;
        }
        if self.speech_frames >= Self::ms_to_frames(self.cfg.start_ms) {
            self.in_speech = true;
            self.silence_frames = 0;
            self.voiced_frames = self.speech_frames;
            self.current = self.preroll.drain(..).collect();
            events.push(VadEvent::SpeechStart);
        }
    }

    fn end_utterance(&mut self, events: &mut Vec<VadEvent>) {
        self.in_speech = false;
        self.speech_frames = 0;
        let mut audio = std::mem::take(&mut self.current);
        // Keep only ~200 ms of the trailing silence; recognition doesn't need the rest.
        let tail = (self.silence_frames.saturating_sub(10)) as usize * FRAME;
        audio.truncate(audio.len().saturating_sub(tail));
        self.silence_frames = 0;
        let voiced_ms = self.voiced_frames as u64 * 20;
        self.voiced_frames = 0;
        if voiced_ms >= self.cfg.min_utterance_ms as u64 {
            events.push(VadEvent::Utterance(audio));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(ms: u32, amp: f32) -> Vec<f32> {
        let n = (STT_RATE * ms / 1000) as usize;
        (0..n)
            .map(|i| amp * (i as f32 * 2.0 * std::f32::consts::PI * 220.0 / STT_RATE as f32).sin())
            .collect()
    }

    #[test]
    fn resampler_keeps_length_ratio_across_chunks() {
        let input: Vec<f32> = (0..48_000).map(|i| (i as f32 * 0.01).sin()).collect();
        let mut r = Resampler::new(48_000, 16_000);
        let mut out = Vec::new();
        for chunk in input.chunks(480) {
            r.process(chunk, &mut out);
        }
        assert!((out.len() as i64 - 16_000).abs() <= 2, "got {}", out.len());
        // Upsampling too.
        let up = resample(&input[..1600], 16_000, 24_000);
        assert!((up.len() as i64 - 2400).abs() <= 2, "got {}", up.len());
    }

    #[test]
    fn vad_finds_two_utterances() {
        let mut audio = vec![0.0005; (STT_RATE / 2) as usize];
        audio.extend(tone(800, 0.3));
        audio.extend(vec![0.0005; STT_RATE as usize]);
        audio.extend(tone(600, 0.3));
        audio.extend(vec![0.0005; STT_RATE as usize]);
        let mut vad = Vad::new(VadConfig::default());
        let mut ev = Vec::new();
        for chunk in audio.chunks(333) {
            vad.push(chunk, &mut ev);
        }
        vad.finish(&mut ev);
        let utterances: Vec<usize> = ev
            .iter()
            .filter_map(|e| match e {
                VadEvent::Utterance(a) => Some(a.len()),
                _ => None,
            })
            .collect();
        let starts = ev.iter().filter(|e| **e == VadEvent::SpeechStart).count();
        assert_eq!(starts, 2);
        assert_eq!(utterances.len(), 2);
        // ~800ms speech + preroll + trailing silence.
        assert!(
            utterances[0] > 16 * 800 && utterances[0] < 16 * 1400,
            "{}",
            utterances[0]
        );
    }

    #[test]
    fn vad_drops_short_clicks() {
        let mut audio = vec![0.0; 8000];
        audio.extend(tone(150, 0.5));
        audio.extend(vec![0.0; 16000]);
        let mut vad = Vad::new(VadConfig {
            preroll_ms: 0,
            ..VadConfig::default()
        });
        let mut ev = Vec::new();
        vad.push(&audio, &mut ev);
        assert!(!ev.iter().any(|e| matches!(e, VadEvent::Utterance(_))));
    }

    #[test]
    fn wav_roundtrip() {
        let bytes = wav_bytes(&tone(100, 0.5), STT_RATE);
        let r = hound::WavReader::new(std::io::Cursor::new(bytes)).unwrap();
        assert_eq!(r.spec().sample_rate, STT_RATE);
        assert_eq!(r.len(), 1600);
    }
}
