//! Real audio devices via cpal. On Windows, recording from an *output* device uses WASAPI
//! loopback, which is how we hear the meeting.

use crate::config::{Config, InputSource};
use crate::dsp::{Resampler, STT_RATE, Vad, VadEvent, to_mono};
use crate::player::Player;
use anyhow::{Context, Result, anyhow, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, SampleFormat, SizedSample};
use std::sync::Arc;
use std::sync::mpsc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc::UnboundedSender;
use tracing::{info, warn};

pub fn list() -> Result<()> {
    let host = cpal::default_host();
    let def_in = host.default_input_device().map(|d| d.to_string());
    let def_out = host.default_output_device().map(|d| d.to_string());
    println!("Microphones (input.source = \"mic\"):");
    for d in host.input_devices()? {
        let name = d.to_string();
        let mark = if Some(&name) == def_in.as_ref() {
            "  (default)"
        } else {
            ""
        };
        println!("  {name}{mark}");
    }
    println!("\nOutputs (output.device, or input.device with input.source = \"loopback\"):");
    for d in host.output_devices()? {
        let name = d.to_string();
        let mark = if Some(&name) == def_out.as_ref() {
            "  (default)"
        } else {
            ""
        };
        println!("  {name}{mark}");
    }
    Ok(())
}

fn find(devices: impl Iterator<Item = cpal::Device>, part: &str) -> Option<cpal::Device> {
    let part = part.to_lowercase();
    devices
        .into_iter()
        .find(|d| d.to_string().to_lowercase().contains(&part))
}

fn output_device(part: &str) -> Result<cpal::Device> {
    let host = cpal::default_host();
    if part.is_empty() {
        return host
            .default_output_device()
            .ok_or_else(|| anyhow!("no default output device"));
    }
    find(host.output_devices()?, part)
        .ok_or_else(|| anyhow!("no output device matching \"{part}\" (run `my-avatar devices`)"))
}

fn input_device(part: &str) -> Result<cpal::Device> {
    let host = cpal::default_host();
    if part.is_empty() {
        return host
            .default_input_device()
            .ok_or_else(|| anyhow!("no default microphone"));
    }
    find(host.input_devices()?, part)
        .ok_or_else(|| anyhow!("no microphone matching \"{part}\" (run `my-avatar devices`)"))
}

/// Open the speaking side. Returns the stream (keep it alive) and the player to feed.
pub fn start_playback(cfg: &Config) -> Result<(cpal::Stream, Arc<Player>)> {
    let device = output_device(&cfg.output.device)?;
    let supported = device
        .default_output_config()
        .context("output device config")?;
    let config = supported.config();
    let channels = config.channels as usize;
    let player = Arc::new(Player::new(config.sample_rate, cfg.output.gain));
    info!(
        "speaking into: {device} ({} Hz, {channels} ch)",
        config.sample_rate
    );

    let p = player.clone();
    let stream = match supported.sample_format() {
        SampleFormat::F32 => build_output::<f32>(&device, &config, channels, p)?,
        SampleFormat::I16 => build_output::<i16>(&device, &config, channels, p)?,
        SampleFormat::I32 => build_output::<i32>(&device, &config, channels, p)?,
        SampleFormat::U16 => build_output::<u16>(&device, &config, channels, p)?,
        other => bail!("unsupported output sample format {other:?}"),
    };
    stream.play()?;
    Ok((stream, player))
}

fn build_output<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    channels: usize,
    player: Arc<Player>,
) -> Result<cpal::Stream>
where
    T: SizedSample + FromSample<f32>,
{
    let mut mono = Vec::new();
    let stream = device.build_output_stream::<T, _, _>(
        *config,
        move |data: &mut [T], _| {
            mono.resize(data.len() / channels, 0.0);
            player.fill(&mut mono);
            for (frame, s) in data.chunks_mut(channels).zip(mono.iter()) {
                for out in frame {
                    *out = T::from_sample(*s);
                }
            }
        },
        |e| warn!("output stream error: {e}"),
        None,
    )?;
    Ok(stream)
}

/// Open the listening side. Utterances are sent to `events`.
/// `player` is used to ignore our own voice when listening on a real mic next to the speakers.
pub fn start_capture(
    cfg: &Config,
    events: UnboundedSender<VadEvent>,
    player: Arc<Player>,
) -> Result<cpal::Stream> {
    let (device, supported) = match cfg.input.source {
        InputSource::Loopback => {
            let d = output_device(&cfg.input.device)?;
            let c = d
                .default_output_config()
                .context("loopback device config")?;
            (d, c)
        }
        InputSource::Mic => {
            let d = input_device(&cfg.input.device)?;
            let c = d.default_input_config().context("microphone config")?;
            (d, c)
        }
    };
    let out_name = output_device(&cfg.output.device)
        .map(|d| d.to_string())
        .unwrap_or_default();
    if cfg.input.source == InputSource::Loopback && device.to_string() == out_name {
        bail!(
            "listening to and speaking into the same device ({out_name}) would make the avatar hear itself"
        );
    }
    let config = supported.config();
    let channels = config.channels as usize;
    let rate = config.sample_rate;
    info!(
        "listening to: {device} ({:?}, {rate} Hz, {channels} ch)",
        cfg.input.source
    );

    // The audio callback only copies; resampling and VAD run on their own thread.
    let (raw_tx, raw_rx) = mpsc::channel::<Vec<f32>>();
    let stream = match supported.sample_format() {
        SampleFormat::F32 => build_input::<f32>(&device, &config, raw_tx)?,
        SampleFormat::I16 => build_input::<i16>(&device, &config, raw_tx)?,
        SampleFormat::I32 => build_input::<i32>(&device, &config, raw_tx)?,
        SampleFormat::U16 => build_input::<u16>(&device, &config, raw_tx)?,
        other => bail!("unsupported input sample format {other:?}"),
    };

    let vad_cfg = cfg.vad.clone();
    let half_duplex = cfg.input.source == InputSource::Mic;
    std::thread::Builder::new()
        .name("vad".into())
        .spawn(move || {
            let mut resampler = Resampler::new(rate, STT_RATE);
            let mut vad = Vad::new(vad_cfg);
            let mut mono = Vec::new();
            let mut resampled = Vec::new();
            let mut ev = Vec::new();
            let mut last_playing = Instant::now() - Duration::from_secs(10);
            loop {
                let chunk = match raw_rx.recv_timeout(Duration::from_millis(100)) {
                    Ok(c) => c,
                    // WASAPI loopback delivers nothing while nothing plays; feed silence so a
                    // sentence that ends in total silence still gets finished.
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        if vad.is_speaking() {
                            vad.push(&vec![0.0; STT_RATE as usize / 10], &mut ev);
                            for e in ev.drain(..) {
                                if events.send(e).is_err() {
                                    return;
                                }
                            }
                        }
                        continue;
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => return,
                };
                mono.clear();
                to_mono(&chunk, channels, &mut mono);
                resampled.clear();
                resampler.process(&mono, &mut resampled);
                if half_duplex {
                    // A mic in the room hears the speakers: ignore everything while we talk + a short tail.
                    if player.is_playing() {
                        last_playing = Instant::now();
                    }
                    if last_playing.elapsed() < Duration::from_millis(400) {
                        vad.reset();
                        continue;
                    }
                }
                vad.push(&resampled, &mut ev);
                for e in ev.drain(..) {
                    if events.send(e).is_err() {
                        return;
                    }
                }
            }
        })?;

    stream.play()?;
    Ok(stream)
}

fn build_input<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    tx: mpsc::Sender<Vec<f32>>,
) -> Result<cpal::Stream>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let stream = device.build_input_stream::<T, _, _>(
        *config,
        move |data: &[T], _| {
            let _ = tx.send(data.iter().map(|s| s.to_sample::<f32>()).collect());
        },
        |e| warn!("input stream error: {e}"),
        None,
    )?;
    Ok(stream)
}
