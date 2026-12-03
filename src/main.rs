use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use my_avatar::avatar::{Avatar, save_png};
#[cfg(feature = "app")]
use my_avatar::config::InputSource;
use my_avatar::config::{Config, EXAMPLE_CONFIG};
use my_avatar::dsp::{STT_RATE, Vad, resample, to_mono};
use my_avatar::pipeline::{self, Options};
use my_avatar::player::Player;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Parser)]
#[command(version, about = "Real-time AI stand-in for video calls")]
struct Cli {
    /// Settings file.
    #[arg(short, long, global = true, default_value = "my-avatar.toml")]
    config: PathBuf,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Listen, answer and show the avatar window (default).
    Run,
    /// List audio devices, to fill in input.device / output.device.
    Devices,
    /// Write an example settings file.
    Init,
    /// Speak a line through the output device: checks the voice and the audio routing.
    Say { text: String },
    /// Run the whole pipeline on a WAV file instead of live audio, writing the replies to a WAV.
    Simulate {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    /// Render the avatar with the mouth open to a PNG, to tune the mouth position.
    Preview {
        #[arg(long, default_value_t = 1.0)]
        open: f32,
        #[arg(long, default_value = "preview.png")]
        out: PathBuf,
    },
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .with_target(false)
        .init();
    let cli = Cli::parse();
    match cli.command.unwrap_or(Command::Run) {
        Command::Init => init(&cli.config),
        Command::Simulate { input, output } => simulate(load(&cli.config)?, &input, &output),
        Command::Preview { open, out } => preview(load(&cli.config)?, open, &out),
        #[cfg(feature = "app")]
        Command::Devices => my_avatar::devices::list(),
        #[cfg(feature = "app")]
        Command::Say { text } => say(load(&cli.config)?, text),
        #[cfg(feature = "app")]
        Command::Run => run(load(&cli.config)?),
        #[cfg(not(feature = "app"))]
        _ => bail!("built without the `app` feature: no audio devices or window"),
    }
}

fn load(path: &Path) -> Result<Config> {
    if !path.exists() {
        bail!(
            "{} not found. Run `my-avatar init` to create one.",
            path.display()
        );
    }
    Config::load(path)
}

fn init(path: &Path) -> Result<()> {
    if path.exists() {
        bail!("{} already exists, not overwriting", path.display());
    }
    std::fs::write(path, EXAMPLE_CONFIG)?;
    println!(
        "Wrote {}. Edit it, then run `my-avatar devices` to pick audio devices.",
        path.display()
    );
    Ok(())
}

fn runtime() -> Result<tokio::runtime::Runtime> {
    Ok(tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?)
}

#[cfg(feature = "app")]
fn run(cfg: Config) -> Result<()> {
    use my_avatar::devices;
    let (_out_stream, player) = devices::start_playback(&cfg)?;
    let (ev_tx, ev_rx) = tokio::sync::mpsc::unbounded_channel();
    let _in_stream = devices::start_capture(&cfg, ev_tx, player.clone())?;

    let opts = Options {
        barge_in: cfg.conversation.barge_in && cfg.input.source == InputSource::Loopback,
    };
    let avatar_cfg = cfg.avatar.clone();
    let p = player.clone();
    let rt = runtime()?;
    let worker = std::thread::spawn(move || rt.block_on(pipeline::run(cfg, opts, ev_rx, p)));

    tracing::info!("ready. Press Esc in the avatar window (or Ctrl+C) to quit.");
    if avatar_cfg.enabled {
        my_avatar::window::run(&avatar_cfg, player, || worker.is_finished())?;
        if !worker.is_finished() {
            return Ok(());
        }
    }
    worker
        .join()
        .map_err(|_| anyhow::anyhow!("pipeline thread panicked"))?
}

#[cfg(feature = "app")]
fn say(cfg: Config, text: String) -> Result<()> {
    use my_avatar::tts::Tts;
    let (_stream, player) = my_avatar::devices::start_playback(&cfg)?;
    let tts = Tts::new(cfg.tts.clone());
    tts.check()?;
    runtime()?.block_on(async {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        tx.send(text)?;
        drop(tx);
        let t = std::time::Instant::now();
        tts.speak(rx, player.clone()).await?;
        tracing::info!("speech generated in {} ms", t.elapsed().as_millis());
        while player.is_playing() {
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        Ok(())
    })
}

fn simulate(cfg: Config, input: &Path, output: &Path) -> Result<()> {
    let mut reader =
        hound::WavReader::open(input).with_context(|| format!("opening {}", input.display()))?;
    let spec = reader.spec();
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let max = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 / max))
                .collect::<Result<_, _>>()?
        }
    };
    let mut mono = Vec::new();
    to_mono(&samples, spec.channels as usize, &mut mono);
    let audio = resample(&mono, spec.sample_rate, STT_RATE);

    let mut vad = Vad::new(cfg.vad.clone());
    let mut events = Vec::new();
    vad.push(&audio, &mut events);
    // Trailing silence so a final sentence gets closed.
    vad.push(&vec![0.0; STT_RATE as usize * 2], &mut events);
    vad.finish(&mut events);
    tracing::info!(
        "found {} speech events in {}",
        events.len(),
        input.display()
    );

    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    for e in events {
        tx.send(e)?;
    }
    drop(tx);
    let player = Arc::new(Player::new(24_000, cfg.output.gain));
    runtime()?.block_on(pipeline::run(
        cfg,
        Options { barge_in: false },
        rx,
        player.clone(),
    ))?;

    let out = player.drain_all();
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 24_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(output, spec)?;
    for s in &out {
        w.write_sample((s.clamp(-1.0, 1.0) * 32767.0) as i16)?;
    }
    w.finalize()?;
    println!(
        "Wrote {:.1} s of replies to {}",
        out.len() as f32 / 24_000.0,
        output.display()
    );
    Ok(())
}

fn preview(cfg: Config, open: f32, out: &Path) -> Result<()> {
    let mut avatar = Avatar::new(&cfg.avatar)?;
    let mut frame = vec![0u32; avatar.width * avatar.height];
    // Find the loudness that gives the requested openness, then settle the smoothing.
    let level = (0..=1000)
        .map(|i| i as f32 / 1000.0)
        .find(|l| my_avatar::avatar::level_to_open(*l) >= open.clamp(0.0, 1.0))
        .unwrap_or(1.0);
    for _ in 0..60 {
        avatar.frame(level, 1.0 / 30.0, &mut frame);
    }
    save_png(out, &frame, avatar.width, avatar.height)?;
    println!("Wrote {}", out.display());
    Ok(())
}
