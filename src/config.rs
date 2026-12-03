//! Settings, loaded from a TOML file. Every field has a default so a partial file works.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Config {
    pub input: InputConfig,
    pub output: OutputConfig,
    pub vad: VadConfig,
    pub stt: SttConfig,
    pub brain: BrainConfig,
    pub tts: TtsConfig,
    pub avatar: AvatarConfig,
    pub conversation: ConversationConfig,
}

impl Config {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading config {}", path.display()))?;
        toml::from_str(&text).with_context(|| format!("parsing config {}", path.display()))
    }
}

/// Where the avatar listens.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum InputSource {
    /// Record what the computer plays (the meeting audio). Windows WASAPI loopback.
    Loopback,
    /// Record a real microphone (people in the room).
    Mic,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct InputConfig {
    pub source: InputSource,
    /// Part of the device name, case-insensitive. Empty = system default.
    /// For `loopback` this is an *output* device (e.g. "Speakers", "Headphones").
    pub device: String,
}

impl Default for InputConfig {
    fn default() -> Self {
        Self {
            source: InputSource::Loopback,
            device: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct OutputConfig {
    /// Part of the output device name. For meetings use the virtual cable, e.g. "CABLE Input".
    /// Empty = system default output (speakers).
    pub device: String,
    /// Output volume multiplier.
    pub gain: f32,
}

impl Default for OutputConfig {
    fn default() -> Self {
        Self {
            device: "CABLE Input".into(),
            gain: 1.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct VadConfig {
    /// Minimum RMS (0..1) that can count as speech, whatever the noise floor is.
    pub min_rms: f32,
    /// Speech must be this many times louder than the tracked noise floor.
    pub noise_ratio: f32,
    /// Speech must last this long before an utterance starts.
    pub start_ms: u32,
    /// Silence that ends an utterance.
    pub end_silence_ms: u32,
    /// Audio kept from just before speech started.
    pub preroll_ms: u32,
    /// Utterances with less voiced audio than this are dropped (coughs, clicks).
    pub min_utterance_ms: u32,
    /// Long monologues are cut into pieces of this length.
    pub max_utterance_ms: u32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            min_rms: 0.01,
            noise_ratio: 3.0,
            start_ms: 100,
            end_silence_ms: 700,
            preroll_ms: 300,
            min_utterance_ms: 250,
            max_utterance_ms: 20_000,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum SttKind {
    /// whisper.cpp `whisper-server` running locally (POST /inference).
    WhisperServer,
    /// Any OpenAI-compatible `/audio/transcriptions` endpoint (Groq, a local faster-whisper server...).
    Openai,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SttConfig {
    pub kind: SttKind,
    /// whisper-server: http://127.0.0.1:8178 ; openai: base URL like https://api.groq.com/openai/v1
    pub url: String,
    /// Model name for the openai kind (e.g. "whisper-large-v3-turbo").
    pub model: String,
    /// Environment variable holding the API key (openai kind). Empty = no auth.
    pub api_key_env: String,
    /// Language code ("en", "lv") or empty for auto-detect.
    pub language: String,
    /// Transcripts equal to one of these (case-insensitive) are treated as noise.
    /// Whisper likes to hallucinate them on silence.
    pub ignore_phrases: Vec<String>,
}

impl Default for SttConfig {
    fn default() -> Self {
        Self {
            kind: SttKind::WhisperServer,
            url: "http://127.0.0.1:8178".into(),
            model: "whisper-1".into(),
            api_key_env: String::new(),
            language: "en".into(),
            ignore_phrases: [
                "you",
                "thank you",
                "thank you.",
                "thanks for watching!",
                "thanks for watching.",
                "bye.",
                ".",
            ]
            .into_iter()
            .map(String::from)
            .collect(),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum BrainKind {
    /// Repeats what it heard. For testing the audio path.
    Echo,
    /// OpenAI-compatible chat completions with streaming (Ollama, LM Studio, Groq, OpenRouter...).
    Openai,
    /// Codex CLI in headless mode (`codex exec --json`). Slow but has all your tools.
    Codex,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct BrainConfig {
    pub kind: BrainKind,
    /// Who the avatar is and how it should talk. `{name}` is replaced with `conversation.name`.
    pub persona: String,
    /// openai kind
    pub url: String,
    pub model: String,
    pub api_key_env: String,
    pub temperature: f32,
    /// codex kind: program to run.
    pub codex_command: String,
    /// codex kind: extra args put right after `exec`, e.g. ["-m", "gpt-5.1-codex-mini", "-c", "model_reasoning_effort=\"low\""].
    pub codex_args: Vec<String>,
    /// codex kind: working directory (Codex picks up AGENTS.md from there).
    pub codex_workdir: String,
}

impl Default for BrainConfig {
    fn default() -> Self {
        Self {
            kind: BrainKind::Echo,
            persona: DEFAULT_PERSONA.into(),
            url: "http://127.0.0.1:11434/v1".into(),
            model: "qwen3:4b".into(),
            api_key_env: String::new(),
            temperature: 0.6,
            codex_command: "codex".into(),
            codex_args: vec![],
            codex_workdir: String::new(),
        }
    }
}

pub const DEFAULT_PERSONA: &str = "You are {name}, taking part in a live voice call. \
You hear a transcript of what other people say; it may contain recognition mistakes. \
Answer as {name} would, in first person, in plain spoken English: one to three short sentences, \
no lists, no markdown, no emojis. If you don't know something, say so briefly. \
If the latest line is not meant for you or needs no answer, reply with exactly SKIP.";

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum TtsKind {
    /// ElevenLabs streaming WebSocket.
    Elevenlabs,
    /// Any program that reads text on stdin and writes raw 16-bit mono PCM to stdout (Piper: `--output-raw`).
    Command,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct TtsConfig {
    pub kind: TtsKind,
    // ElevenLabs
    pub voice_id: String,
    pub model: String,
    pub api_key_env: String,
    pub stability: f32,
    pub similarity_boost: f32,
    pub speed: f32,
    // Command
    pub command: String,
    pub args: Vec<String>,
    /// Sample rate of the PCM the command prints.
    pub sample_rate: u32,
}

impl Default for TtsConfig {
    fn default() -> Self {
        Self {
            kind: TtsKind::Elevenlabs,
            voice_id: String::new(),
            model: "eleven_flash_v2_5".into(),
            api_key_env: "ELEVENLABS_API_KEY".into(),
            stability: 0.5,
            similarity_boost: 0.8,
            speed: 1.0,
            command: "piper".into(),
            args: vec![
                "--model".into(),
                "en_US-lessac-medium.onnx".into(),
                "--output-raw".into(),
            ],
            sample_rate: 22_050,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AvatarConfig {
    pub enabled: bool,
    /// Photo of your face, front-facing, mouth closed. Empty = built-in cartoon face.
    pub image: String,
    /// Window size. The photo is scaled to fit.
    pub width: u32,
    pub height: u32,
    /// Mouth corners line, in the photo's own pixel coordinates (before scaling).
    pub mouth_x: u32,
    pub mouth_y: u32,
    pub mouth_width: u32,
    /// Bottom of the chin, photo pixel coordinates.
    pub chin_y: u32,
    /// Width of the part that moves with the jaw, photo pixels. 0 = 2.2 x mouth width.
    pub jaw_width: u32,
    /// How far the jaw drops at full volume, photo pixels.
    pub max_open: u32,
    /// Background colour as 0xRRGGBB (shows around the photo, handy for chroma key in OBS).
    pub background: u32,
}

impl Default for AvatarConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            image: String::new(),
            width: 640,
            height: 480,
            mouth_x: 0,
            mouth_y: 0,
            mouth_width: 0,
            chin_y: 0,
            jaw_width: 0,
            max_open: 0,
            background: 0x202020,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ConversationConfig {
    /// Your name, used in the persona.
    pub name: String,
    /// Only answer when one of these words was heard since the last answer (case-insensitive).
    /// Empty = consider answering every line (the brain can still say SKIP).
    pub trigger_words: Vec<String>,
    /// Stop talking when someone else starts talking (loopback mode only).
    pub barge_in: bool,
    /// How many recent lines the brain sees.
    pub history_lines: usize,
}

impl Default for ConversationConfig {
    fn default() -> Self {
        Self {
            name: "Karlis".into(),
            trigger_words: vec![],
            barge_in: true,
            history_lines: 30,
        }
    }
}

pub const EXAMPLE_CONFIG: &str = include_str!("../config.example.toml");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn example_config_parses() {
        let c: Config = toml::from_str(EXAMPLE_CONFIG).unwrap();
        assert_eq!(c.input.source, InputSource::Loopback);
        assert_eq!(c.tts.kind, TtsKind::Elevenlabs);
    }

    #[test]
    fn empty_config_gives_defaults() {
        let c: Config = toml::from_str("").unwrap();
        assert_eq!(c.vad.end_silence_ms, 700);
        assert_eq!(c.brain.kind, BrainKind::Echo);
    }
}
