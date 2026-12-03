//! Text to speech. Takes sentences as they come from the brain and pushes audio into the
//! player as soon as it arrives.

use crate::brain::resolve_program;
use crate::config::{TtsConfig, TtsKind};
use crate::dsp::i16_to_f32;
use crate::player::Player;
use anyhow::{Context, Result, bail};
use base64::Engine;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use std::process::Stdio;
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::mpsc::UnboundedReceiver;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;

/// ElevenLabs PCM output rate we ask for.
const ELEVEN_RATE: u32 = 24_000;

pub struct Tts {
    cfg: TtsConfig,
    key: Option<String>,
}

impl Tts {
    pub fn new(cfg: TtsConfig) -> Self {
        let key = std::env::var(&cfg.api_key_env)
            .ok()
            .filter(|k| !k.is_empty());
        Self { cfg, key }
    }

    pub fn check(&self) -> Result<()> {
        if self.cfg.kind == TtsKind::Elevenlabs {
            if self.key.is_none() {
                bail!(
                    "set the {} environment variable to your ElevenLabs API key",
                    self.cfg.api_key_env
                );
            }
            if self.cfg.voice_id.is_empty() {
                bail!("set tts.voice_id in the config (find it in ElevenLabs > Voices)");
            }
        }
        Ok(())
    }

    /// Speak every sentence that arrives on `sentences` until the channel closes.
    pub async fn speak(
        &self,
        sentences: UnboundedReceiver<String>,
        player: Arc<Player>,
    ) -> Result<()> {
        match self.cfg.kind {
            TtsKind::Elevenlabs => self.elevenlabs(sentences, player).await,
            TtsKind::Command => self.command(sentences, player).await,
        }
    }

    async fn elevenlabs(
        &self,
        mut sentences: UnboundedReceiver<String>,
        player: Arc<Player>,
    ) -> Result<()> {
        // Don't open a connection for replies that turn out to be empty.
        let Some(first) = sentences.recv().await else {
            return Ok(());
        };
        let url = format!(
            "wss://api.elevenlabs.io/v1/text-to-speech/{}/stream-input?model_id={}&output_format=pcm_{}&auto_mode=true&inactivity_timeout=60",
            self.cfg.voice_id, self.cfg.model, ELEVEN_RATE
        );
        let mut request = url.into_client_request()?;
        request
            .headers_mut()
            .insert("xi-api-key", self.key.clone().unwrap_or_default().parse()?);
        let (ws, _) = tokio_tungstenite::connect_async(request)
            .await
            .context("connecting to ElevenLabs")?;
        let (mut sink, mut stream) = ws.split();

        let init = json!({
            "text": " ",
            "voice_settings": {
                "stability": self.cfg.stability,
                "similarity_boost": self.cfg.similarity_boost,
                "speed": self.cfg.speed,
            },
        });
        sink.send(Message::Text(init.to_string())).await?;
        sink.send(Message::Text(
            json!({"text": format!("{first} ")}).to_string(),
        ))
        .await?;

        let writer = tokio::spawn(async move {
            while let Some(s) = sentences.recv().await {
                if sink
                    .send(Message::Text(json!({"text": format!("{s} ")}).to_string()))
                    .await
                    .is_err()
                {
                    return;
                }
            }
            // Empty text = "that's all", the server finishes and closes.
            let _ = sink
                .send(Message::Text(json!({"text": ""}).to_string()))
                .await;
        });

        let generation = player.generation();
        let mut samples = Vec::new();
        while let Some(msg) = stream.next().await {
            let text = match msg? {
                Message::Text(t) => t,
                Message::Close(_) => break,
                _ => continue,
            };
            let parsed = parse_eleven_message(&text)?;
            if player.generation() != generation {
                break; // interrupted
            }
            if let Some(audio) = parsed.audio {
                samples.clear();
                i16_to_f32(&audio, &mut samples);
                player.push(&samples, ELEVEN_RATE);
            }
            if parsed.is_final {
                break;
            }
        }
        writer.abort();
        Ok(())
    }

    async fn command(
        &self,
        mut sentences: UnboundedReceiver<String>,
        player: Arc<Player>,
    ) -> Result<()> {
        let program = resolve_program(&self.cfg.command);
        while let Some(sentence) = sentences.recv().await {
            let generation = player.generation();
            let mut child = tokio::process::Command::new(&program)
                .args(&self.cfg.args)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .kill_on_drop(true)
                .spawn()
                .with_context(|| format!("starting {}", self.cfg.command))?;
            let mut stdin = child.stdin.take().expect("piped");
            stdin.write_all(sentence.as_bytes()).await?;
            stdin.write_all(b"\n").await?;
            drop(stdin);
            let mut stdout = child.stdout.take().expect("piped");
            let mut buf = vec![0u8; 8192];
            let mut carry: Vec<u8> = Vec::new();
            let mut samples = Vec::new();
            loop {
                let n = stdout.read(&mut buf).await?;
                if n == 0 {
                    break;
                }
                if player.generation() != generation {
                    return Ok(());
                }
                carry.extend_from_slice(&buf[..n]);
                let whole = carry.len() / 2 * 2;
                samples.clear();
                i16_to_f32(&carry[..whole], &mut samples);
                carry.drain(..whole);
                player.push(&samples, self.cfg.sample_rate);
            }
            child.wait().await?;
        }
        Ok(())
    }
}

#[derive(Debug, Default)]
struct ElevenMessage {
    audio: Option<Vec<u8>>,
    is_final: bool,
}

fn parse_eleven_message(text: &str) -> Result<ElevenMessage> {
    let v: Value = serde_json::from_str(text).context("ElevenLabs message")?;
    if let Some(err) = v
        .get("error")
        .and_then(|e| e.as_str())
        .or(v["message"].as_str())
        && v.get("audio").is_none()
    {
        bail!("ElevenLabs: {err}");
    }
    let audio = match v["audio"].as_str() {
        Some(b64) if !b64.is_empty() => {
            Some(base64::engine::general_purpose::STANDARD.decode(b64)?)
        }
        _ => None,
    };
    let is_final = v["isFinal"]
        .as_bool()
        .or(v["is_final"].as_bool())
        .unwrap_or(false);
    Ok(ElevenMessage { audio, is_final })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_audio_and_final_in_both_spellings() {
        let m = parse_eleven_message(
            r#"{"audio":"AAD/fw==","isFinal":null,"normalizedAlignment":null}"#,
        )
        .unwrap();
        assert_eq!(m.audio.unwrap(), vec![0x00, 0x00, 0xff, 0x7f]);
        assert!(!m.is_final);
        let m = parse_eleven_message(r#"{"is_final":true}"#).unwrap();
        assert!(m.is_final && m.audio.is_none());
        let m = parse_eleven_message(r#"{"isFinal":true,"audio":null}"#).unwrap();
        assert!(m.is_final);
    }

    #[test]
    fn surfaces_errors() {
        let e = parse_eleven_message(
            r#"{"message":"Invalid API key","error":"auth_error","code":1008}"#,
        );
        assert!(e.is_err());
    }

    #[tokio::test]
    async fn command_backend_streams_pcm() {
        if cfg!(windows) {
            return;
        }
        // `head -c` emits 4000 bytes = 2000 zero samples whatever the input text is.
        let cfg = TtsConfig {
            kind: TtsKind::Command,
            command: "sh".into(),
            args: vec!["-c".into(), "cat >/dev/null; head -c 4000 /dev/zero".into()],
            sample_rate: 16_000,
            ..TtsConfig::default()
        };
        let tts = Tts::new(cfg);
        let player = Arc::new(Player::new(16_000, 1.0));
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        tx.send("hello there".into()).unwrap();
        tx.send("second one".into()).unwrap();
        drop(tx);
        tts.speak(rx, player.clone()).await.unwrap();
        assert_eq!(player.drain_all().len(), 4000);
    }
}
