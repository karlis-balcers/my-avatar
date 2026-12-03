//! Speech to text. Both backends take a WAV over HTTP, so the heavy model runs in its own
//! process (whisper.cpp's `whisper-server` on your GPU) or in the cloud.

use crate::config::{SttConfig, SttKind};
use crate::dsp::{STT_RATE, wav_bytes};
use crate::text::{clean_transcript, fold};
use anyhow::{Context, Result, bail};
use reqwest::multipart::{Form, Part};
use serde::Deserialize;

pub struct Stt {
    cfg: SttConfig,
    http: reqwest::Client,
    key: Option<String>,
}

#[derive(Deserialize)]
struct TextResponse {
    text: String,
}

impl Stt {
    pub fn new(cfg: SttConfig) -> Self {
        let key = (!cfg.api_key_env.is_empty())
            .then(|| std::env::var(&cfg.api_key_env).ok())
            .flatten();
        Self {
            cfg,
            http: reqwest::Client::new(),
            key,
        }
    }

    /// Transcribe 16 kHz mono audio. Returns `None` for silence / known hallucinations.
    pub async fn transcribe(&self, audio: &[f32]) -> Result<Option<String>> {
        let wav = wav_bytes(audio, STT_RATE);
        let file = Part::bytes(wav)
            .file_name("audio.wav")
            .mime_str("audio/wav")?;
        let base = self.cfg.url.trim_end_matches('/');
        let mut form = Form::new().part("file", file).text("temperature", "0.0");
        if !self.cfg.language.is_empty() {
            form = form.text("language", self.cfg.language.clone());
        }
        let req = match self.cfg.kind {
            SttKind::WhisperServer => {
                form = form.text("response_format", "json");
                self.http.post(format!("{base}/inference"))
            }
            SttKind::Openai => {
                form = form
                    .text("model", self.cfg.model.clone())
                    .text("response_format", "json");
                let mut r = self.http.post(format!("{base}/audio/transcriptions"));
                if let Some(k) = &self.key {
                    r = r.bearer_auth(k);
                }
                r
            }
        };
        let resp = req
            .multipart(form)
            .send()
            .await
            .context("speech-to-text request")?;
        let status = resp.status();
        let body = resp.text().await?;
        if !status.is_success() {
            bail!("speech-to-text returned {status}: {body}");
        }
        let parsed: TextResponse =
            serde_json::from_str(&body).with_context(|| format!("unexpected STT reply: {body}"))?;
        Ok(self.filter(&parsed.text))
    }

    fn filter(&self, raw: &str) -> Option<String> {
        let text = clean_transcript(raw);
        let folded = fold(&text);
        let is_noise = text.chars().all(|c| !c.is_alphanumeric())
            || self
                .cfg
                .ignore_phrases
                .iter()
                .any(|p| fold(p.trim()) == folded);
        (!is_noise).then_some(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_hallucinations() {
        let stt = Stt::new(SttConfig::default());
        assert_eq!(stt.filter(" Thank you."), None);
        assert_eq!(stt.filter("[BLANK_AUDIO]"), None);
        assert_eq!(
            stt.filter(" Karlis, what's the status?").as_deref(),
            Some("Karlis, what's the status?")
        );
    }
}
