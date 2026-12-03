//! The "brain": turns what was heard into what to say. Streams text pieces as they arrive
//! so speech can start before the whole answer is ready.

use crate::config::{BrainConfig, BrainKind};
use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::process::Stdio;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::mpsc::UnboundedSender;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Speaker {
    /// Someone else in the call.
    Them,
    /// The avatar.
    Me,
}

#[derive(Debug, Clone)]
pub struct Line {
    pub speaker: Speaker,
    pub text: String,
}

pub struct Brain {
    cfg: BrainConfig,
    persona: String,
    http: reqwest::Client,
    key: Option<String>,
    /// Codex session to resume, so it keeps its own memory of the call.
    codex_thread: Option<String>,
}

impl Brain {
    pub fn new(cfg: BrainConfig, name: &str) -> Self {
        let key = (!cfg.api_key_env.is_empty())
            .then(|| std::env::var(&cfg.api_key_env).ok())
            .flatten();
        let persona = cfg.persona.replace("{name}", name);
        Self {
            cfg,
            persona,
            http: reqwest::Client::new(),
            key,
            codex_thread: None,
        }
    }

    /// Produce a reply. `history` is the recent conversation, ending with the new lines that
    /// need an answer (`new_count` of them). Text pieces go to `tx`; the full text is returned.
    pub async fn reply(
        &mut self,
        history: &[Line],
        new_count: usize,
        tx: &UnboundedSender<String>,
    ) -> Result<String> {
        match self.cfg.kind {
            BrainKind::Echo => {
                let heard: Vec<&str> = history
                    .iter()
                    .rev()
                    .take(new_count)
                    .rev()
                    .map(|l| l.text.as_str())
                    .collect();
                let text = format!("I heard: {}", heard.join(" "));
                let _ = tx.send(text.clone());
                Ok(text)
            }
            BrainKind::Openai => self.openai(history, tx).await,
            BrainKind::Codex => self.codex(history, new_count, tx).await,
        }
    }

    pub fn openai_messages(&self, history: &[Line]) -> Vec<Value> {
        let mut msgs = vec![json!({"role": "system", "content": self.persona})];
        for line in history {
            let role = if line.speaker == Speaker::Me {
                "assistant"
            } else {
                "user"
            };
            match msgs.last_mut() {
                Some(last) if last["role"] == role => {
                    let merged =
                        format!("{}\n{}", last["content"].as_str().unwrap_or(""), line.text);
                    last["content"] = Value::String(merged);
                }
                _ => msgs.push(json!({"role": role, "content": line.text})),
            }
        }
        msgs
    }

    async fn openai(&self, history: &[Line], tx: &UnboundedSender<String>) -> Result<String> {
        let body = json!({
            "model": self.cfg.model,
            "messages": self.openai_messages(history),
            "stream": true,
            "temperature": self.cfg.temperature,
        });
        let mut req = self
            .http
            .post(format!(
                "{}/chat/completions",
                self.cfg.url.trim_end_matches('/')
            ))
            .json(&body);
        if let Some(k) = &self.key {
            req = req.bearer_auth(k);
        }
        let resp = req.send().await.context("brain request")?;
        if !resp.status().is_success() {
            let status = resp.status();
            bail!(
                "brain returned {status}: {}",
                resp.text().await.unwrap_or_default()
            );
        }
        let mut stream = resp.bytes_stream();
        let mut buf = String::new();
        let mut full = String::new();
        let mut think = ThinkFilter::default();
        while let Some(chunk) = stream.next().await {
            buf.push_str(&String::from_utf8_lossy(&chunk?));
            while let Some(nl) = buf.find('\n') {
                let line: String = buf.drain(..=nl).collect();
                let Some(data) = line.trim().strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data == "[DONE]" {
                    return Ok(full);
                }
                let Ok(v) = serde_json::from_str::<Value>(data) else {
                    continue;
                };
                if let Some(delta) = v["choices"][0]["delta"]["content"].as_str() {
                    let visible = think.push(delta);
                    if !visible.is_empty() {
                        full.push_str(&visible);
                        let _ = tx.send(visible);
                    }
                }
            }
        }
        Ok(full)
    }

    pub fn codex_prompt(&self, history: &[Line], new_count: usize, resuming: bool) -> String {
        let fmt = |l: &Line| match l.speaker {
            Speaker::Them => format!("THEM: {}", l.text),
            Speaker::Me => format!("YOU: {}", l.text),
        };
        let split = history.len().saturating_sub(new_count);
        let mut p = String::new();
        if !resuming {
            p.push_str(&self.persona);
            p.push_str(
                "\n\nYour reply is spoken aloud right away, so keep it short. You may use your tools \
                 to look things up when a question needs real information, but be quick.\n",
            );
            if split > 0 {
                p.push_str("\nConversation so far:\n");
                for l in &history[..split] {
                    p.push_str(&fmt(l));
                    p.push('\n');
                }
            }
        }
        p.push_str("\nNew lines:\n");
        for l in &history[split..] {
            p.push_str(&fmt(l));
            p.push('\n');
        }
        p.push_str("\nReply with only what you say out loud, or SKIP.");
        p
    }

    async fn codex(
        &mut self,
        history: &[Line],
        new_count: usize,
        tx: &UnboundedSender<String>,
    ) -> Result<String> {
        let resuming = self.codex_thread.is_some();
        let prompt = self.codex_prompt(history, new_count, resuming);
        let mut args: Vec<String> = vec![
            "exec".into(),
            "--json".into(),
            "--skip-git-repo-check".into(),
        ];
        args.extend(self.cfg.codex_args.iter().cloned());
        if let Some(id) = &self.codex_thread {
            args.push("resume".into());
            args.push(id.clone());
        }
        args.push("-".into());

        let mut cmd = tokio::process::Command::new(resolve_program(&self.cfg.codex_command));
        cmd.args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        if !self.cfg.codex_workdir.is_empty() {
            cmd.current_dir(&self.cfg.codex_workdir);
        }
        let mut child = cmd
            .spawn()
            .with_context(|| format!("starting {}", self.cfg.codex_command))?;
        let mut stdin = child.stdin.take().expect("piped stdin");
        stdin.write_all(prompt.as_bytes()).await?;
        drop(stdin);

        let mut lines = BufReader::new(child.stdout.take().expect("piped stdout")).lines();
        let mut full = String::new();
        while let Some(line) = lines.next_line().await? {
            match parse_codex_event(&line) {
                Some(CodexEvent::Thread(id)) => self.codex_thread = Some(id),
                Some(CodexEvent::Message(text)) => {
                    if !full.is_empty() {
                        full.push(' ');
                        let _ = tx.send(" ".into());
                    }
                    full.push_str(&text);
                    let _ = tx.send(text);
                }
                Some(CodexEvent::Failed(err)) => bail!("codex failed: {err}"),
                None => {}
            }
        }
        let status = child.wait().await?;
        if !status.success() && full.is_empty() {
            // A broken resume would fail forever; start a fresh session next time.
            self.codex_thread = None;
            bail!("codex exited with {status}");
        }
        Ok(full)
    }
}

#[derive(Debug, PartialEq)]
enum CodexEvent {
    Thread(String),
    Message(String),
    Failed(String),
}

fn parse_codex_event(line: &str) -> Option<CodexEvent> {
    let v: Value = serde_json::from_str(line).ok()?;
    match v["type"].as_str()? {
        "thread.started" => {
            let id = v["thread_id"]
                .as_str()
                .or_else(|| v["thread"]["id"].as_str())?;
            Some(CodexEvent::Thread(id.to_string()))
        }
        "item.completed" if v["item"]["type"] == "agent_message" => {
            Some(CodexEvent::Message(v["item"]["text"].as_str()?.to_string()))
        }
        "turn.failed" | "error" => Some(CodexEvent::Failed(
            v["error"]["message"]
                .as_str()
                .or(v["message"].as_str())
                .unwrap_or("unknown")
                .to_string(),
        )),
        _ => None,
    }
}

/// Drops `<think>...</think>` blocks that reasoning models (Qwen3, DeepSeek) stream.
#[derive(Default)]
struct ThinkFilter {
    inside: bool,
    pending: String,
}

impl ThinkFilter {
    fn push(&mut self, delta: &str) -> String {
        self.pending.push_str(delta);
        let mut out = String::new();
        loop {
            let tag = if self.inside { "</think>" } else { "<think>" };
            if let Some(pos) = self.pending.find(tag) {
                if !self.inside {
                    out.push_str(&self.pending[..pos]);
                }
                self.pending.drain(..pos + tag.len());
                self.inside = !self.inside;
                continue;
            }
            // Keep a possible partial tag at the end for the next piece.
            let keep = (1..tag.len())
                .rev()
                .find(|&n| self.pending.ends_with(&tag[..n]))
                .unwrap_or(0);
            let cut = self.pending.len() - keep;
            if !self.inside {
                out.push_str(&self.pending[..cut]);
            }
            self.pending.drain(..cut);
            return out;
        }
    }
}

/// On Windows, npm-installed tools are `.cmd` files that `Command` won't find by bare name.
pub fn resolve_program(name: &str) -> PathBuf {
    let p = PathBuf::from(name);
    if !cfg!(windows) || p.extension().is_some() || p.components().count() > 1 {
        return p;
    }
    let path = std::env::var_os("PATH").unwrap_or_default();
    for dir in std::env::split_paths(&path) {
        for ext in ["exe", "cmd", "bat"] {
            let candidate = dir.join(format!("{name}.{ext}"));
            if candidate.is_file() {
                return candidate;
            }
        }
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::BrainConfig;

    fn lines() -> Vec<Line> {
        vec![
            Line {
                speaker: Speaker::Them,
                text: "Hi all".into(),
            },
            Line {
                speaker: Speaker::Them,
                text: "Karlis, are you there?".into(),
            },
            Line {
                speaker: Speaker::Me,
                text: "Yes, I'm here.".into(),
            },
            Line {
                speaker: Speaker::Them,
                text: "What's the release date?".into(),
            },
        ]
    }

    #[test]
    fn codex_events() {
        assert_eq!(
            parse_codex_event(r#"{"type":"thread.started","thread_id":"abc"}"#),
            Some(CodexEvent::Thread("abc".into()))
        );
        assert_eq!(
            parse_codex_event(
                r#"{"type":"item.completed","item":{"id":"item_3","type":"agent_message","text":"Friday."}}"#
            ),
            Some(CodexEvent::Message("Friday.".into()))
        );
        assert_eq!(
            parse_codex_event(
                r#"{"type":"item.completed","item":{"type":"command_execution","command":"ls"}}"#
            ),
            None
        );
        assert_eq!(parse_codex_event("not json"), None);
    }

    #[test]
    fn codex_prompt_has_history_only_first_time() {
        let b = Brain::new(BrainConfig::default(), "Karlis");
        let first = b.codex_prompt(&lines(), 1, false);
        assert!(first.contains("You are Karlis"));
        assert!(first.contains("THEM: Hi all"));
        assert!(first.contains("New lines:\nTHEM: What's the release date?"));
        let again = b.codex_prompt(&lines(), 1, true);
        assert!(!again.contains("Hi all"));
        assert!(again.contains("What's the release date?"));
    }

    #[test]
    fn openai_messages_merge_consecutive_lines() {
        let b = Brain::new(BrainConfig::default(), "Karlis");
        let m = b.openai_messages(&lines());
        assert_eq!(m.len(), 4);
        assert_eq!(m[1]["content"], "Hi all\nKarlis, are you there?");
        assert_eq!(m[2]["role"], "assistant");
    }

    #[test]
    fn think_blocks_are_removed_across_pieces() {
        let mut f = ThinkFilter::default();
        let mut out = String::new();
        for p in [
            "<thi",
            "nk>hmm, let me",
            " think</th",
            "ink>Sure",
            ", Friday.",
        ] {
            out.push_str(&f.push(p));
        }
        assert_eq!(out, "Sure, Friday.");
    }

    #[tokio::test]
    async fn echo_brain() {
        let mut b = Brain::new(BrainConfig::default(), "Karlis");
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let text = b.reply(&lines(), 1, &tx).await.unwrap();
        assert_eq!(text, "I heard: What's the release date?");
        assert_eq!(rx.recv().await.unwrap(), text);
    }
}
