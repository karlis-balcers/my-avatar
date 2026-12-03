//! Ties it together: utterances in, speech out.
//!
//! heard audio -> speech-to-text -> conversation history -> brain (streamed)
//!   -> sentences -> text-to-speech (streamed) -> player -> virtual mic / speakers

use crate::brain::{Brain, Line, Speaker};
use crate::config::Config;

use crate::dsp::VadEvent;
use crate::player::Player;
use crate::stt::Stt;
use crate::text::{SentenceSplitter, clean_for_speech, fold, is_skip};
use crate::tts::Tts;
use anyhow::Result;
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::Mutex;
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};
use tokio::task::JoinHandle;
use tracing::{info, warn};

pub struct Options {
    /// Stop talking when someone else starts.
    pub barge_in: bool,
}

pub async fn run(
    cfg: Config,
    opts: Options,
    mut events: UnboundedReceiver<VadEvent>,
    player: Arc<Player>,
) -> Result<()> {
    let stt = Stt::new(cfg.stt.clone());
    let tts = Arc::new(Tts::new(cfg.tts.clone()));
    tts.check()?;
    let brain = Arc::new(Mutex::new(Brain::new(
        cfg.brain.clone(),
        &cfg.conversation.name,
    )));
    let triggers: Vec<String> = cfg
        .conversation
        .trigger_words
        .iter()
        .map(|w| fold(w))
        .collect();

    let mut history = History::new(cfg.conversation.history_lines);
    // Where the current reply belongs in the history: right after the lines it answers,
    // even if people keep talking while it is being generated.
    let mut reply_pos = 0u64;
    let mut unanswered = 0usize;
    let mut triggered = false;
    let mut reply: Option<JoinHandle<Result<String>>> = None;
    let mut events_open = true;

    loop {
        // Start a reply if there's something to answer and we're free.
        if reply.is_none() && unanswered > 0 && (triggers.is_empty() || triggered) {
            let snapshot: Vec<Line> = history.lines.iter().cloned().collect();
            reply_pos = history.end();
            let new_count = unanswered;
            unanswered = 0;
            triggered = false;
            reply = Some(tokio::spawn(reply_task(
                brain.clone(),
                tts.clone(),
                player.clone(),
                snapshot,
                new_count,
            )));
        }
        if !events_open && reply.is_none() {
            return Ok(());
        }

        tokio::select! {
            ev = events.recv(), if events_open => match ev {
                None => events_open = false,
                Some(VadEvent::SpeechStart) => {
                    if opts.barge_in && player.is_playing() {
                        info!("someone started talking, stopping");
                        player.clear();
                        if let Some(r) = reply.take() {
                            r.abort();
                            history.insert_at(reply_pos, Speaker::Me, "(I was interrupted)".into());
                        }
                    }
                }
                Some(VadEvent::Utterance(audio)) => {
                    let t = Instant::now();
                    match stt.transcribe(&audio).await {
                        Ok(Some(text)) => {
                            info!("heard ({} ms): {text}", t.elapsed().as_millis());
                            let folded = fold(&text);
                            if triggers.iter().any(|w| folded.contains(w.as_str())) {
                                triggered = true;
                            }
                            history.insert_at(history.end(), Speaker::Them, text);
                            unanswered += 1;
                        }
                        Ok(None) => {}
                        Err(e) => warn!("speech-to-text failed: {e:#}"),
                    }
                }
            },
            done = async { reply.as_mut().unwrap().await }, if reply.is_some() => {
                reply = None;
                match done {
                    Ok(Ok(text)) if !text.trim().is_empty() && !is_skip(&text) => {
                        history.insert_at(reply_pos, Speaker::Me, clean_for_speech(&text));
                    }
                    Ok(Ok(_)) => info!("(nothing to say)"),
                    Ok(Err(e)) => warn!("reply failed: {e:#}"),
                    Err(e) if e.is_cancelled() => {}
                    Err(e) => warn!("reply task crashed: {e}"),
                }
            }
        }
    }
}

struct History {
    lines: VecDeque<Line>,
    max: usize,
    /// Lines dropped from the front so far, to keep positions stable.
    popped: u64,
}

impl History {
    fn new(max: usize) -> Self {
        Self {
            lines: VecDeque::new(),
            max: max.max(1),
            popped: 0,
        }
    }

    /// Position just after the last line.
    fn end(&self) -> u64 {
        self.popped + self.lines.len() as u64
    }

    fn insert_at(&mut self, pos: u64, speaker: Speaker, text: String) {
        let idx = (pos.saturating_sub(self.popped) as usize).min(self.lines.len());
        self.lines.insert(idx, Line { speaker, text });
        while self.lines.len() > self.max {
            self.lines.pop_front();
            self.popped += 1;
        }
    }
}

async fn reply_task(
    brain: Arc<Mutex<Brain>>,
    tts: Arc<Tts>,
    player: Arc<Player>,
    history: Vec<Line>,
    new_count: usize,
) -> Result<String> {
    let start = Instant::now();
    let (delta_tx, mut delta_rx) = unbounded_channel::<String>();
    let (sentence_tx, sentence_rx) = unbounded_channel::<String>();

    let think = async {
        let mut b = brain.lock().await;
        let r = b.reply(&history, new_count, &delta_tx).await;
        drop(delta_tx);
        r
    };
    let split = async {
        let mut splitter = SentenceSplitter::new();
        let mut first = true;
        let mut send = |s: String| {
            let s = clean_for_speech(&s);
            if s.is_empty() || is_skip(&s) {
                return;
            }
            if first {
                info!("first sentence after {} ms", start.elapsed().as_millis());
                first = false;
            }
            info!("saying: {s}");
            let _ = sentence_tx.send(s);
        };
        while let Some(d) = delta_rx.recv().await {
            for s in splitter.push(&d) {
                send(s);
            }
        }
        if let Some(s) = splitter.finish() {
            send(s);
        }
        drop(sentence_tx);
    };
    let speak = tts.speak(sentence_rx, player);
    let (text, (), spoken) = tokio::join!(think, split, speak);
    spoken?;
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reply_lands_after_the_lines_it_answers() {
        let mut h = History::new(3);
        h.insert_at(h.end(), Speaker::Them, "q1".into());
        let pos = h.end();
        h.insert_at(h.end(), Speaker::Them, "q2 while thinking".into());
        h.insert_at(h.end(), Speaker::Them, "q3".into());
        h.insert_at(pos, Speaker::Me, "a1".into());
        let texts: Vec<&str> = h.lines.iter().map(|l| l.text.as_str()).collect();
        // Capped at 3: q1 dropped, a1 kept before q2.
        assert_eq!(texts, vec!["a1", "q2 while thinking", "q3"]);
    }
}
