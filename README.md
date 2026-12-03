# my-avatar

A real-time AI stand-in for video calls. It listens to the meeting, works out an answer,
says it in your voice (or any voice), and shows a face whose mouth moves with the speech.

```
meeting audio ──► voice detection ──► speech-to-text ──► brain ──► text-to-speech ──► virtual mic
 (loopback)         (built in)        (whisper.cpp)     (LLM or     (ElevenLabs       (VB-Cable)
                                                         Codex)      or Piper)            │
                                                                                          ▼
                                                   avatar window ◄── mouth follows the voice
                                                   (OBS ► virtual camera)
```

Answers stream, so the avatar starts talking after the first sentence is ready instead of
waiting for the whole reply.

## Status

- Voice loop works end to end (tested with mocks: speech detection, transcription request,
  streamed replies from an OpenAI-compatible API and from Codex, sentence splitting, speech
  output, ordering of the conversation history).
- Face: built-in cartoon, or your photo with the jaw dropping in time with the voice.
- Not yet: talkinghead (natural face motion), filler phrases while Codex thinks.

## Setup on Windows

1. **Rust**: install from https://rustup.rs, then in this folder `cargo build --release`.
   The program is `target\release\my-avatar.exe`.
2. **Virtual cable**: install VB-Audio Virtual Cable (https://vb-audio.com/Cable/).
   The avatar speaks into "CABLE Input"; in Teams/Zoom/Meet choose **CABLE Output** as the microphone.
3. **Speech-to-text**: download a whisper.cpp Windows release with CUDA (the `whisper-cublas-…-bin-x64.zip`
   asset from https://github.com/ggml-org/whisper.cpp/releases) and a model, e.g. `ggml-base.en.bin`
   or `ggml-small.en.bin` from https://huggingface.co/ggerganov/whisper.cpp. Start it:
   `whisper-server -m ggml-base.en.bin --port 8178`. Both models fit easily in 6 GB.
   (Or use Groq's hosted whisper, see the `[stt]` comments in the config.)
4. **Voice**: put your ElevenLabs key in the `ELEVENLABS_API_KEY` environment variable and the
   voice id in the config. To clone your voice, use Instant Voice Cloning in ElevenLabs
   (a few minutes of clean recording); instant clones are also the fast kind.
   Free alternative: Piper (`kind = "command"`), runs on CPU.
5. **Config**: `my-avatar init`, then `my-avatar devices` and fill in the device names.
6. **Check each piece**:
   - `my-avatar say "Hello, can you hear me?"` – voice + routing.
   - `brain.kind = "echo"` and `my-avatar run` – it should repeat what it hears.
   - `my-avatar preview --open 1` – mouth position when using your photo.
7. **OBS**: add a *Window Capture* of the "my-avatar" window, then *Start Virtual Camera*,
   and pick "OBS Virtual Camera" as the camera in the meeting.

## Modes

- `input.source = "loopback"` (default): listens to what the PC plays, speaks into the virtual mic.
  If someone starts talking while the avatar talks, it stops (`barge_in`).
- `input.source = "mic"`: listens to a real mic and speaks through the speakers. It ignores the mic
  while it talks so it doesn't answer itself.

## Brains

- `openai`: any OpenAI-compatible chat API, streamed. Fastest option. Works with local Ollama
  (e.g. `qwen3:4b` fits next to whisper on a 6 GB card) or hosted ones (Groq, OpenRouter…).
- `codex`: runs `codex exec --json` and resumes the same Codex session for the whole call, so
  it remembers the conversation and can use your Codex tools and connectors. Expect several
  seconds per answer. Put facts about you in an `AGENTS.md` in `codex_workdir`.
- The brain answers `SKIP` when a line isn't meant for you; `trigger_words` makes it wait until
  your name comes up.

## Other commands

- `my-avatar simulate --input call.wav --output replies.wav` runs the whole pipeline on a recording.

## Development

The core has no audio/GUI dependencies: `cargo test --no-default-features` runs on any machine.
