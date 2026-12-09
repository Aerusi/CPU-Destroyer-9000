# How it works

## Speech-to-text

OpenAI Whisper running locally on the CPU via [candle](https://github.com/huggingface/candle) (pure Rust: no Python,
no cmake, nothing sent to the cloud).

- Speech is cut into chunks at pauses (or at most ~12 s of continuous talk) and several chunks are transcribed
  **in parallel** by a pool of Whisper workers (`--workers`, auto by default); results are printed in order as soon
  as they're ready.
- Speech detection measures loudness in the voice band (300–3400 Hz), so fans, air-con and room rumble don't hide
  quieter or distant speakers.
- Accents: for *transcribing* strong accents or non-native English, use a larger model: `--model small` or, best,
  `--model large-v3-turbo` (1.6 GB).
- Transcription runs on the CPU (GPU/CUDA support isn't built in).
- **Not YouTube**: Whisper learned largely from YouTube captions, so on its own it drifts into video-caption style
  and invents lines like "Thanks for watching!" or "Please subscribe" on silence. For English, a short
  conversational/lecture-style text is given to the model as its "previous text" so it continues in that style
  (your `--prompt` words are added after it), and YouTube outro phrases ("thanks for watching", "subscribe",
  "see you in the next video", "subtitles by …") are removed from the transcript.

## Speaker recognition

Each utterance gets a neural voiceprint from the WeSpeaker ResNet34 model (trained on VoxCeleb2: ~6000 speakers of
many nationalities and accents), run in pure Rust with tract. Utterances are clustered into `Speaker 1`, `Speaker 2`, …
— including similar-pitched voices and accented speakers — and you can enroll named voice profiles so people are
recognised by name in future sessions. The voiceprint describes the voice, not the accent or language.

- Multiple people: a chunk is split wherever the voice changes, so quick back-and-forth without pauses is attributed
  correctly. Overlapping speech is flagged, e.g. `Alice (+Bob)` or `Alice (+another voice)`.
- Speaker changes inside a chunk are found with ~1.5 s analysis windows.

## CPU use

Despite the name, the app uses half of your CPU threads by default (`--threads N` to change) and runs at
below-normal priority, so the computer stays responsive.

## Limitations

- Speaker recognition is calibrated to prefer splitting over merging: an occasional extra speaker can be fixed with
  `merge-speakers`, or tuned with `--speaker-threshold` (higher = fewer speakers). Enrolled profiles help most.
- Sessions recorded with older versions stored a different kind of voiceprint; resumed old sessions start new speaker
  clusters.
- Overlapping speech: Whisper transcribes the dominant voice; the words of someone talking *over* them are usually
  lost. The segment is flagged with the second speaker, but fully separating simultaneous voices would need a
  neural source-separation model.
- Lecture halls: a distant, moving lecturer can still be split into a few "speakers";
  `cpu-destroyer-9000 recluster last --speakers 3` or `merge-speakers` fixes that afterwards. Very short overlaps
  (under ~1.5 s) aren't flagged.
- Slide following needs slides with text (it reads the text from the slide images); picture-only slides are reached
  only via their neighbours.
- Very short interjections (< ~1 s) are not split off as separate speakers.
- `base.en` runs faster than real time on a modern CPU; `small` is more accurate but slower.
