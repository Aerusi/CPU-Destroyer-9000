# Usage

## Build

```
cargo build --release
```
The binary is `target/release/cpu-destroyer-9000.exe`.

Double-clicking `cpu-destroyer-9000.exe` shows a start screen: pick **Terminal view** (starts recording in the
console, same as `cpu-destroyer-9000 record`) or **Lecture window** (same as `cpu-destroyer-9000 gui`; drop a PDF on
it), with ↑↓ + Enter or `1` / `2`; Esc closes. The console window stays open at the end until you press Enter.
Dragging a PDF onto the exe skips the start screen and opens the lecture window with it.

## Commands

```
cpu-destroyer-9000 record -t "Team meeting"          # live transcription, q q / Ctrl+C to stop
cpu-destroyer-9000 record --resume last              # continue the latest session
cpu-destroyer-9000 record --device "USB" --max-speakers 3
cpu-destroyer-9000 record --no-audio                 # don't keep the recording (saved by default)
cpu-destroyer-9000 record --accent singapore         # Singapore English + per-chunk en/zh/ms/ta detection
cpu-destroyer-9000 record -m large-v3-turbo --language auto --languages en,hi   # auto-detect among languages
cpu-destroyer-9000 record -m large-v3-turbo --translate                         # output everything in English
cpu-destroyer-9000 record --prompt "Kubernetes, Priya, Raghav"                  # words/names to expect

cpu-destroyer-9000 transcribe lecture.m4a           # same pipeline on an audio file (wav, m4a, mp3, …)

cpu-destroyer-9000 sessions                          # list sessions
cpu-destroyer-9000 show last -f md -o notes.md       # export (txt | md | srt | json)
cpu-destroyer-9000 speakers last                     # who spoke, how long, pitch

cpu-destroyer-9000 rename-speaker last 2 Alice --save-profile   # name a speaker & remember their voice
cpu-destroyer-9000 merge-speakers last 3 Alice                  # fix a split speaker
cpu-destroyer-9000 recluster last --speakers 2                  # redo diarization with a fixed count
cpu-destroyer-9000 enroll Bob --seconds 15                      # enroll a voice from the microphone
cpu-destroyer-9000 profiles / cpu-destroyer-9000 forget-profile Bob

cpu-destroyer-9000 devices / cpu-destroyer-9000 models / cpu-destroyer-9000 download base.en
```

Example output:
```
[00:00:00] David: Good morning, everyone. Thanks for joining the weekly planning meeting.
[00:00:05] Zira: Thanks, David.
[00:00:07] Zira: I wanted to start with the budget for the new warehouse project.
```

## Options

- `--model`: `tiny.en`, `base.en` (default), `tiny`, `base`, `small`, `large-v3-turbo`, `large-v3-turbo-singlish`
- `--language de|auto` (multilingual models)
- `--speaker-threshold`: lower → more speakers distinguished; default 1.0
- `--silence-ms`: pause that ends an utterance
- `--max-chunk-ms`: longest stretch of continuous speech before it's transcribed
- `--workers N`: parallel model copies; each uses ~300 MB RAM for `base.en`; automatic mode uses 2 copies for
  large-v3-turbo and 1 for the Singlish model
- `--threads N`: CPU threads (default: half of them)

**Singapore English:** `--accent singapore` adds a vocabulary hint (lah, lor, leh, hor, makan, kopi, HDB, CPF, MRT…)
and, on multilingual models, detects English/Mandarin/Malay/Tamil per chunk (non-English lines are tagged, e.g. `[zh]`).
Without `--model` it picks the best downloaded of `large-v3-turbo-singlish` (fine-tuned on Singapore speech, 3.2 GB),
`large-v3-turbo`, `small`, else `base.en` (English only: Mandarin comes out romanised).

## Terminal view (TUI)

`cpu-destroyer-9000 record` in a terminal shows a live view (`--plain` for simple scrolling output).

| Key | Action |
|---|---|
| `↑`/`↓` (`k`/`j`), PageUp/PageDown, `g`/`G` | select |
| `e` / Enter | amend the line (the original is kept) |
| `u` | undo your edit (restore the transcribed text) |
| `d` `d` | delete the selected line (press `d` twice; any other key cancels) |
| `n` | note on the line |
| `a` | add a note at this moment |
| `x` / Delete | delete a note |
| `s` | name the speaker |
| `p` | pause / resume recording |
| `End` / Esc | follow live |
| `q` `q` | stop (again: exit once finished) |

**Pause:** while paused, microphone audio is dropped: it is not transcribed and not saved to the session's audio
file. Whatever was being said when you pressed `p` is transcribed straight away. The clock and transcript timestamps
skip the paused time, so they stay in step with the saved audio (and the clean-up pass).

**Confidence:** each line starts with how sure the transcriber was (its average word probability), e.g.
`87% [00:04:11]`: light green from 75%, light yellow from 50%, light red below that (worth a listen or an `e` fix). The clean-up pass
updates it when it rewrites a line. Lines from sessions recorded before this was added have no score.

**Delete:** removes the line from the session file (and its time from the speaker's total). There is no undo.

`cpu-destroyer-9000 edit last` opens a saved session in the same view.

## Lecture window (GUI)

```
cpu-destroyer-9000 gui --pdf "C:\Users\me\Downloads\ECON101_Lecture3.pdf"   # or drag a PDF onto the exe
cpu-destroyer-9000 gui --session last                                  # review / annotate a past lecture
```

- **⏺ Record / ⏹ Stop**; recording appends to the session (with audio, so it can be cleaned up afterwards).
- **Follow lecture**: every slide's text is read once (Windows' built-in text recognition), then the recent
  transcript is matched against all slides. It moves to the next few slides easily and needs much stronger, repeated
  evidence to jump far. Turning a slide yourself (←/→, PageUp/PageDown, the arrows or the page number) pauses following
  for 30 s. The current slide's words are also given to the transcriber as hints for names and jargon.
- **Annotate**: ✏ Pen (4 colours), 🖍 Highlight, ⌫ Erase on the slide; "Notes for slide N" below it. All saved in
  the session file.
- **Transcript**: each line is tagged with the slide that was showing; click "Slide N" to jump there. Double-click a
  line to amend it (the original is kept; right-click → Restore); right-click for a note on the line or to name the
  speaker; "Add a note at this moment" at the bottom.
- **Export notes (.md)**: transcript grouped by slide with your slide notes, written next to the session file.

The window is drawn with OpenGL (falling back to wgpu/DirectX if OpenGL can't start). If it ever crashes anyway, the
error goes to `crash.log` and a fresh window opens on the same session at once, with all lines and the slides kept;
a recording that was running stops, so press ⏺ Record to carry on.

The PDF is opened by Windows' own PDF engine (the one Edge uses) and only rasterised to pixels: nothing in it
(scripts, links, attachments) is ever run, and no third-party code parses it.

## Clean-up pass

When a recording stops (and its audio was saved), the app re-transcribes it in ~28 s windows with the preceding text
as context; lines you amended are never changed (and deleted lines stay deleted). Skip it with `--no-refine`, or run
it later, optionally with a bigger model: `cpu-destroyer-9000 refine last -m large-v3-turbo`.

## Data

Data lives in `%APPDATA%\voxlog` (the app's old name, kept so existing sessions and downloaded models still work;
override with `--data-dir` or `VOXLOG_HOME`): `sessions/<id>.json`, `sessions/<id>.wav` (unless `--no-audio`),
`profiles.json`, `models/`.

Every utterance is saved immediately to the session's JSON file (crash-safe). Set `VOXLOG_DEBUG=1` to see timing and
speaker match scores. If the app ever hits an internal error it prints it, writes the details to
`%APPDATA%\voxlog\crash.log`, keeps the window open and keeps everything transcribed so far.
