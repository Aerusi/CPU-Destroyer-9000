//! Second, cleaner pass over a finished session ("refine").
//!
//! Live transcription has to work on short chunks as they arrive, so words at chunk edges get
//! cut and the model never sees what was said before. Refine re-transcribes the saved audio in
//! windows of up to ~28 s, giving Whisper the preceding (already refined) text as context, and
//! hands each timed phrase back to the line it belongs to. Speakers and timing stay as they
//! were; lines you amended by hand are never changed.

use crate::audio;
use crate::models::{self, ModelFiles, ModelSpec};
use crate::pipeline::Engine;
use crate::session::{Session, sanitize};
use crate::whisper::{self, DecodeOptions, Transcriber};
use anyhow::{Result, bail};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, channel};

const WINDOW_MS: u64 = 28_000;
const MAX_GAP_MS: u64 = 8_000;

pub struct Config {
    spec: &'static ModelSpec,
    files: ModelFiles,
    decode: DecodeOptions,
    audio: PathBuf,
}

impl Config {
    /// Refine with the session's own model.
    pub fn new(engine: &Engine, decode: &DecodeOptions) -> Result<Self> {
        Self::with_model(engine, &engine.session.model.clone(), decode)
    }

    pub fn with_model(engine: &Engine, model: &str, decode: &DecodeOptions) -> Result<Self> {
        let spec = models::find(model)?;
        let files = models::ensure(&engine.store.root, spec)?;
        Ok(Self { spec, files, decode: decode.clone(), audio: engine.store.audio_path(&engine.session.id) })
    }

    pub fn model(&self) -> &'static str {
        self.spec.name
    }
}

#[derive(Clone)]
struct Line {
    start_ms: u64,
    end_ms: u64,
    text: String,
    edited: bool,
}

pub enum Msg {
    Progress { done: usize, total: usize },
    /// New text for segment `index` (only applied if that line is still unedited).
    Update { index: usize, start_ms: u64, text: String, confidence: f32 },
    Done(std::result::Result<usize, String>),
}

pub struct Handle {
    pub rx: Receiver<Msg>,
    cancel: Arc<AtomicBool>,
}

impl Handle {
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::SeqCst);
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        self.cancel();
    }
}

/// Run refine on a background thread.
pub fn spawn(cfg: Config, session: &Session) -> Handle {
    let lines: Vec<Line> = session
        .segments
        .iter()
        .map(|s| Line { start_ms: s.start_ms, end_ms: s.end_ms, text: s.text.clone(), edited: s.edited() })
        .collect();
    let total_ms = session.total_audio_ms;
    let (tx, rx) = channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let c = cancel.clone();
    std::thread::Builder::new()
        .name("refine".into())
        .spawn(move || {
            let tx2 = tx.clone();
            let r = work(cfg, lines, total_ms, &c, |m| {
                let _ = tx2.send(m);
            });
            let _ = tx.send(Msg::Done(r.map_err(|e| format!("{e:#}"))));
        })
        .expect("spawn refine thread");
    Handle { rx, cancel }
}

/// Apply an update to the session; false if the line changed meanwhile (e.g. you edited it).
pub fn apply(session: &mut Session, index: usize, start_ms: u64, text: String, confidence: f32) -> bool {
    // lines may have been deleted since the clean-up started: find the line by its start time
    let index = match session.segments.get(index) {
        Some(s) if s.start_ms == start_ms => index,
        _ => match session.segments.iter().position(|s| s.start_ms == start_ms) {
            Some(i) => i,
            None => return false,
        },
    };
    match session.segments.get_mut(index) {
        Some(s) if s.start_ms == start_ms && !s.edited() => {
            s.text = text;
            s.confidence = Some(confidence);
            true
        }
        _ => false,
    }
}

fn work(cfg: Config, lines: Vec<Line>, total_ms: u64, cancel: &AtomicBool, mut send: impl FnMut(Msg)) -> Result<usize> {
    if lines.is_empty() {
        return Ok(0);
    }
    if !cfg.audio.exists() {
        bail!("no saved audio for this session (it was recorded with --no-audio)");
    }
    let pcm = audio::read_wav_16k(&cfg.audio)?;
    let wav_ms = pcm.len() as u64 * 1000 / 16_000;
    if wav_ms + 2_000 < total_ms {
        bail!(
            "the saved audio ({}s) doesn't cover the whole session ({}s); part of it was recorded without audio",
            wav_ms / 1000,
            total_ms / 1000
        );
    }
    let mut tr = Transcriber::load(cfg.spec, &cfg.files, &cfg.decode)?;
    let n = lines.len();
    let mut changed = 0;
    let mut context = String::new();
    let mut i = 0;
    while i < n {
        if cancel.load(Ordering::SeqCst) {
            bail!("cancelled");
        }
        let ws = lines[i].start_ms.saturating_sub(200);
        let mut j = i;
        while j + 1 < n
            && lines[j + 1].end_ms + 200 <= ws + WINDOW_MS
            && lines[j + 1].start_ms.saturating_sub(lines[j].end_ms) < MAX_GAP_MS
        {
            j += 1;
        }
        let we = (lines[j].end_ms + 300).min(wav_ms).max(ws + 100);
        let (a, b) = ((ws * 16) as usize, ((we * 16) as usize).min(pcm.len()));
        let mut new_texts: Vec<Option<(String, f32)>> = vec![None; j - i + 1];
        if a < b {
            let t = tr.transcribe_timed(&pcm[a..b], true, Some(&context))?;
            if !whisper::is_hallucination(&t) {
                let window_conf = whisper::confidence(&t);
                let phrases = if t.segments.is_empty() {
                    vec![whisper::TimedText { start: 0.0, end: (b - a) as f32 / 16_000.0, text: t.text.clone() }]
                } else {
                    t.segments
                };
                let spans: Vec<(f32, f32)> = lines[i..=j]
                    .iter()
                    .map(|l| ((l.start_ms - ws) as f32 / 1000.0, (l.end_ms - ws) as f32 / 1000.0))
                    .collect();
                let texts = whisper::distribute(&spans, &phrases);
                // Trust the window only if every line got a plausible amount of text back;
                // otherwise timestamps and line boundaries disagree, so redo it line by line.
                let plausible = |old: &str, new: &[String]| {
                    let (o, n) = (old.split_whitespace().count(), new.iter().map(|t| t.split_whitespace().count()).sum::<usize>());
                    n > 0 && (o < 3 || (n * 2 >= o && n <= o * 2 + 2))
                };
                if lines[i..=j].iter().zip(&texts).all(|(l, t)| plausible(&l.text, t)) {
                    for (k, tx) in texts.into_iter().enumerate() {
                        new_texts[k] = Some((sanitize(&tx.join(" ")), window_conf));
                    }
                } else {
                    let mut ctx = context.clone();
                    for (k, l) in lines[i..=j].iter().enumerate() {
                        let (la, lb) = ((l.start_ms * 16) as usize, ((l.end_ms * 16) as usize).min(pcm.len()));
                        if la >= lb || l.edited {
                            continue;
                        }
                        let t = tr.transcribe_timed(&pcm[la..lb], false, Some(&ctx))?;
                        let nt = sanitize(&t.text);
                        if !whisper::is_hallucination(&t) && plausible(&l.text, std::slice::from_ref(&nt)) {
                            ctx.push(' ');
                            ctx.push_str(&nt);
                            new_texts[k] = Some((nt, whisper::confidence(&t)));
                        } else {
                            ctx.push(' ');
                            ctx.push_str(&l.text);
                        }
                    }
                }
            }
        }
        for (k, nt) in new_texts.into_iter().enumerate() {
            let line = &lines[i + k];
            let final_text = match nt {
                Some((t, confidence)) if !line.edited && !t.is_empty() && t != line.text => {
                    send(Msg::Update { index: i + k, start_ms: line.start_ms, text: t.clone(), confidence });
                    changed += 1;
                    t
                }
                _ => line.text.clone(),
            };
            context.push(' ');
            context.push_str(&final_text);
        }
        // keep roughly the last 60 words as context for the next window
        let words: Vec<&str> = context.split_whitespace().collect();
        context = words[words.len().saturating_sub(60)..].join(" ");
        i = j + 1;
        send(Msg::Progress { done: i, total: n });
    }
    Ok(changed)
}

/// Run refine in the console with a progress line, then save.
/// `skip`: set (e.g. by Ctrl+C) to stop early; what's done so far is kept.
pub fn run_console(engine: &mut Engine, cfg: Config, skip: Option<Arc<AtomicBool>>) -> Result<()> {
    let hint = if skip.is_some() { "; Ctrl+C to skip" } else { "" };
    eprintln!("\ncleaning up the transcript with context ({}){hint}...", cfg.model());
    let h = spawn(cfg, &engine.session);
    let mut changed = 0;
    loop {
        match h.rx.recv_timeout(std::time::Duration::from_millis(200)) {
            Ok(Msg::Progress { done, total }) => eprint!("\r  {done}/{total} lines"),
            Ok(Msg::Update { index, start_ms, text, confidence }) => {
                if apply(&mut engine.session, index, start_ms, text, confidence) {
                    changed += 1;
                }
            }
            Ok(Msg::Done(r)) => {
                eprintln!();
                if let Err(e) = r {
                    eprintln!("clean-up stopped: {e}");
                }
                break;
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if skip.as_ref().is_some_and(|s| s.load(Ordering::SeqCst)) {
                    h.cancel();
                }
            }
            Err(_) => break,
        }
    }
    engine.save()?;
    eprintln!("cleaned up {changed} line(s); see them with `cpu-destroyer-9000 show {}`", engine.session.id);
    Ok(())
}
