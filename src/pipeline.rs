//! Parallel transcription pipeline.
//!
//! Audio chunks from the VAD are numbered and handed to a pool of worker threads, each with
//! its own Whisper model, so several chunks are transcribed at the same time. Workers also
//! split a chunk wherever the voice changes (several people in one chunk) and compute
//! voiceprints. The main thread receives results, puts them back in order, assigns speakers
//! (which must happen in order, because speaker clusters evolve), prints and saves.

use crate::models::{ModelFiles, ModelSpec};
use crate::session::{Profiles, Segment, Session, Store, fmt_ts, sanitize};
use crate::speaker::{FeatureExtractor, MatchParams, VoicePrint, change_points, score, window_prints};
use crate::vad::Utterance;
use crate::whisper::{self, Transcriber};
use anyhow::{Result, anyhow};
use chrono::Local;
use std::collections::BTreeMap;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

const SR: usize = 16_000;
/// Pieces shorter than this after a speaker-change split are not split off.
const MIN_PIECE: usize = SR;
/// Pitch difference (natural log, ~0.45 = 8 semitones) that signals a second voice.
const OVERLAP_PITCH_JUMP: f32 = 0.45;
pub use crate::session::ANOTHER_VOICE;

pub struct Job {
    pub seq: u64,
    pub utt: Utterance,
    /// Text that helps the model (e.g. the current lecture slide): names, terms, spelling.
    pub context: Option<String>,
}

pub struct Piece {
    /// Absolute 16 kHz sample index within the current run.
    pub start: usize,
    pub len: usize,
    pub text: String,
    pub language: Option<String>,
    pub vp: Option<VoicePrint>,
    pub windows: Vec<VoicePrint>,
    /// Transcriber confidence for the chunk this came from, 0..1.
    pub confidence: f32,
}

pub struct Done {
    pub seq: u64,
    pub pieces: Result<Vec<Piece>>,
    pub audio_secs: f32,
    pub secs: f32,
    pub worker: usize,
}

pub struct Pool {
    jobs: Option<Sender<Job>>,
    pub results: Receiver<Done>,
    handles: Vec<JoinHandle<()>>,
    pub workers: usize,
}

/// Automatic worker count: one per 4 CPU cores (max 4), but big models get fewer copies so
/// the weights (held as f32 in memory, so up to twice the file size) stay well within RAM.
pub fn default_workers(spec: &ModelSpec) -> usize {
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let by_cpu = (cores / 4).clamp(1, 4);
    let model_mb = spec.files.iter().map(|f| f.size).sum::<u64>() / 1_000_000;
    let by_size = match model_mb {
        0..=1000 => 4,
        1001..=2000 => 2,
        _ => 1,
    };
    by_cpu.min(by_size)
}

impl Pool {
    pub fn start(
        workers: usize,
        spec: &'static ModelSpec,
        files: &ModelFiles,
        decode: crate::whisper::DecodeOptions,
        threshold: f32,
        fx: &FeatureExtractor,
    ) -> Result<Pool> {
        let workers = workers.max(1);
        let (jtx, jrx) = mpsc::channel::<Job>();
        let jrx = Arc::new(Mutex::new(jrx));
        let (rtx, rrx) = mpsc::channel::<Done>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<()>>();
        let mut handles = Vec::new();
        for w in 0..workers {
            let (jrx, rtx, ready_tx) = (jrx.clone(), rtx.clone(), ready_tx.clone());
            let (files, decode, fx) = (files.clone(), decode.clone(), fx.clone());
            handles.push(std::thread::spawn(move || {
                let mut tr = match Transcriber::load(spec, &files, &decode) {
                    Ok(t) => {
                        let _ = ready_tx.send(Ok(()));
                        t
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                drop(ready_tx);
                loop {
                    let job = jrx.lock().unwrap_or_else(|e| e.into_inner()).recv();
                    let Ok(job) = job else { break };
                    let t = Instant::now();
                    let pieces = process_chunk(&mut tr, &fx, &job.utt, threshold, job.context.as_deref());
                    let done = Done {
                        seq: job.seq,
                        pieces,
                        audio_secs: job.utt.samples.len() as f32 / SR as f32,
                        secs: t.elapsed().as_secs_f32(),
                        worker: w,
                    };
                    if rtx.send(done).is_err() {
                        break;
                    }
                }
            }));
        }
        drop(ready_tx);
        for _ in 0..workers {
            ready_rx.recv().map_err(|_| anyhow!("a transcription worker crashed while loading"))??;
        }
        Ok(Pool { jobs: Some(jtx), results: rrx, handles, workers })
    }

    /// A sender for submitting jobs (e.g. from the audio thread).
    pub fn sender(&self) -> Sender<Job> {
        self.jobs.as_ref().expect("pool input closed").clone()
    }

    pub fn submit(&self, job: Job) {
        if let Some(j) = &self.jobs {
            let _ = j.send(job);
        }
    }

    /// Drop the pool's own sender; workers stop once every other sender is gone too.
    pub fn close_input(&mut self) {
        self.jobs = None;
    }

    pub fn join(self) {
        drop(self.results);
        for h in self.handles {
            let _ = h.join();
        }
    }
}

/// Split one chunk at speaker changes, then transcribe each piece.
fn process_chunk(tr: &mut Transcriber, fx: &FeatureExtractor, u: &Utterance, threshold: f32, context: Option<&str>) -> Result<Vec<Piece>> {
    let len = u.samples.len();
    let mut bounds = vec![0];
    for c in change_points(fx, &u.samples, threshold) {
        let last = *bounds.last().unwrap_or(&0);
        if c > last && c - last >= MIN_PIECE && len.saturating_sub(c) >= MIN_PIECE {
            bounds.push(c);
        }
    }
    bounds.push(len);
    let mut pieces = Vec::new();
    if bounds.len() == 2 && std::env::var_os("VOXLOG_FORCE_TIMED").is_none() {
        // one speaker: plain transcription
        let t = tr.transcribe_timed(&u.samples, false, context)?;
        if !whisper::is_hallucination(&t) {
            pieces.push(Piece {
                start: u.start,
                len,
                text: sanitize(&t.text),
                language: t.language.clone(),
                confidence: whisper::confidence(&t),
                vp: fx.voiceprint(&u.samples),
                windows: window_prints(fx, &u.samples),
            });
        }
        return Ok(pieces);
    }
    // Several speakers: transcribe the chunk ONCE with timestamps (each Whisper call costs a
    // full 30 s pass, so per-piece calls made busy conversations fall behind live), then give
    // each timed phrase to the piece it overlaps most.
    let t = tr.transcribe_timed(&u.samples, true, context)?;
    crate::log::debug(format!(
        "  timed: ns {:.2} lp {:.2} {:?} {:?}",
        t.no_speech_prob,
        t.avg_logprob,
        t.text,
        t.segments.iter().map(|s| (s.start, s.end)).collect::<Vec<_>>()
    ));
    if whisper::is_hallucination(&t) {
        return Ok(pieces);
    }
    let segs = if t.segments.is_empty() {
        vec![whisper::TimedText { start: 0.0, end: len as f32 / 16_000.0, text: t.text.clone() }]
    } else {
        t.segments.clone()
    };
    let spans: Vec<(f32, f32)> = bounds.windows(2).map(|w| (w[0] as f32 / 16_000.0, w[1] as f32 / 16_000.0)).collect();
    let texts = whisper::distribute(&spans, &segs);
    for (w, text) in bounds.windows(2).zip(texts) {
        if text.is_empty() {
            continue;
        }
        let pcm = &u.samples[w[0]..w[1]];
        pieces.push(Piece {
            start: u.start + w[0],
            len: pcm.len(),
            text: sanitize(&text.join(" ")),
            language: t.language.clone(),
            confidence: whisper::confidence(&t),
            vp: fx.voiceprint(pcm),
            windows: window_prints(fx, pcm),
        });
    }
    Ok(pieces)
}

/// The windows of a piece without its first/last window (which may straddle a turn change).
/// Safe for any number of windows, including none (pieces shorter than one window).
fn edge_trimmed(w: &[VoicePrint], skip_first: bool, skip_last: bool) -> &[VoicePrint] {
    let lo = (skip_first as usize).min(w.len());
    let hi = w.len().saturating_sub(skip_last as usize).max(lo);
    &w[lo..hi]
}

/// Main-thread side: ordering, speaker assignment, printing and saving.
pub struct Engine {
    pub session: Session,
    pub store: Store,
    profiles: Profiles,
    params: MatchParams,
    offset_ms: u64,
    pending: BTreeMap<u64, Done>,
    next: u64,
    /// TUI mode: don't print; messages are collected in `messages` instead.
    pub quiet: bool,
    pub messages: Vec<String>,
}

impl Engine {
    pub fn new(store: Store, session: Session, params: MatchParams) -> Result<Self> {
        let profiles = store.load_profiles()?;
        store.save(&session)?;
        Ok(Self { offset_ms: session.total_audio_ms, session, store, profiles, params, pending: BTreeMap::new(), next: 0, quiet: false, messages: vec![] })
    }

    pub fn report(&mut self, msg: String) {
        if self.quiet {
            self.messages.push(msg);
        } else {
            eprintln!("{msg}");
        }
    }

    /// Start a new recording run in this session (e.g. pressing Record again in the GUI).
    pub fn begin_run(&mut self, source: String) {
        self.offset_ms = self.session.total_audio_ms;
        self.next = 0;
        self.pending.clear();
        self.session.runs.push(crate::session::Run { started_at: Local::now(), ended_at: None, source, offset_ms: self.offset_ms });
    }

    /// Where this run started on the session timeline.
    pub fn offset_ms(&self) -> u64 {
        self.offset_ms
    }

    /// Chunks handed to the transcriber so far.
    pub fn processed(&self) -> u64 {
        self.next
    }

    pub fn save(&mut self) -> Result<()> {
        self.session.updated_at = Local::now();
        self.store.save(&self.session)
    }

    pub fn queued(&self) -> usize {
        self.pending.len()
    }

    /// Accept a (possibly out-of-order) result; handle every result that is now in order.
    pub fn on_result(&mut self, d: Done) -> Result<()> {
        self.pending.insert(d.seq, d);
        while let Some(d) = self.pending.remove(&self.next) {
            self.next += 1;
            crate::log::debug(format!(
                "  (chunk {} : {:.1}s audio in {:.1}s on worker {})",
                d.seq, d.audio_secs, d.secs, d.worker
            ));
            match d.pieces {
                Ok(pieces) => self.add_chunk(pieces)?,
                Err(e) => self.report(format!("error transcribing chunk {}: {e:#}", d.seq)),
            }
        }
        Ok(())
    }

    fn add_chunk(&mut self, pieces: Vec<Piece>) -> Result<()> {
        // Reference prints from before this chunk, so a piece containing a second voice
        // can't distort the main speaker's reference pitch before we check it.
        let before: std::collections::HashMap<u32, VoicePrint> =
            self.session.speakers.iter().map(|s| (s.id, s.voiceprint.clone())).collect();
        // Assign speakers first, so overlap detection knows each piece's neighbours.
        let mut assigned = Vec::with_capacity(pieces.len());
        for p in &pieces {
            let dur_ms = (p.len * 1000 / SR) as u64;
            assigned.push(self.session.assign_speaker(p.vp.as_ref(), dur_ms, &self.profiles, &self.params));
        }
        // Consolidation may have merged speakers since an earlier piece was assigned.
        let ids: Vec<u32> = assigned.iter().map(|(id, _)| self.session.resolve_merged(*id)).collect();
        let first_prints: Vec<Option<VoicePrint>> = pieces.iter().map(|p| p.vp.clone()).collect();
        for (i, p) in pieces.into_iter().enumerate() {
            let spk = ids[i];
            // Edge windows may straddle a turn change only if the neighbour is someone else;
            // if the neighbour is the same person, the split was caused by a second voice.
            let skip_first = i > 0 && ids[i - 1] != spk;
            let skip_last = i + 1 < ids.len() && ids[i + 1] != spk;
            // Reference: the speaker's print before this chunk, or (for a speaker first heard
            // in this chunk) the first piece of theirs.
            let reference = before
                .get(&spk)
                .filter(|v| !v.is_empty())
                .cloned()
                .or_else(|| first_prints[ids.iter().position(|&x| x == spk)?].clone());
            let overlap = self.overlapping_speakers(spk, reference.as_ref(), edge_trimmed(&p.windows, skip_first, skip_last));
            let start_ms = self.offset_ms + (p.start * 1000 / SR) as u64;
            let dur_ms = (p.len * 1000 / SR) as u64;
            let seg = Segment {
                start_ms,
                end_ms: start_ms + dur_ms,
                speaker: spk,
                overlap,
                language: p.language.filter(|l| l != "en"),
                text: p.text,
                note: None,
                original: None,
                slide: None,
                recorded_at: Local::now(),
                voiceprint: p.vp,
                speaker_distance: assigned[i].1,
                confidence: Some(p.confidence),
            };
            if !self.quiet {
                let lang = seg.language.as_deref().map(|l| format!(" [{l}]")).unwrap_or_default();
                println!("{:>3.0}% [{}]{lang} {}: {}", p.confidence * 100.0, fmt_ts(start_ms, false), self.session.segment_label(&seg), seg.text);
            }
            self.session.segments.push(seg);
            self.session.total_audio_ms = self.session.total_audio_ms.max(start_ms + dur_ms);
        }
        self.session.updated_at = Local::now();
        self.store.save(&self.session)
    }

    /// Other known speakers whose voice is heard in part of this segment: a window that does
    /// not match the main speaker but does match someone else.
    fn overlapping_speakers(&self, main: u32, reference: Option<&VoicePrint>, windows: &[VoicePrint]) -> Vec<u32> {
        let Some(main_vp) = reference else { return vec![] };
        // Each window votes; one window alone isn't enough (echo, noise and pitch-tracker
        // slips in a lecture hall make single windows unreliable), unless the piece is so short
        // that it only has one or two windows.
        let mut votes: Vec<(u32, usize)> = Vec::new();
        let mut vote = |id: u32| match votes.iter_mut().find(|v| v.0 == id) {
            Some(v) => v.1 += 1,
            None => votes.push((id, 1)),
        };
        // Pitch cue: a window whose pitch is far from the main speaker's means a second voice
        // is talking over them (the stronger periodic voice wins the pitch tracker). A jump of
        // about one octave is the classic pitch-tracking error, not a different person.
        if let Some(main_f0) = main_vp.log_f0 {
            for w in windows {
                let Some(f0) = w.log_f0 else { continue };
                let d = (f0 - main_f0).abs();
                if d < OVERLAP_PITCH_JUMP || (d - std::f32::consts::LN_2).abs() < 0.12 {
                    continue;
                }
                let who = self
                    .session
                    .speakers
                    .iter()
                    .filter(|s| s.id != main)
                    .filter_map(|s| s.voiceprint.log_f0.map(|p| (s.id, (p - f0).abs())))
                    .filter(|&(_, d)| d < 0.3)
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(id, _)| id)
                    .unwrap_or(ANOTHER_VOICE);
                vote(who);
            }
        }
        for w in windows {
            if score(main_vp, w, self.params.threshold) <= 1.0 {
                continue;
            }
            let best = self
                .session
                .speakers
                .iter()
                .filter(|s| s.id != main && !s.voiceprint.is_empty())
                .map(|s| (s.id, score(&s.voiceprint, w, self.params.threshold)))
                .min_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((id, sc)) = best
                && sc <= 1.0
            {
                vote(id);
                if sc <= 0.75 {
                    vote(id); // a clear match to a known voice counts on its own
                }
            }
        }
        let needed = if windows.len() <= 2 { 1 } else { 2 };
        let mut out: Vec<u32> = votes.into_iter().filter(|&(_, n)| n >= needed).map(|(id, _)| id).collect();
        // a known speaker supersedes the generic "another voice"
        if out.len() > 1 {
            out.retain(|&id| id != ANOTHER_VOICE);
        }
        out
    }

    pub fn finish(&mut self, processed_samples: usize) -> Result<()> {
        let end = self.offset_ms + (processed_samples * 1000 / SR) as u64;
        self.session.total_audio_ms = self.session.total_audio_ms.max(end);
        if let Some(r) = self.session.runs.last_mut() {
            r.ended_at = Some(Local::now());
        }
        self.session.updated_at = Local::now();
        self.store.save(&self.session)?;
        let msg = format!(
            "saved session '{}' ({}): {} segments, {} speakers -> {}",
            self.session.title,
            self.session.id,
            self.session.segments.len(),
            self.session.speakers.len(),
            self.store.session_path(&self.session.id).display()
        );
        if self.quiet {
            self.messages.push(msg);
        } else {
            eprintln!("\n{msg}");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edge_trimming_never_panics() {
        let v = |n: usize| vec![VoicePrint::default(); n];
        // Regression: a short piece (no windows) after a speaker change used to crash the app.
        for n in 0..4 {
            for (a, b) in [(false, false), (true, false), (false, true), (true, true)] {
                let w = v(n);
                let t = edge_trimmed(&w, a, b);
                assert!(t.len() <= n);
            }
        }
        assert_eq!(edge_trimmed(&v(3), true, true).len(), 1);
        assert_eq!(edge_trimmed(&v(1), true, false).len(), 0);
    }
}
