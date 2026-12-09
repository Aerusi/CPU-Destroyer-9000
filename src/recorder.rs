//! A live recording: microphone -> resampler -> speech detection -> transcription workers.
//! Shared by the plain console view, the TUI and the GUI.

use crate::audio;
use crate::pipeline::{Engine, Job, Pool};
use crate::vad::{Vad, VadConfig};
use anyhow::Result;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub struct Recorder {
    mic: Option<audio::Mic>,
    audio_thread: Option<JoinHandle<Result<usize>>>,
    pool: Option<Pool>,
    /// Latest input level (RMS, f32 bits) for a level meter.
    level: Arc<AtomicU32>,
    /// Chunks sent for transcription so far.
    submitted: Arc<AtomicU64>,
    /// Context for upcoming chunks (e.g. current slide text).
    context: Arc<std::sync::Mutex<Option<String>>>,
    pub mic_name: String,
    pub started: Instant,
    stopped_at: Option<Instant>,
    /// While set, microphone audio is dropped (not transcribed, not saved).
    paused: Arc<AtomicBool>,
    paused_since: Option<Instant>,
    paused_total: Duration,
    finished: bool,
}

pub enum Status {
    Recording,
    /// Microphone stopped; the remaining chunks are being transcribed.
    Finishing,
    /// Everything transcribed and the session saved.
    Done,
}

impl Recorder {
    pub fn start(
        engine: &mut Engine,
        mut pool: Pool,
        device: Option<&str>,
        audio_path: Option<PathBuf>,
        vcfg: VadConfig,
    ) -> Result<Self> {
        let (atx, arx) = mpsc::channel::<Vec<f32>>();
        let mic = audio::open_mic(device, atx)?;
        if let Some(r) = engine.session.runs.last_mut() {
            r.source = format!("microphone: {}", mic.name);
        }
        let rate = mic.sample_rate;
        let jobs = pool.sender();
        pool.close_input(); // the audio thread now owns the only job sender
        let level = Arc::new(AtomicU32::new(0));
        let submitted = Arc::new(AtomicU64::new(0));
        let context: Arc<std::sync::Mutex<Option<String>>> = Arc::default();
        let paused = Arc::new(AtomicBool::new(false));
        let (lv, sub, ctx, pz) = (level.clone(), submitted.clone(), context.clone(), paused.clone());
        let audio_thread = std::thread::Builder::new().name("audio".into()).spawn(move || -> Result<usize> {
            let mut rs = audio::Resampler::new(rate, audio::TARGET_RATE);
            let mut vad = Vad::new(vcfg);
            let mut wav = match &audio_path {
                Some(p) if p.exists() => Some(hound::WavWriter::append(p)?),
                Some(p) => Some(hound::WavWriter::create(p, audio::wav_spec())?),
                None => None,
            };
            let mut total = 0usize;
            let mut since_flush = 0usize;
            let mut seq = 0u64;
            // Flush: 0 = no, 1 = cut the current utterance (pause), 2 = end of stream.
            let mut handle = |x: Vec<f32>, vad: &mut Vad, flush: u8| -> Result<()> {
                total += x.len();
                if !x.is_empty() {
                    let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
                    lv.store(rms.to_bits(), Ordering::Relaxed);
                }
                if let Some(w) = wav.as_mut() {
                    for s in &x {
                        w.write_sample((s.clamp(-1.0, 1.0) * 32767.0) as i16)?;
                    }
                    // keep the file valid on disk even if the app is killed
                    since_flush += x.len();
                    if since_flush >= audio::TARGET_RATE as usize * 5 {
                        w.flush()?;
                        since_flush = 0;
                    }
                }
                let mut utts = vad.push(&x);
                match flush {
                    1 => utts.extend(vad.cut()),
                    2 => utts.extend(vad.finish()),
                    _ => {}
                }
                for utt in utts {
                    let context = ctx.lock().map(|c| c.clone()).unwrap_or(None);
                    let _ = jobs.send(Job { seq, utt, context });
                    seq += 1;
                    sub.store(seq, Ordering::Relaxed);
                }
                Ok(())
            };
            let mut was_paused = false;
            while let Ok(chunk) = arx.recv() {
                if pz.load(Ordering::Relaxed) {
                    if !was_paused {
                        // transcribe what was said up to the pause right away
                        was_paused = true;
                        lv.store(0f32.to_bits(), Ordering::Relaxed);
                        handle(Vec::new(), &mut vad, 1)?;
                    }
                    continue;
                }
                was_paused = false;
                handle(rs.process(&chunk), &mut vad, 0)?;
            }
            handle(rs.finish(), &mut vad, 2)?;
            drop(handle);
            if let Some(w) = wav {
                w.finalize()?;
            }
            Ok(total)
        })?;
        Ok(Self {
            mic_name: mic.name.clone(),
            mic: Some(mic),
            audio_thread: Some(audio_thread),
            pool: Some(pool),
            level,
            submitted,
            context,
            started: Instant::now(),
            stopped_at: None,
            paused,
            paused_since: None,
            paused_total: Duration::ZERO,
            finished: false,
        })
    }

    /// Text that helps the model with what's being said next (names, terms).
    pub fn set_context(&self, text: Option<String>) {
        if let Ok(mut c) = self.context.lock() {
            *c = text;
        }
    }

    /// Stop listening; already captured speech is still transcribed (keep calling `poll`).
    pub fn stop(&mut self) {
        if self.mic.take().is_some() {
            self.stopped_at = Some(Instant::now());
        }
    }

    pub fn is_listening(&self) -> bool {
        self.mic.is_some()
    }

    /// Pause or resume listening. Paused time is left out of the transcript timeline and the
    /// saved audio. Returns false if not listening.
    pub fn set_paused(&mut self, pause: bool) -> bool {
        if self.mic.is_none() {
            return false;
        }
        match (pause, self.paused_since) {
            (true, None) => self.paused_since = Some(Instant::now()),
            (false, Some(t)) => {
                self.paused_total += t.elapsed();
                self.paused_since = None;
            }
            _ => {}
        }
        self.paused.store(pause, Ordering::Relaxed);
        true
    }

    pub fn is_paused(&self) -> bool {
        self.mic.is_some() && self.paused_since.is_some()
    }

    /// Recording time, not counting pauses.
    pub fn elapsed(&self) -> Duration {
        let end = self.stopped_at.unwrap_or_else(Instant::now);
        let paused = self.paused_total + self.paused_since.map_or(Duration::ZERO, |t| end.saturating_duration_since(t));
        end.saturating_duration_since(self.started).saturating_sub(paused)
    }

    pub fn level(&self) -> f32 {
        if self.mic.is_none() || self.paused_since.is_some() { 0.0 } else { f32::from_bits(self.level.load(Ordering::Relaxed)) }
    }

    /// Chunks waiting for (or being) transcribed.
    pub fn pending(&self, engine: &Engine) -> u64 {
        self.submitted.load(Ordering::Relaxed).saturating_sub(engine.processed())
    }

    pub fn status(&self) -> Status {
        if self.finished {
            Status::Done
        } else if self.mic.is_some() {
            Status::Recording
        } else {
            Status::Finishing
        }
    }

    /// Hand finished transcriptions to the engine, waiting up to `wait` for the first one.
    /// Returns true once recording has stopped and everything has been transcribed and saved.
    pub fn poll(&mut self, engine: &mut Engine, wait: Duration) -> Result<bool> {
        if self.finished {
            return Ok(true);
        }
        let Some(pool) = self.pool.as_mut() else { return Ok(true) };
        let mut first = true;
        loop {
            let r = if first { pool.results.recv_timeout(wait) } else { pool.results.try_recv().map_err(|e| match e {
                    mpsc::TryRecvError::Empty => mpsc::RecvTimeoutError::Timeout,
                    mpsc::TryRecvError::Disconnected => mpsc::RecvTimeoutError::Disconnected,
                }) };
            first = false;
            match r {
                Ok(done) => engine.on_result(done)?,
                Err(mpsc::RecvTimeoutError::Timeout) => return Ok(false),
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        // all workers are gone: the audio thread has ended (mic stopped) or something failed
        let total = match self.audio_thread.take() {
            Some(t) => t.join().map_err(|_| anyhow::anyhow!("audio thread panicked"))??,
            None => 0,
        };
        if engine.queued() > 0 {
            engine.report(format!("warning: {} chunk(s) were lost because a worker stopped unexpectedly", engine.queued()));
        }
        if let Some(p) = self.pool.take() {
            p.join();
        }
        self.mic = None;
        self.finished = true;
        engine.finish(total)?;
        Ok(true)
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        self.mic = None;
    }
}
