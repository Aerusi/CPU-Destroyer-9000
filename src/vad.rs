//! Energy based voice activity detection with an adaptive noise floor.
//! Levels are measured in the voice band (300-3400 Hz) only, so low rumble (fans, air-con,
//! traffic, desk thumps) and high hiss don't drown out quieter or distant speech.
//! Splits a 16 kHz stream into utterances at pauses, and cuts long continuous speech into
//! chunks (at the quietest moment) so transcripts appear while people are still talking.

use std::collections::VecDeque;

const FRAME: usize = 480; // 30 ms at 16 kHz
const NOISE_HISTORY: usize = 200; // ~6 s of frame levels for the noise floor estimate

#[derive(Debug, Clone)]
pub struct Utterance {
    /// Sample index (16 kHz) of the first sample, relative to the start of the stream.
    pub start: usize,
    pub samples: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct VadConfig {
    pub silence_ms: usize,
    pub min_speech_ms: usize,
    pub max_utterance_ms: usize,
    pub preroll_ms: usize,
    /// Absolute minimum RMS treated as speech.
    pub min_rms: f32,
    /// Speech must be this many times louder than the noise floor.
    pub snr: f32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            silence_ms: 600,
            min_speech_ms: 400,
            max_utterance_ms: 12_000,
            preroll_ms: 300,
            min_rms: 0.002,
            snr: 3.0,
        }
    }
}

/// Second-order IIR filter (RBJ cookbook), transposed direct form II.
#[derive(Clone, Copy)]
struct Biquad {
    b: [f32; 3],
    a: [f32; 2],
    z: [f32; 2],
}

impl Biquad {
    fn new(high_pass: bool, freq: f32) -> Self {
        let w0 = 2.0 * std::f32::consts::PI * freq / 16_000.0;
        let (sin, cos) = w0.sin_cos();
        let alpha = sin / (2.0 * std::f32::consts::FRAC_1_SQRT_2);
        let a0 = 1.0 + alpha;
        let b = if high_pass {
            [(1.0 + cos) / 2.0, -(1.0 + cos), (1.0 + cos) / 2.0]
        } else {
            [(1.0 - cos) / 2.0, 1.0 - cos, (1.0 - cos) / 2.0]
        };
        Self { b: b.map(|v| v / a0), a: [-2.0 * cos / a0, (1.0 - alpha) / a0], z: [0.0; 2] }
    }

    fn run(&mut self, x: f32) -> f32 {
        let y = self.b[0] * x + self.z[0];
        self.z[0] = self.b[1] * x - self.a[0] * y + self.z[1];
        self.z[1] = self.b[2] * x - self.a[1] * y;
        y
    }
}

/// 300-3400 Hz band-pass (two high-pass + two low-pass stages, 24 dB/octave).
#[derive(Clone)]
struct VoiceBand([Biquad; 4]);

impl VoiceBand {
    fn new() -> Self {
        Self([Biquad::new(true, 300.0), Biquad::new(true, 300.0), Biquad::new(false, 3400.0), Biquad::new(false, 3400.0)])
    }

    fn rms(&mut self, frame: &[f32]) -> f32 {
        let sum: f32 = frame
            .iter()
            .map(|&x| {
                let y = self.0.iter_mut().fold(x, |v, f| f.run(v));
                y * y
            })
            .sum();
        (sum / frame.len() as f32).sqrt()
    }
}

pub struct Vad {
    cfg: VadConfig,
    band: VoiceBand,
    pending: Vec<f32>,
    pos: usize,
    history: VecDeque<f32>,
    preroll: VecDeque<f32>,
    current: Option<Utterance>,
    /// RMS of each frame of the current utterance (for choosing a cut point).
    cur_levels: Vec<f32>,
    speech_run: usize,
    silence_run: usize,
    speech_frames: usize,
}

impl Vad {
    pub fn new(cfg: VadConfig) -> Self {
        Self {
            cfg,
            band: VoiceBand::new(),
            pending: Vec::new(),
            pos: 0,
            history: VecDeque::new(),
            preroll: VecDeque::new(),
            current: None,
            cur_levels: Vec::new(),
            speech_run: 0,
            silence_run: 0,
            speech_frames: 0,
        }
    }

    fn ms_to_frames(ms: usize) -> usize {
        (ms * 16 / FRAME).max(1)
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<Utterance> {
        self.pending.extend_from_slice(samples);
        let mut out = Vec::new();
        let mut off = 0;
        while self.pending.len() - off >= FRAME {
            let frame: Vec<f32> = self.pending[off..off + FRAME].to_vec();
            off += FRAME;
            if let Some(u) = self.frame(&frame) {
                out.push(u);
            }
        }
        self.pending.drain(..off);
        out
    }

    /// End the utterance in progress now (e.g. recording paused), keeping the stream position,
    /// so timestamps stay aligned when more audio follows.
    pub fn cut(&mut self) -> Option<Utterance> {
        self.close()
    }

    pub fn finish(&mut self) -> Option<Utterance> {
        let rest = std::mem::take(&mut self.pending);
        if let Some(cur) = self.current.as_mut() {
            cur.samples.extend_from_slice(&rest);
        }
        self.close()
    }

    /// Noise floor = 10th percentile of recent frame levels. Speech always has short dips
    /// between syllables/words, while steady background noise (fans, hum, mic hiss) does not,
    /// so this tracks the background level even during long stretches of talking.
    fn noise_floor(&self) -> f32 {
        let mut v: Vec<f32> = self.history.iter().copied().collect();
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 10]
    }

    fn frame(&mut self, frame: &[f32]) -> Option<Utterance> {
        let frame_start = self.pos;
        self.pos += frame.len();
        let rms = self.band.rms(frame);
        self.history.push_back(rms);
        if self.history.len() > NOISE_HISTORY {
            self.history.pop_front();
        }
        let noise = self.noise_floor().max(1e-5);
        // Hysteresis: starting an utterance needs the full margin, staying in one a bit less,
        // so quiet word endings don't split a sentence.
        let snr = if self.current.is_some() { self.cfg.snr * 0.7 } else { self.cfg.snr };
        let is_speech = rms > (noise * snr).max(self.cfg.min_rms);

        match self.current.as_mut() {
            None => {
                self.speech_run = if is_speech { self.speech_run + 1 } else { 0 };
                self.preroll.extend(frame.iter().copied());
                let max_pre = self.cfg.preroll_ms * 16 + FRAME * 3;
                while self.preroll.len() > max_pre {
                    self.preroll.pop_front();
                }
                if self.speech_run >= 3 {
                    let samples: Vec<f32> = self.preroll.drain(..).collect();
                    let start = (frame_start + FRAME).saturating_sub(samples.len());
                    // pre-roll levels only guide where a long utterance gets cut; plain RMS is fine
                    self.cur_levels = samples
                        .chunks(FRAME)
                        .map(|c| (c.iter().map(|v| v * v).sum::<f32>() / c.len() as f32).sqrt())
                        .collect();
                    self.current = Some(Utterance { start, samples });
                    self.silence_run = 0;
                    self.speech_frames = self.speech_run;
                    self.speech_run = 0;
                }
                None
            }
            Some(cur) => {
                cur.samples.extend_from_slice(frame);
                self.cur_levels.push(rms);
                if is_speech {
                    self.silence_run = 0;
                    self.speech_frames += 1;
                } else {
                    self.silence_run += 1;
                }
                if self.silence_run >= Self::ms_to_frames(self.cfg.silence_ms) {
                    let keep_tail = Self::ms_to_frames(200).min(self.silence_run);
                    let trim = (self.silence_run - keep_tail) * FRAME;
                    let len = cur.samples.len().saturating_sub(trim);
                    cur.samples.truncate(len);
                    return self.close();
                }
                if cur.samples.len() >= self.cfg.max_utterance_ms * 16 {
                    return self.cut_long();
                }
                None
            }
        }
    }

    /// Cut a long utterance at the quietest frame in its last 3 seconds; the remainder
    /// starts the next utterance.
    fn cut_long(&mut self) -> Option<Utterance> {
        let cur = self.current.as_mut()?;
        let n = self.cur_levels.len();
        let lo = n.saturating_sub(Self::ms_to_frames(3000)).max(n / 2);
        let (mut best, mut best_v) = (n, f32::INFINITY);
        for i in lo..n.saturating_sub(2) {
            // smooth over 3 frames so we cut in a real gap, not one quiet frame
            let v = self.cur_levels[i.saturating_sub(1)] + self.cur_levels[i] + self.cur_levels[i + 1];
            if v < best_v {
                best_v = v;
                best = i;
            }
        }
        let cut = (best * FRAME).min(cur.samples.len());
        let rest = cur.samples.split_off(cut);
        let rest_levels = self.cur_levels.split_off(best.min(n));
        let next_start = cur.start + cut;
        let out = self.close_keep_state();
        self.current = Some(Utterance { start: next_start, samples: rest });
        self.speech_frames = rest_levels.len();
        self.cur_levels = rest_levels;
        self.silence_run = 0;
        out
    }

    fn close_keep_state(&mut self) -> Option<Utterance> {
        let cur = self.current.take()?;
        let ok = self.speech_frames * FRAME / 16 >= self.cfg.min_speech_ms;
        ok.then_some(cur)
    }

    fn close(&mut self) -> Option<Utterance> {
        let out = self.close_keep_state();
        self.speech_frames = 0;
        self.silence_run = 0;
        self.cur_levels.clear();
        self.preroll.clear();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, amp: f32, seed: &mut u32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((*seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 2.0 * amp
            })
            .collect()
    }

    /// Speech-like signal: tone with a 4 Hz syllable envelope that dips between syllables.
    fn speechy(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let t = i as f32 / 16000.0;
                let env = (2.0 * std::f32::consts::PI * 4.0 * t).sin().abs().powf(2.0);
                0.3 * env * (i as f32 * 0.1).sin()
            })
            .collect()
    }

    fn run(cfg: VadConfig, sig: &[f32]) -> Vec<Utterance> {
        let mut vad = Vad::new(cfg);
        let mut u = Vec::new();
        for c in sig.chunks(1000) {
            u.extend(vad.push(c));
        }
        u.extend(vad.finish());
        u
    }

    #[test]
    fn splits_on_pauses() {
        let mut seed = 1;
        let mut sig = noise(16_000, 0.001, &mut seed);
        sig.extend(speechy(16_000));
        sig.extend(noise(24_000, 0.001, &mut seed));
        sig.extend(speechy(32_000));
        sig.extend(noise(16_000, 0.001, &mut seed));
        let utts = run(VadConfig::default(), &sig);
        assert_eq!(utts.len(), 2, "{:?}", utts.iter().map(|u| (u.start, u.samples.len())).collect::<Vec<_>>());
        assert!((utts[0].start as i64 - 16_000).abs() < 6_000);
        assert!((utts[1].start as i64 - 56_000).abs() < 6_000);
    }

    #[test]
    fn works_with_loud_background_noise() {
        // Background noise well above the absolute floor (e.g. a laptop mic with high gain).
        let mut seed = 3;
        let mut sig = noise(32_000, 0.02, &mut seed);
        let mut sp = speechy(32_000);
        let bg = noise(32_000, 0.02, &mut seed);
        sp.iter_mut().zip(&bg).for_each(|(a, b)| *a += b);
        sig.extend(sp);
        sig.extend(noise(32_000, 0.02, &mut seed));
        let utts = run(VadConfig::default(), &sig);
        assert_eq!(utts.len(), 1);
        // ended promptly after the speech, not at the end of the stream
        let end = utts[0].start + utts[0].samples.len();
        assert!(end < 64_000 + 8_000, "end {end}");
    }

    #[test]
    fn ignores_clicks_and_steady_hum() {
        let mut seed = 7;
        let mut sig = noise(16_000, 0.001, &mut seed);
        sig.extend((0..1_200).map(|i| 0.3 * (i as f32 * 0.1).sin())); // 75 ms click
        sig.extend(noise(16_000, 0.001, &mut seed));
        assert!(run(VadConfig::default(), &sig).is_empty());
        // steady hum (fan / mains) present from the start
        let hum: Vec<f32> = (0..160_000).map(|i| 0.05 * (i as f32 * 0.02).sin()).collect();
        assert!(run(VadConfig::default(), &hum).is_empty());
    }

    #[test]
    fn splits_long_speech_into_chunks() {
        let cfg = VadConfig { max_utterance_ms: 5_000, ..Default::default() };
        let sig = speechy(16_000 * 12);
        let utts = run(cfg, &sig);
        assert!(utts.len() >= 3, "{}", utts.len());
        assert!(utts.iter().all(|u| u.samples.len() <= 5_000 * 16 + 480));
        // chunks are contiguous: nothing lost between them
        for w in utts.windows(2) {
            assert_eq!(w[0].start + w[0].samples.len(), w[1].start);
        }
    }
}

#[cfg(test)]
mod probe {
    /// VOXLOG_VAD_PROBE=<wav>: per-second voice-band level, floor and speech decisions.
    #[test]
    fn probe() {
        let Ok(p) = std::env::var("VOXLOG_VAD_PROBE") else { return };
        let pcm = crate::audio::read_wav_16k(std::path::Path::new(&p)).unwrap();
        let mut v = super::Vad::new(super::VadConfig::default());
        let mut line = String::new();
        for (i, f) in pcm.chunks(super::FRAME).enumerate() {
            if f.len() < super::FRAME { break; }
            let rms = v.band.clone().rms(f);
            let before = v.current.is_some();
            let out = v.push(f);
            let floor = v.noise_floor();
            let ch = if !out.is_empty() { 'C' } else if v.current.is_some() { if before { '=' } else { 'S' } } else if rms > floor * 3.0 { '+' } else { '.' };
            line.push(ch);
            if (i + 1) % 33 == 0 {
                println!("{:3}s floor {:.4} rms {:.4} {}", (i + 1) / 33, floor, rms, line);
                line.clear();
            }
        }
    }
}
