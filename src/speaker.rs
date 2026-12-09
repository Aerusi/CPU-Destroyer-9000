//! Speaker recognition: neural voiceprints (WeSpeaker ResNet34 embeddings, see `embed.rs`)
//! plus pitch, online clustering into speakers, and speaker-change detection inside a chunk.
//!
//! The embedding network was trained to identify ~6000 speakers of many nationalities and
//! accents (VoxCeleb2), so it captures the voice itself (vocal tract, timbre) rather than
//! the language or accent being spoken, and separates similar-pitched voices that simple
//! acoustic statistics can't.

use crate::embed::{Embedder, cosine};
use serde::{Deserialize, Serialize};

const SR: f32 = 16_000.0;
const HOP: usize = 160; // 10 ms

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct VoicePrint {
    /// L2-normalised 256-dim speaker embedding (empty for prints from older versions).
    #[serde(default)]
    pub emb: Vec<f32>,
    /// Median natural-log pitch (Hz) of voiced frames, if pitch was found.
    #[serde(default)]
    pub log_f0: Option<f32>,
    /// Seconds of speech this print summarises (used as a weight).
    #[serde(default)]
    pub weight: f32,
}

/// Cosine distance (1 - cosine similarity) at which two *long* prints stop being "the same
/// speaker" at the default sensitivity. Calibrated on TTS voices incl. accented English.
const BASE_DIST: f32 = 0.39;
/// Extra tolerance for short prints (seconds): threshold * (1 + SHORT_BONUS / seconds).
const SHORT_BONUS: f32 = 0.25;

#[derive(Clone)]
pub struct FeatureExtractor {
    emb: Embedder,
}

impl FeatureExtractor {
    pub fn new(emb: Embedder) -> Self {
        Self { emb }
    }

    /// Compute a voiceprint from 16 kHz mono audio. Returns None if there's too little speech.
    pub fn voiceprint(&self, pcm: &[f32]) -> Option<VoicePrint> {
        let speech = active_samples(pcm)?;
        let emb = match self.emb.embed(&speech) {
            Ok(Some(e)) => e,
            Ok(None) => return None,
            Err(e) => {
                eprintln!("speaker embedding failed: {e:#}");
                return None;
            }
        };
        Some(VoicePrint { emb, log_f0: median_log_f0(pcm), weight: speech.len() as f32 / SR })
    }
}

fn frame_energies_db(pcm: &[f32]) -> Vec<f32> {
    pcm.chunks(HOP)
        .map(|c| 10.0 * (c.iter().map(|v| v * v).sum::<f32>() / c.len() as f32 + 1e-12).log10())
        .collect()
}

/// Keep only frames within 30 dB of the loudest part (drops silence/pauses), so the
/// embedding describes the voice rather than the room. None if < 0.5 s remains.
fn active_samples(pcm: &[f32]) -> Option<Vec<f32>> {
    let e = frame_energies_db(pcm);
    if e.is_empty() {
        return None;
    }
    let mut sorted = e.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let thr = (sorted[(sorted.len() as f32 * 0.95) as usize] - 30.0).max(-60.0);
    let mut out = Vec::with_capacity(pcm.len());
    for (i, c) in pcm.chunks(HOP).enumerate() {
        if e[i] > thr {
            out.extend_from_slice(c);
        }
    }
    (out.len() >= 8_000).then_some(out)
}

/// Median log pitch using normalised autocorrelation over loud frames.
fn median_log_f0(pcm: &[f32]) -> Option<f32> {
    let energies = frame_energies_db(pcm);
    if energies.is_empty() {
        return None;
    }
    let mut sorted = energies.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let thr = (sorted[(sorted.len() as f32 * 0.95) as usize] - 30.0).max(-55.0);
    let win = 640; // 40 ms
    let (lag_min, lag_max) = ((SR / 400.0) as usize, (SR / 60.0) as usize);
    let corr = |x: &[f32], lag: usize, e0: f32| {
        let (mut num, mut el) = (0f32, 0f32);
        for i in 0..win {
            num += x[i] * x[i + lag];
            el += x[i + lag] * x[i + lag];
        }
        num / (e0 * el).sqrt().max(1e-9)
    };
    let mut f0s = Vec::new();
    for (fi, &e) in energies.iter().enumerate() {
        if e <= thr + 6.0 || fi % 2 == 1 {
            continue;
        }
        let start = fi * HOP;
        if start + win + lag_max > pcm.len() {
            break;
        }
        let x = &pcm[start..start + win + lag_max];
        let e0: f32 = x[..win].iter().map(|v| v * v).sum();
        if e0 <= 1e-8 {
            continue;
        }
        let mut best = (0usize, 0f32);
        for lag in lag_min..=lag_max {
            let r = corr(x, lag, e0);
            if r > best.1 {
                best = (lag, r);
            }
        }
        if best.1 > 0.6 {
            // Prefer the shortest lag whose correlation is close to the best (avoid octave errors).
            let mut lag = best.0;
            for div in [4usize, 3, 2] {
                let l = best.0 / div;
                if l >= lag_min && corr(x, l, e0) > best.1 * 0.9 {
                    lag = l;
                    break;
                }
            }
            f0s.push((SR / lag as f32).ln());
        }
    }
    if f0s.len() < 5 {
        return None;
    }
    f0s.sort_by(|a, b| a.total_cmp(b));
    Some(f0s[f0s.len() / 2])
}

impl VoicePrint {
    pub fn is_empty(&self) -> bool {
        self.emb.is_empty()
    }

    /// Cosine distance between embeddings (0 = identical voice, ~1 = unrelated).
    pub fn distance(&self, other: &VoicePrint) -> f32 {
        if self.is_empty() || other.is_empty() {
            return f32::INFINITY;
        }
        1.0 - cosine(&self.emb, &other.emb)
    }

    /// Weighted merge (used to update a speaker's centroid). Averaging embeddings keeps the
    /// centroid at the centre of that speaker's voice; it doesn't widen with every merge.
    pub fn merge(&self, other: &VoicePrint, max_weight: f32) -> VoicePrint {
        if self.is_empty() {
            return other.clone();
        }
        if other.is_empty() {
            return self.clone();
        }
        let (wa, wb) = (self.weight.max(1e-3), other.weight.max(1e-3));
        let t = wa + wb;
        let mut emb: Vec<f32> = self.emb.iter().zip(&other.emb).map(|(a, b)| (wa * a + wb * b) / t).collect();
        let n = emb.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-9);
        emb.iter_mut().for_each(|v| *v /= n);
        let log_f0 = match (self.log_f0, other.log_f0) {
            (Some(a), Some(b)) => Some((wa * a + wb * b) / t),
            (a, b) => a.or(b),
        };
        VoicePrint { emb, log_f0, weight: t.min(max_weight) }
    }
}

/// Normalised match score between two prints (<= 1.0 = same speaker). Prints built from
/// little speech are noisier, so the threshold widens as the shorter print gets shorter.
pub fn score(a: &VoicePrint, b: &VoicePrint, threshold: f32) -> f32 {
    let w = a.weight.min(b.weight).max(0.5);
    a.distance(b) / (BASE_DIST * threshold * (1.0 + SHORT_BONUS / w))
}

/// A cluster candidate the matcher can choose.
pub enum Match {
    Existing(usize),
    Profile(usize),
    New,
}

pub struct MatchParams {
    pub threshold: f32,
    pub max_speakers: Option<usize>,
}

/// Length of the analysis window used for speaker-change detection inside a chunk.
pub const CHANGE_WIN: usize = 24_000; // 1.5 s
const CHANGE_STEP: usize = 8_000; // 0.5 s
/// Change score above which a chunk is split.
const CHANGE_SCORE: f32 = 1.1;

/// Score for "the voice changed between these two windows": `score` plus a bonus for a
/// large pitch jump (> ~5 semitones).
fn change_score(l: &VoicePrint, r: &VoicePrint, threshold: f32) -> f32 {
    let mut s = score(l, r, threshold);
    if let (Some(a), Some(b)) = (l.log_f0, r.log_f0) {
        s += 0.8 * ((a - b).abs() - 0.3).max(0.0) / 0.25;
    }
    s
}

/// Find sample positions inside one chunk where the speaker changes (e.g. a quick
/// back-and-forth with no pause). Compares the voice in the 1.5 s before each candidate
/// point with the 1.5 s after it, keeps clear peaks, and snaps each cut to the quietest
/// nearby moment so words aren't cut in half.
pub fn change_points(fx: &FeatureExtractor, pcm: &[f32], threshold: f32) -> Vec<usize> {
    if pcm.len() < 2 * CHANGE_WIN {
        return Vec::new();
    }
    // windows starting every CHANGE_STEP; the window left of boundary b starts at b - WIN
    let starts: Vec<usize> = (0..=(pcm.len() - CHANGE_WIN) / CHANGE_STEP).map(|i| i * CHANGE_STEP).collect();
    let prints: Vec<Option<VoicePrint>> =
        starts.iter().map(|&s| fx.voiceprint(&pcm[s..s + CHANGE_WIN])).collect();
    let per_win = CHANGE_WIN / CHANGE_STEP;
    let mut cands: Vec<(usize, f32)> = Vec::new();
    for i in per_win..prints.len() {
        if let (Some(l), Some(r)) = (&prints[i - per_win], &prints[i]) {
            cands.push((starts[i], change_score(l, r, threshold)));
        }
    }
    // Greedy peak picking: strongest first, at least one window apart.
    let mut order: Vec<usize> = (0..cands.len()).filter(|&i| cands[i].1 > CHANGE_SCORE).collect();
    order.sort_by(|&a, &b| cands[b].1.total_cmp(&cands[a].1));
    let mut picked: Vec<usize> = Vec::new();
    for i in order {
        let pos = cands[i].0;
        if picked.iter().all(|&p| p.abs_diff(pos) >= CHANGE_WIN) {
            picked.push(pos);
        }
    }
    picked.sort();
    picked.into_iter().map(|p| snap_to_quiet(pcm, p, 6_400)).collect()
}

/// Move `pos` to the quietest 20 ms frame within ±`radius` samples.
fn snap_to_quiet(pcm: &[f32], pos: usize, radius: usize) -> usize {
    let f = 320;
    let lo = pos.saturating_sub(radius);
    let hi = (pos + radius).min(pcm.len().saturating_sub(f));
    let mut best = (pos, f32::INFINITY);
    let mut p = lo;
    while p <= hi {
        let e: f32 = pcm[p..p + f].iter().map(|v| v * v).sum();
        if e < best.1 {
            best = (p + f / 2, e);
        }
        p += f / 2;
    }
    best.0
}

/// Voiceprints of overlapping windows across a segment (used to notice a second voice
/// talking at the same time as the main speaker).
pub fn window_prints(fx: &FeatureExtractor, pcm: &[f32]) -> Vec<VoicePrint> {
    let mut out = Vec::new();
    let mut s = 0;
    while s + CHANGE_WIN <= pcm.len() {
        if let Some(vp) = fx.voiceprint(&pcm[s..s + CHANGE_WIN]) {
            out.push(vp);
        }
        s += CHANGE_WIN / 2;
    }
    out
}

/// Decide which speaker an utterance belongs to.
/// `speakers` = session speaker centroids, `profiles` = saved voice profiles not yet in the session.
pub fn choose(vp: &VoicePrint, speakers: &[&VoicePrint], profiles: &[&VoicePrint], p: &MatchParams) -> (Match, f32) {
    let best_s = speakers
        .iter()
        .enumerate()
        .map(|(i, s)| (i, score(s, vp, p.threshold)))
        .min_by(|a, b| a.1.total_cmp(&b.1));
    let best_p = profiles
        .iter()
        .enumerate()
        .map(|(i, s)| (i, score(s, vp, p.threshold)))
        .min_by(|a, b| a.1.total_cmp(&b.1));
    match (best_s, best_p) {
        (Some((i, d)), bp) if d <= 1.0 && bp.is_none_or(|(_, dp)| d <= dp) => (Match::Existing(i), d),
        (_, Some((j, dp))) if dp <= 1.0 => (Match::Profile(j), dp),
        (Some((i, d)), _) if p.max_speakers.is_some_and(|m| speakers.len() >= m) => (Match::Existing(i), d),
        // A short clip that is only somewhat unlike everyone (e.g. a distant lecturer in an
        // echoey room, or a two-word answer) isn't enough to declare a new person: give it to
        // the closest voice instead. New speakers need either more speech or a clear difference.
        (Some((i, d)), _) if vp.weight < NEW_SPEAKER_SECS && d <= GRAY_ZONE => (Match::Existing(i), d),
        (s, _) => (Match::New, s.map(|x| x.1).unwrap_or(f32::INFINITY)),
    }
}

/// Seconds of active speech needed before a borderline voice can become a new speaker.
pub const NEW_SPEAKER_SECS: f32 = 2.5;
/// Scores between 1.0 and this are "borderline" for short clips.
pub const GRAY_ZONE: f32 = 1.45;

#[cfg(test)]
pub mod tests {
    use super::*;

    /// The verified speaker model (downloaded on first use, like the app does).
    pub fn extractor() -> FeatureExtractor {
        let dir = std::env::var("VOXLOG_HOME")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| dirs::data_dir().unwrap().join("voxlog"));
        let path = crate::models::ensure_speaker_model(&dir).unwrap();
        FeatureExtractor::new(Embedder::load(&path).unwrap())
    }

    fn fixture(name: &str) -> Vec<f32> {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name);
        crate::audio::read_wav_16k(&p).unwrap()
    }

    pub fn vp(e: &[f32], w: f32) -> VoicePrint {
        let n = e.iter().map(|v| v * v).sum::<f32>().sqrt();
        VoicePrint { emb: e.iter().map(|v| v / n).collect(), log_f0: None, weight: w }
    }

    #[test]
    fn detects_speaker_changes_without_pauses() {
        // Five alternating TTS turns (David/Zira) with no pauses; true turn changes at
        // roughly 2.8 s, 6.9 s, 10.9 s and 15.7 s.
        let fx = extractor();
        let cps: Vec<f32> =
            change_points(&fx, &fixture("nopause.wav"), 1.0).iter().map(|&p| p as f32 / 16000.0).collect();
        let truth = [2.8f32, 6.9, 10.9, 15.7];
        assert_eq!(cps.len(), truth.len(), "{cps:?}");
        for (c, t) in cps.iter().zip(truth) {
            assert!((c - t).abs() < 0.8, "{cps:?}");
        }
    }

    #[test]
    fn no_false_changes_within_one_speaker() {
        let fx = extractor();
        let pcm = fixture("meeting16k.wav");
        // first utterance (0-4.5 s) is one speaker
        assert!(change_points(&fx, &pcm[..16000 * 9 / 2], 1.0).is_empty());
    }

    #[test]
    fn merge_is_weighted_and_normalised() {
        let a = VoicePrint { log_f0: Some(4.0), ..vp(&[1.0, 0.0], 3.0) };
        let b = VoicePrint { log_f0: Some(5.0), ..vp(&[0.0, 1.0], 1.0) };
        let m = a.merge(&b, 100.0);
        assert!(m.emb[0] > m.emb[1]);
        assert!((m.emb.iter().map(|v| v * v).sum::<f32>() - 1.0).abs() < 1e-5);
        assert!((m.log_f0.unwrap() - 4.25).abs() < 1e-5);
        assert_eq!(a.merge(&b, 2.0).weight, 2.0);
    }

    #[test]
    fn choose_creates_and_matches() {
        let p = MatchParams { threshold: 1.0, max_speakers: None };
        let a = vp(&[1.0, 0.0, 0.0], 5.0);
        let near = vp(&[1.0, 0.1, 0.0], 5.0);
        let far = vp(&[0.0, 1.0, 0.0], 5.0);
        assert!(matches!(choose(&near, &[&a], &[], &p).0, Match::Existing(0)));
        assert!(matches!(choose(&far, &[&a], &[], &p).0, Match::New));
        assert!(matches!(choose(&far, &[&a], &[&far], &p).0, Match::Profile(0)));
        let p1 = MatchParams { threshold: 1.0, max_speakers: Some(1) };
        assert!(matches!(choose(&far, &[&a], &[], &p1).0, Match::Existing(0)));
    }
}

#[cfg(test)]
mod calibrate {
    use super::*;
    /// VOXLOG_CALIB=<dir of voice_N.wav> cargo test --release calib -- --nocapture
    #[test]
    fn calib() {
        let Ok(dir) = std::env::var("VOXLOG_CALIB") else { return };
        let fx = tests::extractor();
        let mut items: Vec<(String, VoicePrint, Vec<VoicePrint>)> = Vec::new();
        for e in std::fs::read_dir(&dir).unwrap() {
            let p = e.unwrap().path();
            let who = p.file_stem().unwrap().to_string_lossy().split('_').next().unwrap().to_string();
            let pcm = crate::audio::read_wav_16k(&p).unwrap();
            let full = fx.voiceprint(&pcm).unwrap();
            let wins = window_prints(&fx, &pcm);
            items.push((who, full, wins));
        }
        let stats = |v: &mut Vec<f32>| { v.sort_by(|a, b| a.total_cmp(b)); format!("min {:.3} p10 {:.3} med {:.3} p90 {:.3} max {:.3} (n={})", v[0], v[v.len()/10], v[v.len()/2], v[v.len()*9/10], v[v.len()-1], v.len()) };
        let (mut sf, mut df, mut sw, mut dw) = (vec![], vec![], vec![], vec![]);
        let mut pair: std::collections::BTreeMap<(String,String), Vec<f32>> = Default::default();
        for i in 0..items.len() { for j in i+1..items.len() {
            let d = items[i].1.distance(&items[j].1);
            if items[i].0 == items[j].0 { sf.push(d) } else { df.push(d); let mut k = [items[i].0.clone(), items[j].0.clone()]; k.sort(); pair.entry((k[0].clone(), k[1].clone())).or_default().push(d); }
            for a in &items[i].2 { for b in &items[j].2 { let d = a.distance(b); if items[i].0 == items[j].0 { sw.push(d) } else { dw.push(d) } } }
        }}
        eprintln!("full utterance  same: {}", stats(&mut sf));
        eprintln!("full utterance  diff: {}", stats(&mut df));
        eprintln!("1.5s windows    same: {}", stats(&mut sw));
        eprintln!("1.5s windows    diff: {}", stats(&mut dw));
        for (k, mut v) in pair { eprintln!("  {:?}: {}", k, stats(&mut v)); }
        for it in &items { eprintln!("  {} weight {:.1}s f0 {:?}", it.0, it.1.weight, it.1.log_f0.map(|f| f.exp() as i32)); }
    }
}
