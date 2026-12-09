//! Neural speaker embeddings: WeSpeaker ResNet34 (trained on VoxCeleb2, ~6000 speakers of
//! many nationalities and accents) run with tract, a pure-Rust ONNX engine.
//! Input: Kaldi-compatible 80-bin log-mel filterbank with mean normalisation.
//! Output: 256-dim embedding; cosine similarity compares voices.

use anyhow::{Context, Result, bail};
use rustfft::{Fft, FftPlanner, num_complex::Complex};
use std::path::Path;
use std::sync::Arc;
use tract_onnx::pb;
use tract_onnx::prelude::*;

const FRAME: usize = 400;
const SHIFT: usize = 160;
const NFFT: usize = 512;
const NMEL: usize = 80;
pub const EMB_DIM: usize = 256;

type Plan = Arc<TypedRunnableModel>;

#[derive(Clone)]
pub struct Embedder {
    plan: Plan,
    fft: Arc<dyn Fft<f32>>,
    window: Arc<Vec<f32>>,
    mel: Arc<Vec<(usize, Vec<f32>)>>, // per mel bin: first fft bin + weights
}

/// Reject ONNX features that make a model file reach outside itself.
fn check_graph(g: &pb::GraphProto) -> Result<()> {
    let check_tensor = |t: &pb::TensorProto| -> Result<()> {
        if !t.external_data.is_empty() || t.data_location.unwrap_or(0) != 0 {
            bail!("ONNX model references external data files; refusing to load");
        }
        Ok(())
    };
    for t in &g.initializer {
        check_tensor(t)?;
    }
    for n in &g.node {
        for a in &n.attribute {
            if let Some(t) = &a.t {
                check_tensor(t)?;
            }
            for t in &a.tensors {
                check_tensor(t)?;
            }
            if let Some(sg) = &a.g {
                check_graph(sg)?;
            }
            for sg in &a.graphs {
                check_graph(sg)?;
            }
        }
    }
    Ok(())
}

impl Embedder {
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let onnx = tract_onnx::onnx();
        let proto = onnx.proto_model_for_read(&mut bytes.as_slice()).context("parsing ONNX model")?;
        let graph = proto.graph.as_ref().context("ONNX model has no graph")?;
        check_graph(graph)?;
        let mut model = onnx.model_for_proto_model(&proto).context("loading ONNX model")?;
        let t = model.sym("T");
        model.set_input_fact(0, f32::fact([TDim::from(1), t.into(), TDim::from(NMEL as i64)]).into())?;
        let plan = model.into_optimized()?.into_runnable()?;

        let window: Vec<f32> = (0..FRAME)
            .map(|i| {
                let a = 2.0 * std::f32::consts::PI * i as f32 / (FRAME - 1) as f32;
                (0.5 - 0.5 * a.cos()).powf(0.85) // Kaldi "povey" window
            })
            .collect();
        Ok(Self {
            plan,
            fft: FftPlanner::new().plan_fft_forward(NFFT),
            window: Arc::new(window),
            mel: Arc::new(kaldi_mel_banks()),
        })
    }

    /// Kaldi-style fbank (dither 0, DC removal, pre-emphasis 0.97, povey window,
    /// log mel energies), then per-utterance mean normalisation. Returns [frames][80].
    pub fn fbank(&self, pcm: &[f32]) -> Vec<[f32; NMEL]> {
        if pcm.len() < FRAME {
            return Vec::new();
        }
        let n = 1 + (pcm.len() - FRAME) / SHIFT;
        let mut out = Vec::with_capacity(n);
        let mut buf = vec![Complex::new(0f32, 0f32); NFFT];
        let mut frame = [0f32; FRAME];
        for f in 0..n {
            // WeSpeaker feeds 16-bit-scaled samples to Kaldi fbank.
            for (i, x) in frame.iter_mut().enumerate() {
                *x = pcm[f * SHIFT + i] * 32768.0;
            }
            let mean = frame.iter().sum::<f32>() / FRAME as f32;
            frame.iter_mut().for_each(|x| *x -= mean);
            for i in (1..FRAME).rev() {
                frame[i] -= 0.97 * frame[i - 1];
            }
            frame[0] -= 0.97 * frame[0];
            for i in 0..NFFT {
                buf[i] = if i < FRAME { Complex::new(frame[i] * self.window[i], 0.0) } else { Complex::new(0.0, 0.0) };
            }
            self.fft.process(&mut buf);
            let mut row = [0f32; NMEL];
            for (m, (first, w)) in self.mel.iter().enumerate() {
                let e: f32 = w.iter().enumerate().map(|(k, wk)| wk * buf[first + k].norm_sqr()).sum();
                row[m] = e.max(f32::EPSILON).ln();
            }
            out.push(row);
        }
        // cepstral mean normalisation
        let mut mean = [0f32; NMEL];
        for r in &out {
            for (m, v) in r.iter().enumerate() {
                mean[m] += v;
            }
        }
        mean.iter_mut().for_each(|m| *m /= out.len() as f32);
        for r in out.iter_mut() {
            for (m, v) in r.iter_mut().enumerate() {
                *v -= mean[m];
            }
        }
        out
    }

    /// L2-normalised 256-dim speaker embedding, or None for audio shorter than ~0.5 s.
    pub fn embed(&self, pcm: &[f32]) -> Result<Option<Vec<f32>>> {
        let feats = self.fbank(pcm);
        if feats.len() < 50 {
            return Ok(None);
        }
        let t = feats.len();
        let flat: Vec<f32> = feats.into_iter().flatten().collect();
        let input = tract_ndarray::Array3::from_shape_vec((1, t, NMEL), flat)?.into_tensor();
        let out = self.plan.run(tvec!(input.into()))?;
        let emb: Vec<f32> = out[0].to_plain_array_view::<f32>()?.iter().copied().collect();
        if emb.len() != EMB_DIM {
            bail!("unexpected embedding size {}", emb.len());
        }
        let norm = emb.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-9);
        Ok(Some(emb.into_iter().map(|v| v / norm).collect()))
    }
}

/// Kaldi mel filterbank: 80 triangular bins on the HTK mel scale, 20 Hz .. 8 kHz, over the
/// first 256 FFT bins.
fn kaldi_mel_banks() -> Vec<(usize, Vec<f32>)> {
    let mel = |f: f32| 1127.0 * (1.0 + f / 700.0).ln();
    let (lo, hi) = (mel(20.0), mel(8000.0));
    let delta = (hi - lo) / (NMEL + 1) as f32;
    let bin_hz = 16000.0 / NFFT as f32;
    (0..NMEL)
        .map(|b| {
            let left = lo + b as f32 * delta;
            let center = left + delta;
            let right = center + delta;
            let w: Vec<f32> = (0..NFFT / 2)
                .map(|i| {
                    let m = mel(i as f32 * bin_hz);
                    if m > left && m < right {
                        if m <= center { (m - left) / (center - left) } else { (right - m) / (right - center) }
                    } else {
                        0.0
                    }
                })
                .collect();
            let first = w.iter().position(|&x| x > 0.0).unwrap_or(0);
            let last = w.iter().rposition(|&x| x > 0.0).unwrap_or(0);
            (first, w[first..=last].to_vec())
        })
        .collect()
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb).max(1e-9)
}
