//! Speech-to-text with OpenAI Whisper running on candle (pure Rust, CPU).

use crate::dsp::mel_filterbank;
use crate::models::{ModelFiles, ModelSpec};
use anyhow::{Context, Result, bail};
use candle_core::{D, DType, Device, IndexOp, Tensor};
use candle_nn::{VarBuilder, ops::softmax};
use candle_transformers::models::whisper::{self as m, Config, audio, model::Whisper};
use tokenizers::Tokenizer;

pub struct Transcript {
    pub text: String,
    pub no_speech_prob: f32,
    pub avg_logprob: f32,
    /// Language code used for this chunk (e.g. "en", "zh"); None for English-only models.
    pub language: Option<String>,
    /// With timestamps: the text split into timed segments (seconds from the start of the audio).
    pub segments: Vec<TimedText>,
}

#[derive(Clone, Debug)]
pub struct TimedText {
    pub start: f32,
    pub end: f32,
    pub text: String,
}

/// Seconds per Whisper timestamp token.
const TS_STEP: f32 = 0.02;

/// How the spoken language is chosen.
#[derive(Clone, Debug)]
pub enum LanguageMode {
    /// Always this language (e.g. "en").
    Fixed(String),
    /// Detect per chunk, choosing only among these codes (empty = any language).
    Auto(Vec<String>),
}

#[derive(Clone, Debug)]
pub struct DecodeOptions {
    pub language: LanguageMode,
    /// Output English regardless of the spoken language (Whisper's translate task).
    pub translate: bool,
    /// Vocabulary/style hint given to the model as "previous text" (names, jargon, slang).
    pub prompt: Option<String>,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self { language: LanguageMode::Fixed("en".into()), translate: false, prompt: None }
    }
}

/// Every language code Whisper knows (in token order).
pub const WHISPER_LANGUAGES: &[&str] = &[
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it", "id", "hi",
    "fi", "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no", "th", "ur", "hr", "bg", "lt", "la",
    "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn", "et", "mk", "br", "eu", "is", "hy",
    "ne", "mn", "bs", "kk", "sq", "sw", "gl", "mr", "pa", "si", "km", "sn", "yo", "so", "af", "oc", "ka", "be",
    "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo", "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl",
    "mg", "as", "tt", "haw", "ln", "ha", "ba", "jw", "su", "yue",
];

pub struct Transcriber {
    model: Whisper,
    tokenizer: Tokenizer,
    config: Config,
    filters: Vec<f32>,
    device: Device,
    suppress: Tensor,
    suppress_base: Vec<bool>,
    sot: u32,
    eot: u32,
    no_timestamps: u32,
    no_speech: Option<u32>,
    /// Fixed language token, or candidates for per-chunk detection.
    language: Option<(u32, String)>,
    candidates: Vec<(u32, String)>,
    /// Task token (multilingual models only; English-only models are trained without one).
    task: Option<u32>,
    /// Vocabulary prompt tokens (without <|startofprev|>).
    prompt: Vec<u32>,
    prompt_text: String,
    sop: u32,
}

fn token_id(t: &Tokenizer, s: &str) -> Result<u32> {
    t.token_to_id(s).with_context(|| format!("token {s} not in vocabulary"))
}

impl Transcriber {
    pub fn load(spec: &ModelSpec, files: &ModelFiles, opts: &DecodeOptions) -> Result<Self> {
        let device = Device::Cpu;
        let config: Config = serde_json::from_str(&std::fs::read_to_string(&files.config)?)?;
        let tokenizer = Tokenizer::from_file(&files.tokenizer).map_err(anyhow::Error::msg)?;
        // SAFETY: the file was verified against its pinned SHA-256 and validated structurally
        // just before this call; memory mapping is only unsafe if the file changes while mapped.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[&files.weights], m::DTYPE, &device)? };
        let model = Whisper::load(&vb, config.clone())?;
        let filters = mel_filterbank(m::SAMPLE_RATE as f64, m::N_FFT, config.num_mel_bins, 0.0, 8000.0);

        let no_timestamps = token_id(&tokenizer, m::NO_TIMESTAMPS_TOKEN)?;
        let suppress: Vec<f32> = (0..config.vocab_size as u32)
            .map(|i| {
                if config.suppress_tokens.contains(&i) || i > no_timestamps {
                    f32::NEG_INFINITY
                } else {
                    0.0
                }
            })
            .collect();
        let suppress = Tensor::new(suppress.as_slice(), &device)?;
        let suppress_base: Vec<bool> = (0..config.vocab_size as u32).map(|i| config.suppress_tokens.contains(&i)).collect();
        let lang_tok = |code: &str| -> Result<(u32, String)> {
            let id = tokenizer
                .token_to_id(&format!("<|{code}|>"))
                .with_context(|| format!("unsupported language '{code}' (use codes like en, zh, ms, ta)"))?;
            Ok((id, code.to_string()))
        };
        let (language, candidates) = if spec.multilingual {
            match &opts.language {
                LanguageMode::Fixed(code) => (Some(lang_tok(code)?), vec![]),
                LanguageMode::Auto(codes) => {
                    let codes: Vec<&str> = if codes.is_empty() {
                        WHISPER_LANGUAGES.to_vec()
                    } else {
                        codes.iter().map(|c| c.as_str()).collect()
                    };
                    let mut c = Vec::new();
                    for code in codes {
                        // a model may lack the newest language tokens; skip those when auto-detecting all
                        match lang_tok(code) {
                            Ok(t) => c.push(t),
                            Err(e) if matches!(opts.language, LanguageMode::Auto(ref v) if !v.is_empty()) => return Err(e),
                            Err(_) => {}
                        }
                    }
                    (None, c)
                }
            }
        } else {
            match &opts.language {
                LanguageMode::Fixed(code) if code != "en" => {
                    bail!("model {} is English-only; use a multilingual model (e.g. large-v3-turbo) for '{code}'", spec.name)
                }
                LanguageMode::Auto(codes) if codes.iter().any(|c| c != "en") => bail!(
                    "model {} is English-only and can't detect other languages; use a multilingual model (e.g. large-v3-turbo)",
                    spec.name
                ),
                _ => {}
            }
            if opts.translate {
                bail!("--translate needs a multilingual model (e.g. large-v3-turbo)");
            }
            (None, vec![])
        };
        let task = if spec.multilingual {
            Some(token_id(&tokenizer, if opts.translate { m::TRANSLATE_TOKEN } else { m::TRANSCRIBE_TOKEN })?)
        } else {
            None
        };
        // Prompt: "<|startofprev|> text" before the start-of-transcript token. Whisper allows
        // up to half its context; keep the end of the prompt if it is longer.
        let sop = token_id(&tokenizer, "<|startofprev|>")?;
        let (prompt, prompt_text) = match opts.prompt.as_deref().map(str::trim).filter(|p| !p.is_empty()) {
            Some(p) => {
                let ids = tokenizer.encode(format!(" {p}"), false).map_err(anyhow::Error::msg)?.get_ids().to_vec();
                (ids, p.to_lowercase())
            }
            None => (vec![], String::new()),
        };
        let no_speech = m::NO_SPEECH_TOKENS.iter().find_map(|t| tokenizer.token_to_id(t));
        Ok(Self {
            candidates,
            task,
            prompt,
            prompt_text,
            sop,
            sot: token_id(&tokenizer, m::SOT_TOKEN)?,
            eot: token_id(&tokenizer, m::EOT_TOKEN)?,
            no_timestamps,
            no_speech,
            language,
            model,
            tokenizer,
            config,
            filters,
            device,
            suppress,
            suppress_base,
        })
    }

    /// Transcribe up to 30 s of 16 kHz mono audio.
    /// Transcribe up to 30 s of 16 kHz mono audio. With `timestamps`, Whisper also marks where
    /// each phrase starts and ends (used to split one chunk between several speakers).
    /// `context`: text spoken just before this audio (helps with names, terms and sentences
    /// cut at the start).
    pub fn transcribe_timed(&mut self, pcm: &[f32], timestamps: bool, context: Option<&str>) -> Result<Transcript> {
        self.decode(pcm, timestamps, context)
    }

    pub fn transcribe(&mut self, pcm: &[f32]) -> Result<Transcript> {
        self.decode(pcm, false, None)
    }

    fn decode(&mut self, pcm: &[f32], timestamps: bool, context: Option<&str>) -> Result<Transcript> {
        let pcm = &pcm[..pcm.len().min(m::N_SAMPLES)];
        let mel = audio::pcm_to_mel(&self.config, pcm, &self.filters);
        let n_mels = self.config.num_mel_bins;
        let frames = mel.len() / n_mels;
        let mel = Tensor::from_vec(mel, (1, n_mels, frames), &self.device)?;
        let mel = mel.narrow(2, 0, frames.min(m::N_FRAMES))?;
        let features = self.model.encoder.forward(&mel, true)?;

        let language = match &self.language {
            Some(l) => Some(l.clone()),
            None if !self.candidates.is_empty() => Some(self.detect_language(&features)?),
            None => None,
        };
        let mut prev = self.prompt.clone();
        let context = context.map(str::trim).filter(|c| !c.is_empty());
        if let Some(c) = context {
            prev.extend(self.tokenizer.encode(format!(" {c}"), false).map_err(anyhow::Error::msg)?.get_ids());
        }
        // Whisper allows up to half its context for previous text; keep the most recent part.
        let max = self.config.max_target_positions / 2 - 1;
        let prev = &prev[prev.len().saturating_sub(max)..];
        let mut tokens = Vec::with_capacity(prev.len() + 8);
        if !prev.is_empty() {
            tokens.push(self.sop);
            tokens.extend_from_slice(prev);
        }
        let sot_pos = tokens.len();
        tokens.push(self.sot);
        if let Some((id, _)) = &language {
            tokens.push(*id);
        }
        tokens.extend(self.task);
        if !timestamps {
            tokens.push(self.no_timestamps);
        }
        let prompt_len = tokens.len();
        let ts_begin = self.no_timestamps + 1;
        let ts_max = ts_begin + (pcm.len() as f32 / 16_000.0 / TS_STEP).ceil() as u32;
        let max_new = (self.config.max_target_positions / 2).min(224);
        let mut sum_logprob = 0f64;
        let mut no_speech_prob = 0f32;

        for i in 0..max_new {
            let t = Tensor::new(tokens.as_slice(), &self.device)?.unsqueeze(0)?;
            let ys = self.model.decoder.forward(&t, &features, i == 0)?;
            if i == 0
                && let Some(ns) = self.no_speech {
                    let logits = self.model.decoder.final_linear(&ys.i((..1, sot_pos..sot_pos + 1))?)?.i(0)?.i(0)?;
                    no_speech_prob = softmax(&logits, 0)?.i(ns as usize)?.to_scalar::<f32>()?;
                }
            let (_, seq_len, _) = ys.dims3()?;
            let logits = self.model.decoder.final_linear(&ys.i((..1, seq_len - 1..))?)?.i(0)?.i(0)?;
            let (next, lp) = if timestamps {
                let mut l: Vec<f32> = logits.to_dtype(DType::F32)?.to_vec1()?;
                self.timestamp_rules(&mut l, &tokens[prompt_len..], ts_begin, ts_max);
                pick(&l)
            } else {
                let logits = logits.broadcast_add(&self.suppress)?;
                let next = logits.argmax(D::Minus1)?.to_scalar::<u32>()?;
                let lp = candle_nn::ops::log_softmax(&logits, D::Minus1)?
                    .i(next as usize)?
                    .to_dtype(DType::F32)?
                    .to_scalar::<f32>()?;
                (next, lp)
            };
            if next == self.eot {
                break;
            }
            sum_logprob += lp as f64;
            tokens.push(next);
            if let Some(cut) = repetition_cut(&tokens[prompt_len..]) {
                tokens.truncate(prompt_len + cut);
                break;
            }
        }
        let generated = &tokens[prompt_len..];
        if timestamps {
            crate::log::debug(format!("  tokens: {generated:?} (ts_begin {ts_begin}, eot {})", self.eot));
        }
        let segments = if timestamps { self.split_timed(generated, ts_begin, pcm.len())? } else { vec![] };
        let text_tokens: Vec<u32> = generated.iter().copied().filter(|&t| t < ts_begin).collect();
        let mut text = self.tokenizer.decode(&text_tokens, true).map_err(anyhow::Error::msg)?.trim().to_string();
        // On silence/noise a prompted model sometimes just repeats (part of) the prompt.
        let norm = text.to_lowercase();
        // Only long verbatim copies count: real speech can share a short phrase with the prompt.
        let core = norm.trim_end_matches(['.', '!', '?']);
        let echoes = |p: &str| !p.is_empty() && p.contains(core);
        if norm.split_whitespace().count() >= 12
            && (echoes(&self.prompt_text) || context.is_some_and(|c| echoes(&c.to_lowercase())))
        {
            text.clear();
        }
        // Drop YouTube-caption phrases ("Thanks for watching!", "Please subscribe") the model adds
        // on silence or at the end of a chunk.
        let text = strip_outro(&text);
        let segments: Vec<TimedText> = segments
            .into_iter()
            .filter_map(|mut s| {
                s.text = strip_outro(&s.text);
                (!s.text.is_empty()).then_some(s)
            })
            .collect();
        Ok(Transcript {
            language: language.map(|(_, code)| code),
            segments: if text.is_empty() { vec![] } else { segments },
            text,
            no_speech_prob,
            avg_logprob: if generated.is_empty() { 0.0 } else { (sum_logprob / generated.len() as f64) as f32 },
        })
    }
}

/// Give each timed phrase to the span (start, end in seconds) it overlaps most; a phrase that
/// overlaps none goes to the first span ending after it starts. Returns the texts per span.
pub fn distribute(spans: &[(f32, f32)], phrases: &[TimedText]) -> Vec<Vec<String>> {
    let mut out = vec![Vec::new(); spans.len()];
    if spans.is_empty() {
        return out;
    }
    for ph in phrases {
        let best = spans
            .iter()
            .enumerate()
            .map(|(i, &(a, b))| (i, (ph.end.min(b) - ph.start.max(a)).max(0.0)))
            .max_by(|x, y| x.1.total_cmp(&y.1).then(y.0.cmp(&x.0)))
            .map(|(i, ov)| if ov > 0.0 { i } else { spans.iter().position(|&(_, b)| ph.start < b).unwrap_or(spans.len() - 1) })
            .unwrap_or(0);
        out[best].push(ph.text.clone());
    }
    out
}

/// Greedy choice: (token, log-probability).
fn pick(logits: &[f32]) -> (u32, f32) {
    let (best, &max) = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap_or((0, &0.0));
    let lse = max + logits.iter().map(|&v| (v - max).exp()).sum::<f32>().ln();
    (best as u32, max - lse)
}

impl Transcriber {
    /// OpenAI's timestamp rules: start with a timestamp (within the first second), timestamps
    /// come in start/end pairs and never go backwards or past the end of the audio, and a
    /// timestamp is forced when its total probability beats every single text token.
    fn timestamp_rules(&self, l: &mut [f32], seq: &[u32], ts_begin: u32, ts_max: u32) {
        let neg = f32::NEG_INFINITY;
        let tb = ts_begin as usize;
        for (i, v) in l.iter_mut().enumerate() {
            if self.suppress_base.get(i).copied().unwrap_or(false) || i == self.no_timestamps as usize || i > ts_max as usize {
                *v = neg;
            }
        }
        let is_ts = |t: u32| t >= ts_begin;
        let last_ts = seq.last().is_some_and(|&t| is_ts(t));
        let pen_ts = seq.len() < 2 || is_ts(seq[seq.len() - 2]);
        if seq.is_empty() {
            // must open with a timestamp no later than 1 s
            l[..tb].iter_mut().for_each(|v| *v = neg);
            l.iter_mut().skip(tb + 51).for_each(|v| *v = neg);
            return;
        }
        if last_ts {
            if pen_ts {
                l[tb..].iter_mut().for_each(|v| *v = neg);
            } else {
                l[..self.eot as usize].iter_mut().for_each(|v| *v = neg);
            }
        }
        if let Some(&t_last) = seq.iter().rev().find(|&&t| is_ts(t)) {
            let min = if last_ts && !pen_ts { t_last } else { t_last + 1 };
            let end = (min as usize).min(l.len());
            l[tb..end].iter_mut().for_each(|v| *v = neg);
        }
        let max = l.iter().copied().fold(neg, f32::max);
        if max == neg {
            return;
        }
        let lse = max + l.iter().map(|&v| (v - max).exp()).sum::<f32>().ln();
        let ts_mass = l[tb..].iter().map(|&v| (v - lse).exp()).sum::<f32>().ln();
        let text_max = l[..tb].iter().copied().fold(neg, f32::max) - lse;
        if ts_mass > text_max {
            l[..tb].iter_mut().for_each(|v| *v = neg);
        }
    }

    /// Turn "<|t0|> text <|t1|><|t1|> text <|t2|>" into timed segments.
    fn split_timed(&self, generated: &[u32], ts_begin: u32, n_samples: usize) -> Result<Vec<TimedText>> {
        let mut out = Vec::new();
        let mut start: Option<f32> = None;
        let mut buf: Vec<u32> = Vec::new();
        let flush = |start: f32, end: f32, buf: &mut Vec<u32>, out: &mut Vec<TimedText>| -> Result<()> {
            let text = self.tokenizer.decode(buf, true).map_err(anyhow::Error::msg)?.trim().to_string();
            buf.clear();
            if !text.is_empty() {
                out.push(TimedText { start, end: end.max(start), text });
            }
            Ok(())
        };
        for &t in generated {
            if t >= ts_begin {
                let time = (t - ts_begin) as f32 * TS_STEP;
                match start {
                    None => start = Some(time),
                    Some(s) => {
                        flush(s, time, &mut buf, &mut out)?;
                        start = None;
                    }
                }
            } else {
                if start.is_none() {
                    start = Some(out.last().map(|s| s.end).unwrap_or(0.0));
                }
                buf.push(t);
            }
        }
        if let Some(s) = start {
            flush(s, n_samples as f32 / 16_000.0, &mut buf, &mut out)?;
        }
        Ok(out)
    }

    /// Pick the most likely language among the allowed candidates for this chunk.
    fn detect_language(&mut self, features: &Tensor) -> Result<(u32, String)> {
        let t = Tensor::new(&[self.sot], &self.device)?.unsqueeze(0)?;
        let ys = self.model.decoder.forward(&t, features, true)?;
        let logits: Vec<f32> = self.model.decoder.final_linear(&ys.i((..1, 0..1))?)?.i(0)?.i(0)?.to_vec1()?;
        self.candidates
            .iter()
            .max_by(|a, b| logits[a.0 as usize].total_cmp(&logits[b.0 as usize]))
            .cloned()
            .context("no candidate languages")
    }
}

/// Detect a decoding loop (the same n-gram repeated 4 times at the end). Returns the length
/// to keep (one copy of the repeated n-gram).
fn repetition_cut(generated: &[u32]) -> Option<usize> {
    for n in 1..=12 {
        let reps = if n == 1 { 8 } else { 4 };
        if generated.len() < n * reps {
            continue;
        }
        let tail = &generated[generated.len() - n..];
        if (1..reps).all(|r| &generated[generated.len() - (r + 1) * n..generated.len() - r * n] == tail) {
            return Some(generated.len() - (reps - 1) * n);
        }
    }
    None
}

/// How sure the model was of a transcript, 0..1 (its average token probability).
pub fn confidence(t: &Transcript) -> f32 {
    t.avg_logprob.exp().clamp(0.0, 1.0)
}

/// Is this sentence a YouTube-video phrase rather than speech (Whisper learned these from captions)?
fn is_outro(sentence: &str) -> bool {
    let l = sentence.to_lowercase();
    let l = l.trim_matches(|c: char| !c.is_alphanumeric());
    if l.is_empty() || l.split_whitespace().count() > 14 {
        return false;
    }
    const PHRASES: [&str; 14] = [
        "thanks for watching",
        "thank you for watching",
        "thank you so much for watching",
        "thanks so much for watching",
        "see you in the next video",
        "see you next video",
        "see you in the next one",
        "like and subscribe",
        "don't forget to subscribe",
        "subscribe to my channel",
        "subscribe to the channel",
        "hit the bell",
        "amara.org",
        "subtitles by",
    ];
    PHRASES.iter().any(|p| l.contains(p))
        || (l.contains("subscribe") && (l.contains("please") || l.contains("channel") || l.contains("like")))
        || l.starts_with("captions by")
        || l.starts_with("transcribed by")
}

/// Remove YouTube-style sentences from a transcript, keeping everything else as it was.
pub fn strip_outro(text: &str) -> String {
    let mut out = String::new();
    let mut start = 0;
    let b = text.as_bytes();
    for (i, c) in text.char_indices() {
        let end_of_sentence = matches!(c, '.' | '!' | '?') && b.get(i + 1).is_none_or(|n| n.is_ascii_whitespace());
        if end_of_sentence || i + c.len_utf8() == text.len() {
            let sentence = &text[start..i + c.len_utf8()];
            if !is_outro(sentence) {
                out.push_str(sentence);
            }
            start = i + c.len_utf8();
        }
    }
    out.trim().split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Heuristic filter for Whisper hallucinations on silence / noise.
pub fn is_hallucination(t: &Transcript) -> bool {
    let txt = t.text.trim();
    if txt.is_empty() {
        return true;
    }
    if t.no_speech_prob > 0.6 && t.avg_logprob < -0.7 {
        return true;
    }
    let l = txt.to_lowercase();
    let junk = ["[blank_audio]", "(silence)", "[silence]", "[music]", "(music)", "[ silence ]"];
    junk.iter().any(|j| l == *j) || (t.avg_logprob < -1.2 && txt.split_whitespace().count() <= 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_youtube_phrases() {
        assert_eq!(strip_outro("Thanks for watching!"), "");
        assert_eq!(strip_outro("So that's the NPV rule. Thank you for watching. Please subscribe!"), "So that's the NPV rule.");
        assert_eq!(strip_outro("Subtitles by the Amara.org community"), "");
        assert_eq!(strip_outro("Thank you, everyone. See you next week."), "Thank you, everyone. See you next week.");
        assert_eq!(strip_outro("The cost is 3.5 million. Any questions?"), "The cost is 3.5 million. Any questions?");
    }

    #[test]
    fn repetition_detection() {
        assert_eq!(repetition_cut(&[1, 2, 3, 4]), None);
        let g = [9, 1, 2, 1, 2, 1, 2, 1, 2];
        assert_eq!(repetition_cut(&g), Some(3));
    }
}
