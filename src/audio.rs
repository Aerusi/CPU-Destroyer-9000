//! Microphone capture (cpal), resampling to 16 kHz mono, and WAV file helpers.

use anyhow::{Context, Result, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::path::Path;
use std::sync::mpsc::Sender;

pub const TARGET_RATE: u32 = 16_000;

/// Band-limited (windowed-sinc) streaming resampler for mono audio.
pub struct Resampler {
    step: f64, // input samples per output sample
    cutoff: f64,
    half: i64,
    buf: Vec<f32>,
    buf_start: i64,
    next_t: f64,
    passthrough: bool,
}

impl Resampler {
    pub fn new(in_rate: u32, out_rate: u32) -> Self {
        let step = in_rate as f64 / out_rate as f64;
        Self {
            step,
            cutoff: (1.0 / step).min(1.0) * 0.92,
            half: 24,
            buf: Vec::new(),
            buf_start: 0,
            next_t: 0.0,
            passthrough: in_rate == out_rate,
        }
    }

    pub fn process(&mut self, input: &[f32]) -> Vec<f32> {
        if self.passthrough {
            return input.to_vec();
        }
        self.buf.extend_from_slice(input);
        let mut out = Vec::with_capacity((input.len() as f64 / self.step) as usize + 2);
        let end = self.buf_start + self.buf.len() as i64;
        loop {
            let center = self.next_t.floor() as i64;
            if center + self.half >= end {
                break;
            }
            let mut acc = 0.0f64;
            for k in (center - self.half + 1)..=(center + self.half) {
                let idx = k - self.buf_start;
                if idx < 0 {
                    continue;
                }
                let d = self.next_t - k as f64;
                acc += self.buf[idx as usize] as f64 * self.kernel(d);
            }
            out.push(acc as f32);
            self.next_t += self.step;
        }
        let keep_from = self.next_t.floor() as i64 - self.half;
        if keep_from > self.buf_start {
            let n = ((keep_from - self.buf_start) as usize).min(self.buf.len());
            self.buf.drain(..n);
            self.buf_start += n as i64;
        }
        out
    }

    /// Flush remaining samples (pads with zeros).
    pub fn finish(&mut self) -> Vec<f32> {
        if self.passthrough {
            return Vec::new();
        }
        let pad = vec![0.0; self.half as usize + 1];
        self.process(&pad)
    }

    fn kernel(&self, d: f64) -> f64 {
        let h = self.half as f64;
        if d.abs() >= h {
            return 0.0;
        }
        let x = self.cutoff * d;
        let sinc = if x.abs() < 1e-9 {
            1.0
        } else {
            (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x)
        };
        let r = d / h; // -1..1
        let w = 0.42
            + 0.5 * (std::f64::consts::PI * r).cos()
            + 0.08 * (2.0 * std::f64::consts::PI * r).cos();
        self.cutoff * sinc * w
    }
}

pub fn resample_all(input: &[f32], in_rate: u32) -> Vec<f32> {
    let mut r = Resampler::new(in_rate, TARGET_RATE);
    let mut out = r.process(input);
    out.extend(r.finish());
    let expected = (input.len() as f64 * TARGET_RATE as f64 / in_rate as f64).round() as usize;
    out.truncate(expected);
    out
}

/// Read a WAV file as 16 kHz mono f32.
/// Read any audio file as 16 kHz mono: WAV directly; m4a/mp3/wma/aac/... (e.g. Windows Sound
/// Recorder files) through Windows' own decoders (Media Foundation).
pub fn read_wav_16k(path: &Path) -> Result<Vec<f32>> {
    let is_wav = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("wav"));
    if !is_wav {
        return read_with_media_foundation(path);
    }
    read_wav_file(path)
}

fn read_with_media_foundation(path: &Path) -> Result<Vec<f32>> {
    use windows::Win32::Media::MediaFoundation::*;
    use windows::core::HSTRING;
    let abs = std::fs::canonicalize(path).with_context(|| format!("opening {}", path.display()))?;
    let url = HSTRING::from(abs.to_string_lossy().trim_start_matches(r"\\?\").to_string());
    let stream = MF_SOURCE_READER_FIRST_AUDIO_STREAM.0 as u32;
    unsafe {
        let _ = windows::Win32::System::Com::CoInitializeEx(None, windows::Win32::System::Com::COINIT_MULTITHREADED);
        MFStartup(MF_VERSION, MFSTARTUP_FULL)?;
        let result = (|| -> Result<Vec<f32>> {
            let reader = MFCreateSourceReaderFromURL(&url, None)
                .with_context(|| format!("Windows can't decode {} (unsupported audio format?)", path.display()))?;
            reader.SetStreamSelection(MF_SOURCE_READER_ALL_STREAMS.0 as u32, false)?;
            reader.SetStreamSelection(stream, true)?;
            let want = MFCreateMediaType()?;
            want.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Audio)?;
            want.SetGUID(&MF_MT_SUBTYPE, &MFAudioFormat_Float)?;
            reader.SetCurrentMediaType(stream, None, &want)?;
            let got = reader.GetCurrentMediaType(stream)?;
            let rate = got.GetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND)?;
            let channels = got.GetUINT32(&MF_MT_AUDIO_NUM_CHANNELS)?.max(1) as usize;
            let mut rs = Resampler::new(rate, TARGET_RATE);
            let mut out = Vec::new();
            loop {
                let mut flags = 0u32;
                let mut sample: Option<IMFSample> = None;
                reader.ReadSample(stream, 0, None, Some(&mut flags), None, Some(&mut sample))?;
                if let Some(sample) = sample {
                    let buf = sample.ConvertToContiguousBuffer()?;
                    let mut ptr = std::ptr::null_mut();
                    let mut len = 0u32;
                    buf.Lock(&mut ptr, None, Some(&mut len))?;
                    let data = std::slice::from_raw_parts(ptr as *const f32, len as usize / 4);
                    let mono: Vec<f32> = data
                        .chunks(channels)
                        .map(|c| {
                            let v = c.iter().sum::<f32>() / channels as f32;
                            if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 }
                        })
                        .collect();
                    buf.Unlock()?;
                    out.extend(rs.process(&mono));
                }
                if flags & MF_SOURCE_READERF_ENDOFSTREAM.0 as u32 != 0 {
                    break;
                }
            }
            out.extend(rs.finish());
            Ok(out)
        })();
        let _ = MFShutdown();
        result
    }
}

fn read_wav_file(path: &Path) -> Result<Vec<f32>> {
    let mut reader =
        hound::WavReader::open(path).with_context(|| format!("opening {}", path.display()))?;
    let spec = reader.spec();
    let ch = spec.channels.max(1) as usize;
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|v| v as f32 * scale))
                .collect::<Result<_, _>>()?
        }
    };
    let mono: Vec<f32> = samples
        .chunks(ch)
        .map(|c| c.iter().sum::<f32>() / ch as f32)
        .collect();
    Ok(resample_all(&mono, spec.sample_rate))
}

pub fn wav_spec() -> hound::WavSpec {
    hound::WavSpec {
        channels: 1,
        sample_rate: TARGET_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    }
}

pub fn device_name(d: &cpal::Device) -> String {
    d.description()
        .map(|x| x.name().to_string())
        .unwrap_or_else(|_| "<unknown>".into())
}

pub fn list_input_devices() -> Result<Vec<(String, bool)>> {
    let host = cpal::default_host();
    let default = host.default_input_device().map(|d| device_name(&d));
    let mut out = Vec::new();
    for d in host.input_devices()? {
        let n = device_name(&d);
        let is_default = default.as_deref() == Some(n.as_str());
        out.push((n, is_default));
    }
    Ok(out)
}

/// A running microphone capture. Mono f32 chunks at the device rate are sent on the channel.
pub struct Mic {
    _stream: Option<cpal::Stream>,
    _feeder: Option<StopOnDrop>,
    pub sample_rate: u32,
    pub name: String,
}

struct StopOnDrop(std::sync::Arc<std::sync::atomic::AtomicBool>);
impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.0.store(true, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Testing aid: with VOXLOG_TEST_INPUT=<file.wav> the "microphone" plays that file in real
/// time (VOXLOG_TEST_SPEED=N plays N times faster, VOXLOG_TEST_LOOPS=N repeats it), so the
/// whole live pipeline can be exercised without a real microphone.
fn open_test_input(path: &str, tx: Sender<Vec<f32>>) -> Result<Mic> {
    let mut pcm = read_wav_16k(Path::new(path))?;
    // VOXLOG_TEST_START / VOXLOG_TEST_SECS: play only part of the file
    let secs = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f64>().ok());
    if let Some(st) = secs("VOXLOG_TEST_START") {
        pcm.drain(..((st * TARGET_RATE as f64) as usize).min(pcm.len()));
    }
    if let Some(len) = secs("VOXLOG_TEST_SECS") {
        pcm.truncate((len * TARGET_RATE as f64) as usize);
    }
    let speed: f64 = std::env::var("VOXLOG_TEST_SPEED").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0);
    let loops: usize = std::env::var("VOXLOG_TEST_LOOPS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop2 = stop.clone();
    std::thread::spawn(move || {
        let start = std::time::Instant::now();
        let mut sent = 0usize;
        'outer: for _ in 0..loops {
            for c in pcm.chunks(160) {
                if stop2.load(std::sync::atomic::Ordering::SeqCst) || tx.send(c.to_vec()).is_err() {
                    break 'outer;
                }
                sent += c.len();
                let due = std::time::Duration::from_secs_f64(sent as f64 / TARGET_RATE as f64 / speed);
                if let Some(wait) = due.checked_sub(start.elapsed()) {
                    std::thread::sleep(wait);
                }
            }
        }
    });
    Ok(Mic { _stream: None, _feeder: Some(StopOnDrop(stop)), sample_rate: TARGET_RATE, name: format!("test input {path}") })
}

pub fn open_mic(device_query: Option<&str>, tx: Sender<Vec<f32>>) -> Result<Mic> {
    if let Ok(p) = std::env::var("VOXLOG_TEST_INPUT") {
        return open_test_input(&p, tx);
    }
    let host = cpal::default_host();
    let device = match device_query {
        None => host
            .default_input_device()
            .context("no default input device (microphone) found")?,
        Some(q) => {
            let ql = q.to_lowercase();
            host.input_devices()?
                .find(|d| device_name(d).to_lowercase().contains(&ql))
                .with_context(|| format!("no input device matching '{q}' (see `cpu-destroyer-9000 devices`)"))?
        }
    };
    let name = device_name(&device);
    let supported = device.default_input_config()?;
    let config = supported.config();
    let channels = config.channels as usize;
    let sample_rate = config.sample_rate;
    let err_fn = |e: cpal::Error| {
        // Occasional buffer under/overruns (common when a stream starts) are harmless.
        let msg = e.to_string();
        if !msg.contains("underrun or overrun") {
            eprintln!("audio stream error: {msg}");
        }
    };

    macro_rules! build {
        ($t:ty, $conv:expr) => {{
            let tx = tx.clone();
            device.build_input_stream::<$t, _, _>(
                config.clone(),
                move |data: &[$t], _| {
                    let conv = $conv;
                    let mono: Vec<f32> = data
                        .chunks(channels)
                        .map(|c| {
                            let v = c.iter().map(|&s| conv(s)).sum::<f32>() / channels as f32;
                            // drivers can glitch; never let NaN/inf into the pipeline
                            if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 }
                        })
                        .collect();
                    let _ = tx.send(mono);
                },
                err_fn,
                None,
            )?
        }};
    }

    let stream = match supported.sample_format() {
        cpal::SampleFormat::F32 => build!(f32, |s: f32| s),
        cpal::SampleFormat::F64 => build!(f64, |s: f64| s as f32),
        cpal::SampleFormat::I16 => build!(i16, |s: i16| s as f32 / 32768.0),
        cpal::SampleFormat::I32 => build!(i32, |s: i32| s as f32 / 2147483648.0),
        cpal::SampleFormat::U16 => build!(u16, |s: u16| (s as f32 - 32768.0) / 32768.0),
        cpal::SampleFormat::U8 => build!(u8, |s: u8| (s as f32 - 128.0) / 128.0),
        f => bail!("unsupported sample format {f:?}"),
    };
    stream.play()?;
    Ok(Mic {
        _stream: Some(stream),
        _feeder: None,
        sample_rate,
        name,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(freq: f32, rate: u32, secs: f32) -> Vec<f32> {
        (0..(rate as f32 * secs) as usize)
            .map(|i| (2.0 * std::f32::consts::PI * freq * i as f32 / rate as f32).sin())
            .collect()
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt()
    }

    #[test]
    fn resample_keeps_passband_and_length() {
        let x = tone(440.0, 48_000, 1.0);
        let y = resample_all(&x, 48_000);
        assert_eq!(y.len(), 16_000);
        let r = rms(&y[1000..15000]);
        assert!((r - 0.7071).abs() < 0.02, "rms {r}");
    }

    #[test]
    fn resample_rejects_above_nyquist() {
        let x = tone(12_000.0, 48_000, 1.0);
        let y = resample_all(&x, 48_000);
        assert!(rms(&y[1000..15000]) < 0.02);
    }

    #[test]
    fn streaming_matches_batch() {
        let x = tone(300.0, 44_100, 0.5);
        let batch = resample_all(&x, 44_100);
        let mut r = Resampler::new(44_100, 16_000);
        let mut s = Vec::new();
        for c in x.chunks(441) {
            s.extend(r.process(c));
        }
        s.extend(r.finish());
        s.truncate(batch.len());
        for (a, b) in batch.iter().zip(&s) {
            assert!((a - b).abs() < 1e-5);
        }
    }
}
