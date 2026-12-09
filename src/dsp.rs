//! Shared DSP helpers.

fn hz_to_mel(f: f64) -> f64 {
    // Slaney mel scale (librosa default, used by Whisper's filters).
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if f >= min_log_hz {
        min_log_mel + (f / min_log_hz).ln() / logstep
    } else {
        f / f_sp
    }
}

fn mel_to_hz(m: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    if m >= min_log_mel {
        min_log_hz * (logstep * (m - min_log_mel)).exp()
    } else {
        m * f_sp
    }
}

/// Slaney-normalised mel filterbank, identical to `librosa.filters.mel(sr, n_fft, n_mels,
/// fmin, fmax)`. Row-major `[n_mels][n_fft/2 + 1]`.
pub fn mel_filterbank(sr: f64, n_fft: usize, n_mels: usize, fmin: f64, fmax: f64) -> Vec<f32> {
    let n_freq = n_fft / 2 + 1;
    let fft_freqs: Vec<f64> = (0..n_freq).map(|k| k as f64 * sr / n_fft as f64).collect();
    let (mmin, mmax) = (hz_to_mel(fmin), hz_to_mel(fmax));
    let hz: Vec<f64> = (0..n_mels + 2)
        .map(|i| mel_to_hz(mmin + (mmax - mmin) * i as f64 / (n_mels + 1) as f64))
        .collect();
    let mut w = vec![0f32; n_mels * n_freq];
    for i in 0..n_mels {
        let enorm = 2.0 / (hz[i + 2] - hz[i]);
        for (k, &f) in fft_freqs.iter().enumerate() {
            let lower = (f - hz[i]) / (hz[i + 1] - hz[i]);
            let upper = (hz[i + 2] - f) / (hz[i + 2] - hz[i + 1]);
            let v = lower.min(upper).max(0.0);
            w[i * n_freq + k] = (v * enorm) as f32;
        }
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mel_scale_roundtrip() {
        for f in [0.0, 300.0, 999.0, 1000.0, 4000.0, 8000.0] {
            assert!((mel_to_hz(hz_to_mel(f)) - f).abs() < 1e-6);
        }
    }

    #[test]
    fn whisper_filterbank_shape() {
        let w = mel_filterbank(16000.0, 400, 80, 0.0, 8000.0);
        assert_eq!(w.len(), 80 * 201);
        // Every filter has some support and the first filter peaks at a low bin.
        for i in 0..80 {
            assert!(w[i * 201..(i + 1) * 201].iter().any(|&v| v > 0.0), "filter {i} empty");
        }
        // Known value from librosa: filters[0][1] ≈ 0.02486259
        assert!((w[1] - 0.024_862_59).abs() < 1e-5, "{}", w[1]);
    }
}
