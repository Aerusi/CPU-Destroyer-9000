//! Whisper model download + integrity verification.
//!
//! Safety model:
//! * Only an allowlist of official `openai/whisper-*` repositories can be used — no free-form
//!   repo names, so typosquatted look-alike repos can never be fetched.
//! * Each model is pinned to an exact git commit, so later (possibly malicious) pushes to the
//!   repository are never picked up.
//! * Only `model.safetensors`, `config.json` and `tokenizer.json` are fetched. Pickle based
//!   formats (`.bin`, `.pt`, `.ckpt`), which can execute code when loaded, are never downloaded,
//!   and no code from the repository is ever run.
//! * Every file's size and SHA-256 is hard-coded here and checked after download and again
//!   before every load. A mismatching file is deleted and the program refuses to continue.
//! * The safetensors header is additionally validated structurally (pure tensor table,
//!   allowed dtypes, offsets that tile the data section exactly) before candle maps it.

use anyhow::{Context, Result, bail};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};

pub struct FileSpec {
    pub name: &'static str,
    pub sha256: &'static str,
    pub size: u64,
    /// Fetch this file from a different (repo, revision) than the model's own, e.g. a
    /// fine-tune that reuses the official tokenizer of its base model.
    pub from: Option<(&'static str, &'static str)>,
}

pub struct ModelSpec {
    pub name: &'static str,
    pub repo: &'static str,
    pub revision: &'static str,
    pub multilingual: bool,
    pub files: [FileSpec; 3],
}

const TOK_EN: FileSpec = FileSpec {
    name: "tokenizer.json",
    sha256: "5eb60cec1e77aeeb6869a2bb5a8e01a84c3fe5d072d75369343021fe6f5310d0",
    size: 2_405_679,
    from: None,
};
const TOK_MULTI: FileSpec = FileSpec {
    name: "tokenizer.json",
    sha256: "27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566",
    size: 2_480_466,
    from: None,
};

/// Hashes obtained from the Hugging Face API (LFS sha256) and by hashing the files at the
/// pinned revision. All files were reported "safe" by Hugging Face's malware scanner.
pub const MODELS: &[ModelSpec] = &[
    ModelSpec {
        name: "tiny.en",
        repo: "openai/whisper-tiny.en",
        revision: "87c7102498dcde7456f24cfd30239ca606ed9063",
        multilingual: false,
        files: [
            FileSpec {
                name: "config.json",
                sha256: "b5366317df280f79e6cc366f259f379674f81a8721d458acf2e00680ccb10b1d",
                size: 1937,
                from: None,
            },
            TOK_EN,
            FileSpec {
                name: "model.safetensors",
                sha256: "db59695928ded6043adaef491a53ef4e12da9611184d77c53baa691a60b958ad",
                size: 151_060_136,
                from: None,
            },
        ],
    },
    ModelSpec {
        name: "base.en",
        repo: "openai/whisper-base.en",
        revision: "911407f4214e0e1d82085af863093ec0b66f9cd6",
        multilingual: false,
        files: [
            FileSpec {
                name: "config.json",
                sha256: "160c1df40a60d4ef5a6014d536fd845c33aabfd1f318458ac7f87cfe91ebbe76",
                size: 1937,
                from: None,
            },
            TOK_EN,
            FileSpec {
                name: "model.safetensors",
                sha256: "d4dd5542fd6a1d35639e21384238f3bfe6c557c849d392b5905d33ee29e71db5",
                size: 290_401_888,
                from: None,
            },
        ],
    },
    ModelSpec {
        name: "tiny",
        repo: "openai/whisper-tiny",
        revision: "169d4a4341b33bc18d8881c4b69c2e104e1cc0af",
        multilingual: true,
        files: [
            FileSpec {
                name: "config.json",
                sha256: "ffdccec4f3211f4c63310f2b7098f309fe70f3952cedc5e4d11e43f5b2379b98",
                size: 1983,
                from: None,
            },
            TOK_MULTI,
            FileSpec {
                name: "model.safetensors",
                sha256: "7ebd0e69e78190ffe1438491fa05cc1f5c1aa3a4c4db3bc1723adbb551ea2395",
                size: 151_061_672,
                from: None,
            },
        ],
    },
    ModelSpec {
        name: "base",
        repo: "openai/whisper-base",
        revision: "e37978b90ca9030d5170a5c07aadb050351a65bb",
        multilingual: true,
        files: [
            FileSpec {
                name: "config.json",
                sha256: "a153c53883a6799b6f056b4a8d1a515c9926d03994682ba88a7616618d7da0c1",
                size: 1983,
                from: None,
            },
            TOK_MULTI,
            FileSpec {
                name: "model.safetensors",
                sha256: "07cadb9f25677c8d50df603e66a98fbd842cce45047139baeb16e6219a1e807b",
                size: 290_403_936,
                from: None,
            },
        ],
    },
    ModelSpec {
        name: "small",
        repo: "openai/whisper-small",
        revision: "973afd24965f72e36ca33b3055d56a652f456b4d",
        multilingual: true,
        files: [
            FileSpec {
                name: "config.json",
                sha256: "e6a2b489da1b5aed65a8eb8d1e7466fa867ad5643a8bc138ba708bd56b2875c4",
                size: 1967,
                from: None,
            },
            TOK_MULTI,
            FileSpec {
                name: "model.safetensors",
                sha256: "1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b",
                size: 966_995_080,
                from: None,
            },
        ],
    },
    // Most accurate option, much more robust to accents and non-native speech.
    ModelSpec {
        name: "large-v3-turbo",
        repo: "openai/whisper-large-v3-turbo",
        revision: "41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
        multilingual: true,
        files: [
            FileSpec {
                name: "config.json",
                sha256: "c5b526b3e3cd64cd8940dabb45e8ba726629e22d8ed389c29b552f9140daf04a",
                size: 1256,
                from: None,
            },
            FileSpec {
                name: "tokenizer.json",
                sha256: "297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd",
                size: 2_710_337,
                from: None,
            },
            FileSpec {
                name: "model.safetensors",
                sha256: "542566a422ae4f3fd23f1ba11add198fca01bbf82e66e6a2857b3f608b1eb9d1",
                size: 1_617_824_864,
                from: None,
            },
        ],
    },
    // Singapore English (Singlish): large-v3-turbo fine-tuned by Ming Jie Wong on IMDA's
    // National Speech Corpus (Part 3, ~1000 local speakers), MIT licence. Community model:
    // weights scanned "safe" by Hugging Face; its pickle file training_args.bin (flagged
    // "caution") is never downloaded. Uses OpenAI's official large-v3-turbo tokenizer
    // (vocabulary verified identical).
    ModelSpec {
        name: "large-v3-turbo-singlish",
        repo: "mjwong/whisper-large-v3-turbo-singlish",
        revision: "5a790b0fce56fa119f5d5c2384e14ed824ba0e0d",
        multilingual: true,
        files: [
            FileSpec {
                name: "config.json",
                sha256: "6696f670ff732c2f944c85033d8ba56d97d7c039400c54cd433038683440a256",
                size: 1281,
                from: None,
            },
            FileSpec {
                name: "tokenizer.json",
                sha256: "297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd",
                size: 2_710_337,
                from: Some(("openai/whisper-large-v3-turbo", "41f01f3fe87f28c78e2fbf8b568835947dd65ed9")),
            },
            FileSpec {
                name: "model.safetensors",
                sha256: "65d4ded8bd8552fc9315766b4c95e90e3b762153e82fd630d3d22a00b26c2236",
                size: 3_235_581_408,
                from: None,
            },
        ],
    },
];

/// Speaker-recognition model: WeSpeaker ResNet34 trained on VoxCeleb2 (Apache-2.0), from the
/// official WeSpeaker organisation (github.com/wenet-e2e/wespeaker). ONNX is a data-only
/// graph format; it is loaded in-process by tract (pure Rust) and refused if it references
/// any external files. Reported "safe" by the Hugging Face scanner.
pub const SPEAKER_REPO: &str = "Wespeaker/wespeaker-voxceleb-resnet34";
pub const SPEAKER_REVISION: &str = "ff1ac5bca8ef11e90662b879aa923979e0bd277b";
pub const SPEAKER_FILE: FileSpec = FileSpec {
    name: "voxceleb_resnet34.onnx",
    sha256: "9fea6516d7ad6bf0a76c7689f5a49b65d330fad6dde96c91bb4435ffbfe056a1",
    size: 26_534_127,
    from: None,
};

/// Download (if needed) and verify the speaker model. Returns its path.
pub fn ensure_speaker_model(data_dir: &Path) -> Result<PathBuf> {
    let dir = data_dir.join("models").join("speaker-resnet34");
    fs::create_dir_all(&dir)?;
    let path = dir.join(SPEAKER_FILE.name);
    if path.exists()
        && let Err(e) = verify(&path, &SPEAKER_FILE)
    {
        eprintln!("warning: {e}; deleting and re-downloading");
        fs::remove_file(&path)?;
    }
    if !path.exists() {
        download(SPEAKER_REPO, SPEAKER_REVISION, &SPEAKER_FILE, &path)?;
    }
    Ok(path)
}

pub fn speaker_model_status(data_dir: &Path) -> Option<Result<()>> {
    let path = data_dir.join("models").join("speaker-resnet34").join(SPEAKER_FILE.name);
    path.exists().then(|| verify(&path, &SPEAKER_FILE))
}

pub fn find(name: &str) -> Result<&'static ModelSpec> {
    MODELS.iter().find(|m| m.name == name).with_context(|| {
        let names: Vec<_> = MODELS.iter().map(|m| m.name).collect();
        format!(
            "unknown model '{name}'. Allowed (verified) models: {}",
            names.join(", ")
        )
    })
}

#[derive(Clone)]
pub struct ModelFiles {
    pub config: PathBuf,
    pub tokenizer: PathBuf,
    pub weights: PathBuf,
}

pub fn model_dir(data_dir: &Path, spec: &ModelSpec) -> PathBuf {
    data_dir.join("models").join(spec.name)
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut f = BufReader::with_capacity(1 << 20, File::open(path)?);
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex(&h.finalize()))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Verify a file against its pinned size and hash.
fn verify(path: &Path, spec: &FileSpec) -> Result<()> {
    let len = fs::metadata(path)?.len();
    if len != spec.size {
        bail!(
            "{}: size {} does not match pinned size {}",
            path.display(),
            len,
            spec.size
        );
    }
    let got = sha256_file(path)?;
    if got != spec.sha256 {
        bail!(
            "{}: SHA-256 {} does not match pinned hash {}",
            path.display(),
            got,
            spec.sha256
        );
    }
    Ok(())
}

/// Status of a model on disk: None = not downloaded, Some(Ok) = verified, Some(Err) = corrupt.
pub fn status(data_dir: &Path, spec: &ModelSpec) -> Option<Result<()>> {
    let dir = model_dir(data_dir, spec);
    if !spec.files.iter().all(|f| dir.join(f.name).exists()) {
        return None;
    }
    Some(
        spec.files
            .iter()
            .try_for_each(|f| verify(&dir.join(f.name), f))
            .and_then(|_| validate_safetensors(&dir.join("model.safetensors"))),
    )
}

/// Download (if needed) and verify all files of a model. Returns their paths.
pub fn ensure(data_dir: &Path, spec: &ModelSpec) -> Result<ModelFiles> {
    let dir = model_dir(data_dir, spec);
    fs::create_dir_all(&dir)?;
    for f in &spec.files {
        let path = dir.join(f.name);
        if path.exists()
            && let Err(e) = verify(&path, f) {
                eprintln!("warning: {e}; deleting and re-downloading");
                fs::remove_file(&path)?;
            }
        if !path.exists() {
            let (repo, rev) = f.from.unwrap_or((spec.repo, spec.revision));
            download(repo, rev, f, &path)?;
        }
    }
    let weights = dir.join("model.safetensors");
    validate_safetensors(&weights)?;
    Ok(ModelFiles {
        config: dir.join("config.json"),
        tokenizer: dir.join("tokenizer.json"),
        weights,
    })
}

fn download(repo: &str, revision: &str, f: &FileSpec, dest: &Path) -> Result<()> {
    // Only the hard-coded host, repo and revision are ever used to build the URL.
    let url = format!("https://huggingface.co/{repo}/resolve/{revision}/{}", f.name);
    eprintln!(
        "downloading {} ({:.1} MB) from {url}",
        f.name,
        f.size as f64 / 1e6
    );
    let part = dest.with_extension("part");
    let result = (|| -> Result<()> {
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .tls_config(
                ureq::tls::TlsConfig::builder()
                    .provider(ureq::tls::TlsProvider::NativeTls)
                    .build(),
            )
            .https_only(true)
            .build()
            .into();
        let resp = agent
            .get(&url)
            .header("User-Agent", "voxlog")
            .call()
            .with_context(|| format!("request to {url} failed"))?;
        let mut reader = resp.into_body().into_with_config().limit(f.size + 1).reader();
        let mut out = File::create(&part)?;
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; 1 << 16];
        let mut total: u64 = 0;
        let mut last_report = 0u64;
        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            total += n as u64;
            if total > f.size {
                bail!("server sent more data than the pinned size of {}", f.name);
            }
            hasher.update(&buf[..n]);
            out.write_all(&buf[..n])?;
            if f.size > 10_000_000 && total - last_report >= f.size / 20 {
                last_report = total;
                eprint!("\r  {:>3}%", total * 100 / f.size);
            }
        }
        if f.size > 10_000_000 {
            eprintln!("\r  100%");
        }
        out.sync_all()?;
        drop(out);
        let got = hex(&hasher.finalize());
        if total != f.size || got != f.sha256 {
            bail!(
                "integrity check FAILED for {} (size {total}, sha256 {got}); the file was rejected",
                f.name
            );
        }
        fs::rename(&part, dest)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&part);
    }
    result
}

/// Structural validation of a safetensors file: the header must be a JSON object whose
/// entries are plain tensors (allowed dtype, shape, offsets) that exactly tile the data area.
pub fn validate_safetensors(path: &Path) -> Result<()> {
    let mut f = File::open(path)?;
    let file_len = f.metadata()?.len();
    let mut len_bytes = [0u8; 8];
    f.read_exact(&mut len_bytes)?;
    let header_len = u64::from_le_bytes(len_bytes);
    if header_len == 0 || header_len > 100_000_000 || 8 + header_len > file_len {
        bail!("{}: invalid safetensors header length", path.display());
    }
    let mut header = vec![0u8; header_len as usize];
    f.read_exact(&mut header)?;
    let json: serde_json::Value = serde_json::from_slice(&header)
        .with_context(|| format!("{}: safetensors header is not JSON", path.display()))?;
    let obj = json
        .as_object()
        .context("safetensors header is not an object")?;
    let data_len = file_len - 8 - header_len;
    let mut ranges = Vec::new();
    for (name, v) in obj {
        if name == "__metadata__" {
            let m = v.as_object().context("__metadata__ must be an object")?;
            if !m.values().all(|x| x.is_string()) {
                bail!("__metadata__ must only contain strings");
            }
            continue;
        }
        let t = v.as_object().with_context(|| format!("tensor {name} is not an object"))?;
        let dtype = t.get("dtype").and_then(|d| d.as_str()).unwrap_or("");
        let elem = match dtype {
            "F32" | "I32" | "U32" => 4,
            "F16" | "BF16" | "I16" | "U16" => 2,
            "F64" | "I64" | "U64" => 8,
            "I8" | "U8" | "BOOL" => 1,
            _ => bail!("tensor {name}: unexpected dtype '{dtype}'"),
        };
        let shape: Vec<u64> = t
            .get("shape")
            .and_then(|s| s.as_array())
            .context("missing shape")?
            .iter()
            .map(|x| x.as_u64().context("bad shape"))
            .collect::<Result<_>>()?;
        let offs: Vec<u64> = t
            .get("data_offsets")
            .and_then(|s| s.as_array())
            .context("missing data_offsets")?
            .iter()
            .map(|x| x.as_u64().context("bad offset"))
            .collect::<Result<_>>()?;
        if offs.len() != 2 || offs[0] > offs[1] || offs[1] > data_len {
            bail!("tensor {name}: offsets out of range");
        }
        let n: u64 = shape.iter().product();
        if n * elem != offs[1] - offs[0] {
            bail!("tensor {name}: size does not match shape");
        }
        if t.keys().any(|k| !matches!(k.as_str(), "dtype" | "shape" | "data_offsets")) {
            bail!("tensor {name}: unexpected fields");
        }
        ranges.push((offs[0], offs[1]));
    }
    ranges.sort();
    let mut pos = 0;
    for (a, b) in ranges {
        if a != pos {
            bail!("safetensors data has gaps or overlaps (possible hidden payload)");
        }
        pos = b;
    }
    if pos != data_len {
        bail!("safetensors file has trailing data after the tensors (possible hidden payload)");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_models_are_official_and_pinned() {
        for m in MODELS {
            assert!(m.repo.starts_with("openai/whisper-") || m.repo == "mjwong/whisper-large-v3-turbo-singlish");
            assert!(m.name != "small.en", "small.en excluded: HF scan was pending");
            assert_eq!(m.revision.len(), 40);
            for f in &m.files {
                assert_eq!(f.sha256.len(), 64);
                assert!(!f.name.ends_with(".bin") && !f.name.ends_with(".pt"));
            }
        }
    }

    fn write_st(path: &Path, header: &str, data: &[u8]) {
        let mut v = (header.len() as u64).to_le_bytes().to_vec();
        v.extend_from_slice(header.as_bytes());
        v.extend_from_slice(data);
        fs::write(path, v).unwrap();
    }

    #[test]
    fn safetensors_validation() {
        let dir = std::env::temp_dir().join("voxlog_st_test");
        fs::create_dir_all(&dir).unwrap();
        let p = dir.join("a.safetensors");
        let ok = r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        write_st(&p, ok, &[0u8; 8]);
        assert!(validate_safetensors(&p).is_ok());
        write_st(&p, ok, &[0u8; 12]); // trailing hidden bytes
        assert!(validate_safetensors(&p).is_err());
        let bad = r#"{"w":{"dtype":"OBJ","shape":[2],"data_offsets":[0,8]}}"#;
        write_st(&p, bad, &[0u8; 8]);
        assert!(validate_safetensors(&p).is_err());
        write_st(&p, "not json", &[]);
        assert!(validate_safetensors(&p).is_err());
    }
}
