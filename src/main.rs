mod audio;
mod dsp;
mod embed;
mod models;
mod pipeline;
mod recorder;
mod refine;
mod gui;
mod tui;
mod session;
mod slides;
mod speaker;
mod vad;
mod whisper;

use anyhow::{Context, Result, bail};
use chrono::Local;
use clap::{Args, Parser, Subcommand};
use pipeline::{Engine, Job, Pool};
use session::{Format, Run, Session, Store, export, fmt_ts};
use speaker::{FeatureExtractor, MatchParams};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};
use vad::{Vad, VadConfig};

#[derive(Parser)]
#[command(name = "cpu-destroyer-9000", version, about = "Transcribe microphone audio with speaker recognition, saved as sessions.")]
struct Cli {
    /// Where sessions, voice profiles and models are stored (default: %APPDATA%/voxlog, or $VOXLOG_HOME).
    #[arg(long, global = true)]
    data_dir: Option<PathBuf>,
    /// CPU threads for transcription (default: half of this PC's threads, so it stays responsive).
    #[arg(long, global = true, default_value_t = 0)]
    threads: usize,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Args, Clone)]
struct EngineOpts {
    /// Whisper model (verified allowlist): tiny.en, base.en, tiny, base, small, large-v3-turbo,
    /// large-v3-turbo-singlish. Default: base.en (with --accent singapore: the best Singapore-capable
    /// model already downloaded). For strong accents use large-v3-turbo.
    #[arg(long, short)]
    model: Option<String>,
    /// Spoken language: a code such as en, zh, ms, ta, or "auto" to detect it for every chunk
    /// (multilingual models only).
    #[arg(long, short)]
    language: Option<String>,
    /// With --language auto: only choose among these languages, e.g. en,zh,ms,ta.
    #[arg(long, value_delimiter = ',')]
    languages: Vec<String>,
    /// Accent/region preset. "singapore": Singapore English (Singlish particles and local terms),
    /// detecting English, Mandarin, Malay and Tamil per chunk on multilingual models.
    #[arg(long, value_enum, default_value = "none")]
    accent: Accent,
    /// Words to expect (names, jargon, slang); helps the model spell them.
    #[arg(long)]
    prompt: Option<String>,
    /// Translate everything to English (multilingual models only).
    #[arg(long)]
    translate: bool,
    /// Speaker match threshold: lower = more speakers are distinguished, higher = fewer.
    #[arg(long, default_value_t = 1.0)]
    speaker_threshold: f32,
    /// Maximum number of distinct speakers in the session.
    #[arg(long)]
    max_speakers: Option<usize>,
    /// Pause length (ms) that ends an utterance.
    #[arg(long, default_value_t = 600)]
    silence_ms: usize,
    /// Longest chunk (ms) of continuous speech before it is cut and transcribed.
    #[arg(long, default_value_t = 12_000)]
    max_chunk_ms: usize,
    /// Parallel transcription workers (each loads its own model copy). 0 = automatic.
    #[arg(long, short, default_value_t = 0)]
    workers: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, clap::ValueEnum)]
enum Accent {
    None,
    Singapore,
}

/// Vocabulary hint for Singapore English: discourse particles, Singlish expressions and local
/// terms, so the model keeps them instead of "correcting" them away.
const SINGAPORE_PROMPT: &str = "Eh, the MRT damn crowded today lah. Can or not? Okay lor, \
we go makan at the hawker centre first, then take the bus to Tampines. Wah, the kopi so shiok leh! \
Aiyo, paiseh ah, I chope the table already. Don't so kiasu hor. Alamak, the HDB and CPF letters \
also came. Steady lah, NS also must go one, right or not?";

/// Default style hint for English: Whisper continues in the style of its prompt, and without one
/// it leans towards YouTube captions (its biggest training source). This steers it towards plain
/// conversation and lectures.
const STYLE_PROMPT: &str = "Okay, so let's get started. Today we'll go through the main ideas, and then \
there's time for questions and discussion. Does that make sense so far? Yes, I think so. Good, let's move on.";

impl EngineOpts {
    /// The model to use (see --model).
    fn model_name(&self, store: &Store) -> String {
        if let Some(m) = &self.model {
            return m.clone();
        }
        if self.accent == Accent::Singapore {
            for m in ["large-v3-turbo-singlish", "large-v3-turbo", "small"] {
                if let Ok(spec) = models::find(m)
                    && models::status(&store.root, spec).is_some_and(|s| s.is_ok())
                {
                    return m.to_string();
                }
            }
            eprintln!(
                "tip: for Singapore English, first run `cpu-destroyer-9000 download large-v3-turbo-singlish` \
(3.2 GB, best) or `cpu-destroyer-9000 download large-v3-turbo` (1.6 GB); using base.en for now"
            );
        }
        "base.en".to_string()
    }

    fn decode_options_for(&self, model: &str) -> Result<whisper::DecodeOptions> {
        self.decode_options(models::find(model)?.multilingual)
    }

    fn decode_options(&self, multilingual: bool) -> Result<whisper::DecodeOptions> {
        use whisper::LanguageMode;
        let sg = self.accent == Accent::Singapore;
        let language = match self.language.as_deref() {
            Some("auto") => LanguageMode::Auto(self.languages.clone()),
            Some(code) => LanguageMode::Fixed(code.to_string()),
            None if sg && multilingual => LanguageMode::Auto(if self.languages.is_empty() {
                vec!["en".into(), "zh".into(), "ms".into(), "ta".into()]
            } else {
                self.languages.clone()
            }),
            None => LanguageMode::Fixed("en".into()),
        };
        let base = if sg {
            Some(SINGAPORE_PROMPT)
        } else if matches!(&language, LanguageMode::Fixed(l) if l == "en") && !self.translate {
            Some(STYLE_PROMPT)
        } else {
            None
        };
        let prompt = match (base, &self.prompt) {
            (Some(b), Some(p)) => Some(format!("{b} {p}")),
            (Some(b), None) => Some(b.to_string()),
            (None, p) => p.clone(),
        };
        if !self.languages.is_empty() && !matches!(language, LanguageMode::Auto(_)) {
            bail!("--languages only applies with --language auto");
        }
        Ok(whisper::DecodeOptions { language, translate: self.translate, prompt })
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// Record from the microphone and transcribe live. Stop with Ctrl+C.
    Record {
        /// Title for a new session.
        #[arg(long, short)]
        title: Option<String>,
        /// Continue an existing session (id, id prefix, title, or "last").
        #[arg(long, short)]
        resume: Option<String>,
        /// Input device (substring of its name, see `cpu-destroyer-9000 devices`).
        #[arg(long, short)]
        device: Option<String>,
        /// Stop automatically after this many seconds.
        #[arg(long)]
        duration: Option<u64>,
        /// Don't save the recording. By default the audio is kept as a 16 kHz WAV next to the
        /// session file (<session-id>.wav), and appended to when a session is resumed.
        #[arg(long)]
        no_audio: bool,
        /// Plain scrolling output instead of the interactive view.
        #[arg(long)]
        plain: bool,
        /// Skip the clean-up pass after recording (re-transcribing with context).
        #[arg(long)]
        no_refine: bool,
        #[command(flatten)]
        opts: EngineOpts,
    },
    /// Window with lecture slides: record, follow the slides automatically, annotate.
    Gui {
        /// Lecture slides (PDF) to follow.
        #[arg(long)]
        pdf: Option<PathBuf>,
        /// Open an existing session (id, title or "last") instead of starting a new one.
        #[arg(long, short)]
        session: Option<String>,
        #[arg(long, short)]
        title: Option<String>,
        #[arg(long, short)]
        device: Option<String>,
        /// Don't save the recording (also disables the clean-up pass).
        #[arg(long)]
        no_audio: bool,
        #[command(flatten)]
        opts: EngineOpts,
    },
    /// Open a session in the interactive view to amend lines and add notes.
    Edit {
        /// Session id, id prefix, title, or "last".
        #[arg(default_value = "last")]
        session: String,
    },
    /// Clean up a session's transcript: re-transcribe its saved audio in larger windows with
    /// the surrounding text as context (optionally with a bigger model, e.g. -m large-v3-turbo).
    /// Lines you amended by hand are kept.
    Refine {
        #[arg(default_value = "last")]
        session: String,
        #[command(flatten)]
        opts: EngineOpts,
    },
    /// Transcribe a WAV file into a session (same pipeline as live recording).
    Transcribe {
        file: PathBuf,
        #[arg(long, short)]
        title: Option<String>,
        /// Append to an existing session instead of creating a new one.
        #[arg(long, short)]
        resume: Option<String>,
        #[command(flatten)]
        opts: EngineOpts,
    },
    /// List saved sessions.
    Sessions,
    /// Print a session transcript.
    Show {
        /// Session id, id prefix, title, or "last".
        session: String,
        #[arg(long, short, value_enum, default_value = "txt")]
        format: Format,
        /// Write to a file instead of stdout.
        #[arg(long, short)]
        output: Option<PathBuf>,
    },
    /// List the speakers recognised in a session.
    Speakers { session: String },
    /// Give a speaker a name (optionally remember their voice for future sessions).
    RenameSpeaker {
        session: String,
        /// Speaker id or current name.
        speaker: String,
        name: String,
        /// Save this speaker's voice as a profile so they're recognised automatically next time.
        #[arg(long)]
        save_profile: bool,
    },
    /// Merge two speakers that are actually the same person.
    MergeSpeakers {
        session: String,
        /// Speaker to merge away (id or name).
        from: String,
        /// Speaker to keep (id or name).
        into: String,
    },
    /// Re-run speaker recognition on a session with a different threshold or speaker count.
    Recluster {
        session: String,
        #[arg(long, default_value_t = 1.0)]
        speaker_threshold: f32,
        /// Force exactly this many speakers (merges the most similar ones).
        #[arg(long)]
        speakers: Option<usize>,
    },
    /// Delete a session (and its audio).
    Delete { session: String },
    /// Enroll a named voice profile from the microphone or a WAV file.
    Enroll {
        name: String,
        /// Read the voice sample from a WAV file instead of the microphone.
        #[arg(long)]
        file: Option<PathBuf>,
        /// Seconds to record from the microphone.
        #[arg(long, default_value_t = 15)]
        seconds: u64,
        #[arg(long, short)]
        device: Option<String>,
    },
    /// List saved voice profiles.
    Profiles,
    /// Delete a saved voice profile.
    ForgetProfile { name: String },
    /// List audio input devices.
    Devices,
    /// List allowed models and verify the ones already downloaded.
    Models,
    /// Download and verify a model ahead of time.
    Download {
        #[arg(default_value = "base.en")]
        model: String,
    },
}

fn data_dir(cli: &Option<PathBuf>) -> Result<PathBuf> {
    if let Some(d) = cli {
        return Ok(d.clone());
    }
    if let Ok(d) = std::env::var("VOXLOG_HOME") {
        return Ok(PathBuf::from(d));
    }
    Ok(dirs::data_dir().context("cannot determine the data directory; pass --data-dir")?.join("voxlog"))
}

pub mod log {
    pub fn debug(msg: String) {
        if std::env::var_os("VOXLOG_DEBUG").is_some() {
            eprintln!("{msg}");
        }
    }
}

fn open_session(store: &Store, resume: &Option<String>, title: Option<String>, opts: &EngineOpts, source: String) -> Result<Session> {
    let mut s = match resume {
        Some(r) => {
            let s = store.resolve(r)?;
            eprintln!("resuming session '{}' ({}), continuing at {}", s.title, s.id, fmt_ts(s.total_audio_ms, false));
            s
        }
        None => {
            let mut s = Session::new(title, &opts.model_name(store), opts.language.clone());
            // avoid id collisions when two sessions start within the same second
            while store.session_path(&s.id).exists() {
                s.id.push('b');
            }
            s
        }
    };
    s.runs.push(Run { started_at: Local::now(), ended_at: None, source, offset_ms: s.total_audio_ms });
    Ok(s)
}

fn vad_cfg(opts: &EngineOpts) -> VadConfig {
    VadConfig { silence_ms: opts.silence_ms, max_utterance_ms: opts.max_chunk_ms, ..Default::default() }
}

/// Model for this run: --model if given; otherwise the model a resumed session used;
/// otherwise the default.
fn session_model(store: &Store, session: &Session, opts: &EngineOpts) -> String {
    match &opts.model {
        Some(m) => m.clone(),
        None if !session.segments.is_empty() && models::find(&session.model).is_ok() => session.model.clone(),
        None => opts.model_name(store),
    }
}

fn load_speaker_model(store: &Store) -> Result<FeatureExtractor> {
    let path = models::ensure_speaker_model(&store.root)?;
    let fx = FeatureExtractor::new(embed::Embedder::load(&path)?);
    eprintln!("speaker model verified (sha256 pinned, {} @ {})", models::SPEAKER_REPO, &models::SPEAKER_REVISION[..10]);
    Ok(fx)
}

/// Verify the models and start the transcription workers for this session.
fn start_pool(store: &Store, session: &Session, opts: &EngineOpts) -> Result<Pool> {
    let spec = models::find(&session_model(store, session, opts))?;
    let files = models::ensure(&store.root, spec)?;
    eprintln!("model {} verified (sha256 pinned, {} @ {})", spec.name, spec.repo, &spec.revision[..10]);
    let workers = if opts.workers == 0 { pipeline::default_workers(spec) } else { opts.workers };
    let fx = load_speaker_model(store)?;
    let decode = opts.decode_options(spec.multilingual)?;
    match &decode.language {
        whisper::LanguageMode::Auto(l) if spec.multilingual => eprintln!(
            "language: detected per chunk{}",
            if l.is_empty() { String::new() } else { format!(" among {}", l.join(", ")) }
        ),
        whisper::LanguageMode::Fixed(l) if spec.multilingual => eprintln!("language: {l}"),
        _ => {}
    }
    if opts.accent == Accent::Singapore {
        eprintln!("accent preset: Singapore English");
    }
    let pool = Pool::start(workers, spec, &files, decode, opts.speaker_threshold, &fx)?;
    eprintln!("{} transcription worker{} ready", pool.workers, if pool.workers == 1 { "" } else { "s" });
    Ok(pool)
}

fn match_params(opts: &EngineOpts) -> MatchParams {
    MatchParams { threshold: opts.speaker_threshold, max_speakers: opts.max_speakers }
}

/// Verify the model, start the worker pool and the engine (session is saved only once the
/// model has loaded successfully).
fn start(store: Store, session: Session, opts: &EngineOpts) -> Result<(Engine, Pool)> {
    let pool = start_pool(&store, &session, opts)?;
    Ok((Engine::new(store, session, match_params(opts))?, pool))
}

#[allow(clippy::too_many_arguments)]
fn cmd_record(
    store: Store,
    title: Option<String>,
    resume: Option<String>,
    device: Option<String>,
    duration: Option<u64>,
    save_audio: bool,
    plain: bool,
    no_refine: bool,
    opts: EngineOpts,
) -> Result<()> {
    let session = open_session(&store, &resume, title, &opts, "microphone".into())?;
    let audio_path = save_audio.then(|| store.audio_path(&session.id));
    let (mut engine, pool) = start(store, session, &opts)?;
    let stop = Arc::new(AtomicBool::new(false));
    {
        let stop = stop.clone();
        ctrlc::set_handler(move || stop.store(true, Ordering::SeqCst))?;
    }
    let mut rec = recorder::Recorder::start(&mut engine, pool, device.as_deref(), audio_path.clone(), vad_cfg(&opts))?;
    let refine_cfg = if save_audio && !no_refine {
        let decode = opts.decode_options_for(&engine.session.model)?;
        Some(refine::Config::new(&engine, &decode)?)
    } else {
        None
    };
    if !plain && std::io::IsTerminal::is_terminal(&std::io::stdout()) {
        return tui::run(engine, Some(rec), stop, duration, refine_cfg);
    }
    if let Some(p) = &audio_path {
        eprintln!("saving audio to {}", p.display());
    }
    eprintln!("listening on '{}'. Press Ctrl+C to stop.
", rec.mic_name);
    loop {
        if rec.is_listening() && (stop.load(Ordering::SeqCst) || duration.is_some_and(|d| rec.elapsed() >= Duration::from_secs(d))) {
            eprintln!("
stopping, finishing pending audio...");
            rec.stop();
        }
        if rec.poll(&mut engine, Duration::from_millis(100))? {
            break;
        }
    }
    if let Some(cfg) = refine_cfg {
        stop.store(false, Ordering::SeqCst); // a second Ctrl+C skips the clean-up
        refine::run_console(&mut engine, cfg, Some(stop))?;
    }
    Ok(())
}

fn cmd_transcribe(store: Store, file: PathBuf, title: Option<String>, resume: Option<String>, opts: EngineOpts) -> Result<()> {
    let pcm = audio::read_wav_16k(&file)?;
    let title = title.or_else(|| file.file_stem().map(|s| s.to_string_lossy().into_owned()));
    let session = open_session(&store, &resume, title, &opts, format!("file: {}", file.display()))?;
    let (mut engine, mut pool) = start(store, session, &opts)?;
    let mut vad = Vad::new(vad_cfg(&opts));
    let mut utts = Vec::new();
    for c in pcm.chunks(1600) {
        utts.extend(vad.push(c));
    }
    utts.extend(vad.finish());
    eprintln!("{:.1}s of audio, {} chunks\n", pcm.len() as f32 / 16000.0, utts.len());
    let t = Instant::now();
    for (seq, utt) in utts.into_iter().enumerate() {
        pool.submit(Job { seq: seq as u64, utt, context: None });
    }
    pool.close_input();
    while let Ok(done) = pool.results.recv() {
        engine.on_result(done)?;
    }
    pool.join();
    log::debug(format!("transcribed in {:.1}s", t.elapsed().as_secs_f32()));
    engine.finish(pcm.len())
}

fn cmd_enroll(store: Store, name: String, file: Option<PathBuf>, seconds: u64, device: Option<String>) -> Result<()> {
    let pcm = match file {
        Some(f) => audio::read_wav_16k(&f)?,
        None => {
            let (tx, rx) = mpsc::channel();
            let mic = audio::open_mic(device.as_deref(), tx)?;
            eprintln!("recording {seconds}s from '{}': please speak naturally (read something aloud)...", mic.name);
            let mut rs = audio::Resampler::new(mic.sample_rate, audio::TARGET_RATE);
            let mut pcm = Vec::new();
            let start = Instant::now();
            while start.elapsed() < Duration::from_secs(seconds) {
                if let Ok(c) = rx.recv_timeout(Duration::from_millis(100)) {
                    pcm.extend(rs.process(&c));
                }
            }
            drop(mic);
            pcm
        }
    };
    // keep only speech
    let mut vad = Vad::new(VadConfig::default());
    let mut speech = Vec::new();
    for c in pcm.chunks(1600) {
        for u in vad.push(c) {
            speech.extend(u.samples);
        }
    }
    if let Some(u) = vad.finish() {
        speech.extend(u.samples);
    }
    if speech.len() < 16000 * 3 {
        bail!("only {:.1}s of speech captured; need at least 3s (5-15s recommended)", speech.len() as f32 / 16000.0);
    }
    let fx = load_speaker_model(&store)?;
    let vp = fx.voiceprint(&speech).context("could not extract a voiceprint (too quiet?)")?;
    let mut profiles = store.load_profiles()?;
    profiles.upsert(&name, vp);
    store.save_profiles(&profiles)?;
    eprintln!("saved voice profile '{name}' from {:.1}s of speech", speech.len() as f32 / 16000.0);
    Ok(())
}

fn main() {
    // Launched without arguments (e.g. double-clicked in Explorer): a start screen asks for the
    // terminal view or the lecture window; the console window stays open at the end so the
    // output can be read.
    let double_clicked = std::env::args_os().len() == 1;
    let args: Vec<std::ffi::OsString> = std::env::args_os().collect();
    let pdf_dropped = args.len() == 2 && PathBuf::from(&args[1]).extension().is_some_and(|e| e.eq_ignore_ascii_case("pdf"));
    let cli = if pdf_dropped {
        // a PDF dragged onto cpu-destroyer-9000.exe (or "Open with"): open the slides window
        Cli::parse_from([std::ffi::OsString::from("cpu-destroyer-9000"), "gui".into(), "--pdf".into(), args[1].clone()])
    } else if double_clicked {
        match tui::landing() {
            Ok(Some(tui::Launch::Terminal)) => Cli::parse_from(["cpu-destroyer-9000", "record"]),
            Ok(Some(tui::Launch::Window)) => Cli::parse_from(["cpu-destroyer-9000", "gui"]),
            Ok(None) => return,
            // no usable console for the start screen: record, as before
            Err(_) => Cli::parse_from(["cpu-destroyer-9000", "record"]),
        }
    } else {
        Cli::parse()
    };
    limit_cpu(cli.threads);
    // Any internal error (panic), in any thread, is written to <data dir>/crash.log with a
    // backtrace, and the window stays open so the message can be read.
    let crash_log = data_dir(&cli.data_dir).ok().map(|d| d.join("crash.log"));
    std::panic::set_hook(Box::new(move |info| {
        let bt = std::backtrace::Backtrace::force_capture();
        let thread = std::thread::current().name().unwrap_or("unnamed").to_string();
        let msg = format!("[{}] cpu-destroyer-9000 {} crashed in thread '{thread}': {info}
{bt}
", Local::now(), env!("CARGO_PKG_VERSION"));
        // put the terminal back to normal if the TUI was active
        tui::restore_terminal();
        eprintln!("
INTERNAL ERROR: {info}");
        if let Some(p) = &crash_log {
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p) {
                let _ = f.write_all(msg.as_bytes());
                eprintln!("details saved to {}", p.display());
            }
        }
    }));
    let result = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(cli))) {
        Ok(r) => r,
        Err(_) => Err(anyhow::anyhow!("cpu-destroyer-9000 stopped because of an internal error (see crash.log)")),
    };
    if let Err(e) = &result {
        eprintln!("Error: {e:#}");
    }
    if double_clicked {
        eprintln!("\nPress Enter to close this window...");
        let _ = std::io::stdin().read_line(&mut String::new());
    }
    std::process::exit(if result.is_ok() { 0 } else { 1 });
}

/// Keep the computer responsive: cap the number of compute threads (candle and the speaker
/// model follow RAYON_NUM_THREADS) and run at below-normal priority, so anything you're
/// actually using is always served first.
fn limit_cpu(threads: usize) {
    let all = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let n = if threads > 0 { threads } else { (all / 2).max(2) };
    if std::env::var_os("RAYON_NUM_THREADS").is_none() {
        // SAFETY: called at startup, before any other thread exists.
        unsafe { std::env::set_var("RAYON_NUM_THREADS", n.to_string()) };
    }
    #[cfg(windows)]
    unsafe {
        use windows::Win32::System::Threading::{BELOW_NORMAL_PRIORITY_CLASS, GetCurrentProcess, SetPriorityClass};
        let _ = SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
    }
}

fn run(cli: Cli) -> Result<()> {
    let store = Store::new(data_dir(&cli.data_dir)?)?;
    match cli.cmd {
        Cmd::Record { title, resume, device, duration, no_audio, plain, no_refine, opts } => {
            cmd_record(store, title, resume, device, duration, !no_audio, plain, no_refine, opts)?
        }
        Cmd::Gui { pdf, session, title, device, no_audio, opts } => {
            gui::run(store, gui::Args { pdf, session, title, device, save_audio: !no_audio, opts })?
        }
        Cmd::Edit { session } => {
            let s = store.resolve(&session)?;
            let engine = Engine::new(store, s, MatchParams { threshold: 1.0, max_speakers: None })?;
            tui::run(engine, None, Arc::new(AtomicBool::new(false)), None, None)?
        }
        Cmd::Refine { session, opts } => {
            let s = store.resolve(&session)?;
            let model = opts.model.clone().unwrap_or_else(|| s.model.clone());
            let mut engine = Engine::new(store, s, MatchParams { threshold: 1.0, max_speakers: None })?;
            let decode = opts.decode_options_for(&model)?;
            let cfg = refine::Config::with_model(&engine, &model, &decode)?;
            refine::run_console(&mut engine, cfg, None)?;
        }
        Cmd::Transcribe { file, title, resume, opts } => cmd_transcribe(store, file, title, resume, opts)?,
        Cmd::Sessions => {
            let all = store.list()?;
            if all.is_empty() {
                println!("no sessions yet — start one with `cpu-destroyer-9000 record`");
            }
            for s in all {
                println!(
                    "{}  {:<30}  {}  {:>4} segments  {} speakers",
                    s.id,
                    s.title,
                    fmt_ts(s.total_audio_ms, false),
                    s.segments.len(),
                    s.speakers.len()
                );
            }
        }
        Cmd::Show { session, format, output } => {
            let s = store.resolve(&session)?;
            let text = export(&s, format)?;
            match output {
                Some(p) => {
                    std::fs::write(&p, text)?;
                    eprintln!("wrote {}", p.display());
                }
                None => print!("{text}"),
            }
        }
        Cmd::Speakers { session } => {
            let s = store.resolve(&session)?;
            for sp in &s.speakers {
                let n = s.segments.iter().filter(|x| x.speaker == sp.id).count();
                let f0 = sp.voiceprint.log_f0.map(|f| format!("{:.0} Hz", f.exp())).unwrap_or_else(|| "-".into());
                println!(
                    "[{}] {:<20} {:>4} segments  {:>6.1}s  pitch {}{}",
                    sp.id,
                    sp.label(),
                    n,
                    sp.total_ms as f32 / 1000.0,
                    f0,
                    sp.profile.as_ref().map(|p| format!("  (profile: {p})")).unwrap_or_default()
                );
            }
        }
        Cmd::RenameSpeaker { session, speaker, name, save_profile } => {
            let mut s = store.resolve(&session)?;
            let id = s.find_speaker(&speaker)?;
            s.rename_speaker(id, &name)?;
            if save_profile {
                let sp = s.speaker(id).unwrap().clone();
                if sp.voiceprint.is_empty() {
                    bail!("speaker has no voiceprint yet");
                }
                let mut p = store.load_profiles()?;
                p.upsert(&name, sp.voiceprint);
                store.save_profiles(&p)?;
                s.speakers.iter_mut().find(|x| x.id == id).unwrap().profile = Some(name.clone());
                eprintln!("saved voice profile '{name}'");
            }
            store.save(&s)?;
            eprintln!("speaker [{id}] is now '{name}'");
        }
        Cmd::MergeSpeakers { session, from, into } => {
            let mut s = store.resolve(&session)?;
            let (f, t) = (s.find_speaker(&from)?, s.find_speaker(&into)?);
            s.merge_speakers(f, t)?;
            store.save(&s)?;
            eprintln!("merged speaker [{f}] into {}", s.speaker_label(t));
        }
        Cmd::Recluster { session, speaker_threshold, speakers } => {
            let mut s = store.resolve(&session)?;
            let profiles = store.load_profiles()?;
            let names: Vec<(u32, Option<String>)> = s.speakers.iter().map(|x| (x.id, x.name.clone())).collect();
            s.recluster(&profiles, &MatchParams { threshold: speaker_threshold, max_speakers: None }, speakers);
            store.save(&s)?;
            let had_names = names.iter().any(|(_, n)| n.is_some());
            eprintln!("re-clustered into {} speakers{}", s.speakers.len(),
                if had_names { " (manual names were reset; saved profiles are re-applied)" } else { "" });
        }
        Cmd::Delete { session } => {
            let s = store.resolve(&session)?;
            store.delete(&s.id)?;
            eprintln!("deleted session '{}' ({})", s.title, s.id);
        }
        Cmd::Enroll { name, file, seconds, device } => cmd_enroll(store, name, file, seconds, device)?,
        Cmd::Profiles => {
            let p = store.load_profiles()?;
            if p.profiles.is_empty() {
                println!("no voice profiles — create one with `cpu-destroyer-9000 enroll <name>`");
            }
            for x in p.profiles {
                let f0 = x.voiceprint.log_f0.map(|f| format!("{:.0} Hz", f.exp())).unwrap_or_else(|| "-".into());
                println!("{:<20} pitch {:<7} {:.0}s of speech  created {}", x.name, f0, x.voiceprint.weight, x.created_at.format("%Y-%m-%d"));
            }
        }
        Cmd::ForgetProfile { name } => {
            let mut p = store.load_profiles()?;
            let before = p.profiles.len();
            p.profiles.retain(|x| !x.name.eq_ignore_ascii_case(&name));
            if p.profiles.len() == before {
                bail!("no profile named '{name}'");
            }
            store.save_profiles(&p)?;
            eprintln!("deleted voice profile '{name}'");
        }
        Cmd::Devices => {
            for (n, d) in audio::list_input_devices()? {
                println!("{} {n}", if d { "*" } else { " " });
            }
        }
        Cmd::Models => {
            for m in models::MODELS {
                let st = match models::status(&store.root, m) {
                    None => "not downloaded".to_string(),
                    Some(Ok(())) => "downloaded, integrity OK".to_string(),
                    Some(Err(e)) => format!("INTEGRITY FAILURE: {e}"),
                };
                let size: u64 = m.files.iter().map(|f| f.size).sum();
                println!("{:<15} {:>5} MB  {:<12} {} @ {}  [{}]", m.name, size / 1_000_000,
                    if m.multilingual { "multilingual" } else { "English" }, m.repo, &m.revision[..10], st);
            }
            let st = match models::speaker_model_status(&store.root) {
                None => "not downloaded".to_string(),
                Some(Ok(())) => "downloaded, integrity OK".to_string(),
                Some(Err(e)) => format!("INTEGRITY FAILURE: {e}"),
            };
            println!("{:<15} {:>5} MB  {:<12} {} @ {}  [{}]", "(speakers)", models::SPEAKER_FILE.size / 1_000_000,
                "voice ID", models::SPEAKER_REPO, &models::SPEAKER_REVISION[..10], st);
        }
        Cmd::Download { model } => {
            let spec = models::find(&model)?;
            models::ensure(&store.root, spec)?;
            eprintln!("{} downloaded and verified", spec.name);
        }
    }
    Ok(())
}
