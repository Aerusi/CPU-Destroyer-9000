//! Lecture window: slides from a PDF that follow the lecture, live transcript beside them,
//! annotations (pen, highlighter, per-slide notes) and editable lines.

use crate::pipeline::{Engine, Pool};
use crate::recorder::{Recorder, Status};
use crate::refine;
use crate::session::{Deck, Entry, Note, Session, Store, Stroke, fmt_ts};
use crate::slides::{self, Follower, Slides};
use crate::{EngineOpts, match_params, start_pool, vad_cfg};
use anyhow::Result;
use chrono::Local;
use eframe::egui::{self, Color32, Key, Pos2, Rect, RichText, Sense, TextureHandle, TextureOptions, Vec2};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

pub struct Args {
    pub pdf: Option<PathBuf>,
    pub session: Option<String>,
    pub title: Option<String>,
    pub device: Option<String>,
    pub save_audio: bool,
    pub opts: EngineOpts,
}

pub fn run(store: Store, args: Args) -> Result<()> {
    let session = match &args.session {
        Some(r) => store.resolve(r)?,
        None => {
            let title = args.title.clone().or_else(|| args.pdf.as_ref().and_then(|p| p.file_stem()).map(|s| s.to_string_lossy().into_owned()));
            let mut s = Session::new(title, &args.opts.model_name(&store), args.opts.language.clone());
            while store.session_path(&s.id).exists() {
                s.id.push('b');
            }
            s
        }
    };
    let engine = Engine::new(store, session, match_params(&args.opts))?;
    let title = format!("CPU Destroyer 9000 – {}", engine.session.title);
    let session_file = engine.store.session_path(&engine.session.id);
    let session_id = engine.session.id.clone();
    let recovered = std::env::var_os(RECOVERED_ENV).is_some();
    let opened = Instant::now();
    // The app is created inside the window; keep it here until then, so a renderer that
    // fails to start leaves it for the next one.
    let slot = std::rc::Rc::new(std::cell::RefCell::new(Some((engine, args))));
    // OpenGL first: wgpu panics when the GPU is reset or switched (e.g. a laptop's graphics
    // going idle while the window is in the background), which froze the window.
    let mut last_err = None;
    for renderer in [eframe::Renderer::Glow, eframe::Renderer::Wgpu] {
        let options = eframe::NativeOptions {
            viewport: egui::ViewportBuilder::default()
                .with_title(title.clone())
                .with_inner_size([1440.0, 880.0])
                .with_min_inner_size([800.0, 500.0])
                .with_drag_and_drop(true),
            renderer,
            ..Default::default()
        };
        let slot2 = slot.clone();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            eframe::run_native(
                "voxlog",
                options,
                Box::new(move |cc| {
                    add_cjk_font(&cc.egui_ctx);
                    let (engine, args) = slot2.borrow_mut().take().ok_or("the window was already opened")?;
                    let mut app = App::new(engine, args);
                    if recovered {
                        app.toast_for("the window crashed (graphics driver) and was reopened: all lines are kept; press ⏺ Record to continue recording", 30);
                    }
                    Ok(Box::new(app))
                }),
            )
        }));
        match result {
            Ok(Ok(())) => return Ok(()),
            Ok(Err(e)) if slot.borrow().is_some() => {
                // this renderer could not start; try the next one
                crate::log::debug(format!("renderer {renderer:?} failed: {e}"));
                last_err = Some(e);
            }
            Ok(Err(e)) => return Err(anyhow::anyhow!("window error: {e}")),
            // A reopened window that crashes again right away would loop: report it instead.
            Err(_) if recovered && opened.elapsed() < Duration::from_secs(60) => {
                return Err(anyhow::anyhow!("the window keeps crashing (see crash.log); try `cpu-destroyer-9000 edit {session_id}` in the terminal"));
            }
            Err(_) => {
                // The window crashed (details are in crash.log). Its frozen remains would stay
                // on screen as "Not Responding": open a fresh window on the same session and end this one.
                reopen(&session_file, &session_id);
                std::process::exit(1);
            }
        }
    }
    Err(anyhow::anyhow!("window error: {}", last_err.map(|e| e.to_string()).unwrap_or_default()))
}

/// Set in a window reopened after a crash.
const RECOVERED_ENV: &str = "VOXLOG_GUI_RECOVERED";

/// Start a new lecture window on the same session (same options as this one).
fn reopen(session_file: &std::path::Path, session_id: &str) {
    let Ok(exe) = std::env::current_exe() else { return };
    let mut args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    let gui_at = args.iter().position(|a| a == "gui");
    let mut new_args = match gui_at {
        // started as `... gui [options]`: keep everything except the session to open
        Some(_) => {
            let mut out = Vec::new();
            let mut it = args.drain(..);
            while let Some(a) = it.next() {
                if a == "--session" {
                    it.next();
                } else if !a.to_string_lossy().starts_with("--session=") {
                    out.push(a);
                }
            }
            out
        }
        // double-clicked / PDF dropped on the exe
        None => vec!["gui".into()],
    };
    if session_file.exists() {
        new_args.push("--session".into());
        new_args.push(session_id.into());
    }
    let _ = std::process::Command::new(exe).args(new_args).env(RECOVERED_ENV, "1").spawn();
}

/// Chinese/Japanese/Korean text needs a font with those glyphs; Windows ships one.
fn add_cjk_font(ctx: &egui::Context) {
    for path in [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simsun.ttc"] {
        if let Ok(bytes) = std::fs::read(path) {
            let mut fonts = egui::FontDefinitions::default();
            fonts.font_data.insert("cjk".into(), std::sync::Arc::new(egui::FontData::from_owned(bytes)));
            for fam in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
                fonts.families.entry(fam).or_default().push("cjk".into());
            }
            ctx.set_fonts(fonts);
            return;
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Tool {
    Pointer,
    Pen,
    Highlighter,
    Eraser,
}

enum Editing {
    Line(usize, String),
    LineNote(usize, String),
    Note(usize, String),
    Speaker(u32, String),
}

const PALETTE: [Color32; 8] = [
    Color32::from_rgb(86, 182, 194),
    Color32::from_rgb(152, 195, 121),
    Color32::from_rgb(198, 120, 221),
    Color32::from_rgb(229, 192, 123),
    Color32::from_rgb(97, 175, 239),
    Color32::from_rgb(224, 108, 117),
    Color32::from_rgb(86, 220, 220),
    Color32::from_rgb(180, 230, 140),
];
const PEN_COLORS: [Color32; 4] =
    [Color32::from_rgb(220, 40, 40), Color32::from_rgb(30, 90, 220), Color32::from_rgb(20, 150, 60), Color32::BLACK];
const RENDER_WIDTH: u32 = 1600;
const TEXTURE_CACHE: usize = 14;
/// After you turn the slide yourself, automatic following waits this long.
const MANUAL_HOLD: Duration = Duration::from_secs(30);

struct App {
    engine: Engine,
    args: Args,
    rec: Option<Recorder>,
    loading: Option<Receiver<Result<Pool>>>,
    refine: Option<refine::Handle>,
    refine_msg: Option<String>,
    // slides
    slides: Option<Slides>,
    page: u32,
    textures: HashMap<u32, TextureHandle>,
    tex_order: VecDeque<u32>,
    requested: HashMap<u32, Instant>,
    texts: Vec<Option<String>>,
    follower: Follower,
    follow: bool,
    manual_at: Option<Instant>,
    seen_segments: usize,
    context_page: Option<u32>,
    // annotation
    tool: Tool,
    pen_color: Color32,
    drawing: Option<Stroke>,
    note_buf: String,
    note_page: Option<u32>,
    note_dirty: Option<Instant>,
    // transcript
    editing: Option<Editing>,
    new_note: String,
    scroll_to_line: Option<usize>,
    /// Messages shown bottom-left, each until its time is up.
    toasts: Vec<(String, Instant)>,
    dialog: Option<Receiver<Option<PathBuf>>>,
    test: TestHooks,
}

/// Testing aids, only active when the environment variables are set:
/// VOXLOG_GUI_AUTORECORD=1, VOXLOG_GUI_SHOTS=<dir> (+ VOXLOG_GUI_SHOT_EVERY=secs),
/// VOXLOG_GUI_STOP_AFTER=secs (stop recording, then close once the clean-up is done).
struct TestHooks {
    started: Instant,
    autorecord: bool,
    shots: Option<PathBuf>,
    shot_every: f32,
    last_shot: Option<Instant>,
    shot_n: u32,
    stop_after: Option<f32>,
    stopped: bool,
    closing: Option<Instant>,
    /// VOXLOG_GUI_TEST_PANIC=secs: crash the window on purpose (tests the reopen-after-crash path;
    /// not in a window that was itself reopened).
    panic_after: Option<f32>,
}

impl TestHooks {
    fn from_env() -> Self {
        let num = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f32>().ok());
        Self {
            started: Instant::now(),
            autorecord: std::env::var_os("VOXLOG_GUI_AUTORECORD").is_some(),
            shots: std::env::var_os("VOXLOG_GUI_SHOTS").map(PathBuf::from),
            shot_every: num("VOXLOG_GUI_SHOT_EVERY").unwrap_or(20.0),
            last_shot: None,
            shot_n: 0,
            stop_after: num("VOXLOG_GUI_STOP_AFTER"),
            stopped: false,
            closing: None,
            panic_after: num("VOXLOG_GUI_TEST_PANIC").filter(|_| std::env::var_os(RECOVERED_ENV).is_none()),
        }
    }
}

fn save_png(path: &std::path::Path, img: &egui::ColorImage) -> Result<()> {
    let f = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut enc = png::Encoder::new(f, img.size[0] as u32, img.size[1] as u32);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut w = enc.write_header()?;
    let bytes: Vec<u8> = img.pixels.iter().flat_map(|c| c.to_array()).collect();
    w.write_image_data(&bytes)?;
    Ok(())
}

impl App {
    fn screenshot(&mut self, ctx: &egui::Context, dir: PathBuf) {
        self.test.shot_n += 1;
        let path = dir.join(format!("shot{:02}.png", self.test.shot_n));
        ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::ScreenshotCallback::new(move |img| {
            let _ = save_png(&path, &img);
        })));
    }

    fn test_hooks(&mut self, ctx: &egui::Context) {
        let t = self.test.started.elapsed().as_secs_f32();
        if self.test.panic_after.is_some_and(|s| t > s) {
            panic!("test crash (VOXLOG_GUI_TEST_PANIC)");
        }
        if self.test.autorecord && self.rec.is_none() && self.loading.is_none() && !self.test.stopped && t > 1.0 {
            self.test.autorecord = false;
            self.start_recording();
        }
        if let Some(dir) = self.test.shots.clone()
            && self.test.last_shot.is_none_or(|l| l.elapsed().as_secs_f32() >= self.test.shot_every)
            && t > 3.0
        {
            self.test.last_shot = Some(Instant::now());
            self.screenshot(ctx, dir);
        }
        if let Some(s) = self.test.stop_after
            && !self.test.stopped
            && t > s
        {
            self.test.stopped = true;
            self.stop_recording();
        }
        if self.test.stopped && self.rec.is_none() && self.refine.is_none() {
            match self.test.closing {
                None => {
                    self.test.closing = Some(Instant::now());
                    if let Some(dir) = self.test.shots.clone() {
                        self.screenshot(ctx, dir);
                    }
                }
                Some(c) if c.elapsed() > Duration::from_secs(2) => ctx.send_viewport_cmd(egui::ViewportCommand::Close),
                _ => {}
            }
        }
    }

    fn new(engine: Engine, args: Args) -> Self {
        let mut app = Self {
            seen_segments: engine.session.segments.len(),
            engine,
            args,
            rec: None,
            loading: None,
            refine: None,
            refine_msg: None,
            slides: None,
            page: 0,
            textures: HashMap::new(),
            tex_order: VecDeque::new(),
            requested: HashMap::new(),
            texts: vec![],
            follower: Follower::default(),
            follow: true,
            manual_at: None,
            context_page: None,
            tool: Tool::Pointer,
            pen_color: PEN_COLORS[0],
            drawing: None,
            note_buf: String::new(),
            note_page: None,
            note_dirty: None,
            editing: None,
            new_note: String::new(),
            scroll_to_line: None,
            toasts: vec![],
            dialog: None,
            test: TestHooks::from_env(),
        };
        if let Some(p) = app.args.pdf.clone() {
            app.open_pdf(p);
        } else if let Some(d) = app.engine.session.slides.clone() {
            app.open_pdf(PathBuf::from(d.path));
        }
        app
    }

    fn toast(&mut self, msg: impl Into<String>) {
        self.toast_for(msg, 5);
    }

    fn toast_for(&mut self, msg: impl Into<String>, secs: u64) {
        self.toasts.push((msg.into(), Instant::now() + Duration::from_secs(secs)));
    }

    fn save(&mut self) {
        if let Err(e) = self.engine.save() {
            self.toast(format!("could not save: {e:#}"));
        }
    }

    // ------------------------------------------------------------------ slides

    fn open_pdf(&mut self, path: PathBuf) {
        let same = self.engine.session.slides.as_ref().is_some_and(|d| PathBuf::from(&d.path) == path);
        let cached = if same { self.engine.session.slides.as_ref().map(|d| d.text.clone()).filter(|t| !t.is_empty()) } else { None };
        if !same {
            self.engine.session.slides = Some(Deck { path: path.to_string_lossy().into_owned(), ..Default::default() });
            self.page = 0;
        } else if let Some(d) = &self.engine.session.slides {
            self.page = d.timeline.last().map(|c| c.page).unwrap_or(0);
        }
        self.textures.clear();
        self.tex_order.clear();
        self.requested.clear();
        self.texts.clear();
        self.follower = Follower::default();
        self.slides = Some(Slides::open(path, cached));
        self.note_page = None;
        self.save();
    }

    fn pages(&self) -> u32 {
        self.engine.session.slides.as_ref().map(|d| d.pages).unwrap_or(0)
    }

    fn now_ms(&self) -> u64 {
        match &self.rec {
            Some(r) if r.is_listening() => self.engine.offset_ms() + r.elapsed().as_millis() as u64,
            _ => self.engine.session.total_audio_ms,
        }
    }

    /// Show `page`. `at_ms`: when it came up in the lecture (recorded while recording).
    fn go_to(&mut self, page: u32, manual: bool, at_ms: Option<u64>) {
        let n = self.pages();
        if n == 0 {
            return;
        }
        let page = page.min(n - 1);
        if page == self.page {
            return;
        }
        self.commit_note();
        self.page = page;
        if manual {
            self.manual_at = Some(Instant::now());
        }
        let recording = self.rec.as_ref().is_some_and(|r| r.is_listening());
        let at = at_ms.unwrap_or_else(|| self.now_ms());
        if recording && let Some(d) = self.engine.session.slides.as_mut() {
            d.record_change(at, page);
            // lines said since then belong to this slide
            for s in self.engine.session.segments.iter_mut().filter(|s| s.start_ms >= at) {
                s.slide = Some(page);
            }
            self.save();
        }
    }

    fn poll_slides(&mut self, ctx: &egui::Context) {
        let Some(sl) = &self.slides else { return };
        let mut got_text = false;
        let mut events = vec![];
        while let Ok(ev) = sl.events.try_recv() {
            events.push(ev);
        }
        for ev in events {
            match ev {
                slides::Event::Opened { pages } => {
                    if let Some(d) = self.engine.session.slides.as_mut() {
                        d.pages = pages;
                    }
                    self.texts = vec![None; pages as usize];
                    self.page = self.page.min(pages.saturating_sub(1));
                    self.save();
                }
                slides::Event::Page(img) => {
                    let tex = ctx.load_texture(
                        format!("page{}", img.page),
                        egui::ColorImage::from_rgba_premultiplied([img.width as usize, img.height as usize], &img.rgba),
                        TextureOptions::LINEAR,
                    );
                    self.textures.insert(img.page, tex);
                    self.tex_order.retain(|&p| p != img.page);
                    self.tex_order.push_back(img.page);
                    while self.tex_order.len() > TEXTURE_CACHE {
                        if let Some(old) = self.tex_order.pop_front()
                            && old != self.page
                        {
                            self.textures.remove(&old);
                            self.requested.remove(&old);
                        }
                    }
                }
                slides::Event::Text { page, text } => {
                    if let Some(t) = self.texts.get_mut(page as usize) {
                        *t = Some(text);
                        got_text = true;
                    }
                }
                slides::Event::Error(e) => {
                    self.toast(format!("slides: {e}"));
                    if self.pages() == 0 {
                        self.slides = None;
                        return;
                    }
                }
            }
        }
        if got_text && !self.texts.is_empty() && self.texts.iter().all(|t| t.is_some()) && !self.follower.ready() {
            let texts: Vec<String> = self.texts.iter().map(|t| t.clone().unwrap_or_default()).collect();
            self.follower = Follower::new(&texts);
            if let Some(d) = self.engine.session.slides.as_mut() {
                d.text = texts;
            }
            self.save();
            self.context_page = None; // refresh the transcription context
        }
        // make sure the current and next pages are rendered
        if self.pages() > 0 {
            for p in [self.page, self.page + 1, self.page.saturating_sub(1)] {
                if p < self.pages() && !self.textures.contains_key(&p) && self.requested.get(&p).is_none_or(|t| t.elapsed() > Duration::from_secs(10)) {
                    self.requested.insert(p, Instant::now());
                    if let Some(sl) = &self.slides {
                        sl.render(p, RENDER_WIDTH);
                    }
                }
            }
        }
    }

    /// Pick the slide being talked about from the most recent lines.
    fn follow_lecture(&mut self) {
        let n = self.engine.session.segments.len();
        if n == self.seen_segments {
            return;
        }
        let new_from = self.seen_segments;
        self.seen_segments = n;
        // tag new lines with the slide showing when they were said
        let deck_slide = |ms: u64, d: &Option<Deck>, cur: u32| d.as_ref().and_then(|d| d.slide_at(ms)).or(if d.is_some() { Some(cur) } else { None });
        for i in new_from..n {
            let ms = self.engine.session.segments[i].start_ms;
            let sl = deck_slide(ms, &self.engine.session.slides, self.page);
            self.engine.session.segments[i].slide = sl;
        }
        let recording = self.rec.as_ref().is_some_and(|r| r.is_listening());
        if !self.follow || !recording || !self.follower.ready() || self.manual_at.is_some_and(|t| t.elapsed() < MANUAL_HOLD) {
            return;
        }
        let segs = &self.engine.session.segments;
        let latest = segs.last().map(|s| s.start_ms).unwrap_or(0);
        let recent: Vec<(String, f32)> = segs
            .iter()
            .rev()
            .take_while(|s| latest.saturating_sub(s.start_ms) <= 60_000)
            .map(|s| (s.text.clone(), 0.5f32.powf(latest.saturating_sub(s.start_ms) as f32 / 20_000.0)))
            .collect();
        if let Some(sug) = self.follower.update(self.page, &recent) {
            // the topic started around the line before the latest (two confirmations)
            let at = segs.iter().rev().nth(1).or(segs.last()).map(|s| s.start_ms);
            self.go_to(sug.page, false, at);
            self.toast(format!("following the lecture: slide {}", sug.page + 1));
        }
    }

    /// Give the transcriber the current slide's words (names, jargon, spelling).
    fn update_context(&mut self) {
        if self.context_page == Some(self.page) {
            return;
        }
        let Some(rec) = &self.rec else { return };
        let text = self.texts.get(self.page as usize).cloned().flatten().filter(|t| !t.trim().is_empty());
        let ctx = text.map(|t| t.split_whitespace().take(120).collect::<Vec<_>>().join(" "));
        rec.set_context(ctx);
        self.context_page = Some(self.page);
    }

    // ------------------------------------------------------------------ recording

    fn start_recording(&mut self) {
        let (tx, rx) = channel();
        let store = self.engine.store.clone();
        let session = self.engine.session.clone();
        let opts = self.args.opts.clone();
        std::thread::spawn(move || {
            let _ = tx.send(start_pool(&store, &session, &opts));
        });
        self.loading = Some(rx);
    }

    fn poll_recording(&mut self) {
        if let Some(rx) = &self.loading
            && let Ok(r) = rx.try_recv()
        {
            self.loading = None;
            match r {
                Ok(pool) => {
                    self.engine.begin_run("microphone".into());
                    let audio = self.args.save_audio.then(|| self.engine.store.audio_path(&self.engine.session.id));
                    match Recorder::start(&mut self.engine, pool, self.args.device.as_deref(), audio, vad_cfg(&self.args.opts)) {
                        Ok(r) => {
                            let at = self.engine.offset_ms();
                            if let Some(d) = self.engine.session.slides.as_mut() {
                                d.record_change(at, self.page);
                            }
                            self.rec = Some(r);
                            self.context_page = None;
                            self.save();
                            self.toast("recording");
                        }
                        Err(e) => self.toast(format!("could not open the microphone: {e:#}")),
                    }
                }
                Err(e) => self.toast(format!("could not load the model: {e:#}")),
            }
        }
        let mut finished = false;
        if let Some(r) = self.rec.as_mut() {
            match r.poll(&mut self.engine, Duration::ZERO) {
                Ok(done) => finished = done,
                Err(e) => {
                    let msg = format!("recording error: {e:#}");
                    self.toast(msg);
                }
            }
        }
        if finished {
            self.rec = None;
            for m in std::mem::take(&mut self.engine.messages) {
                self.toast(m);
            }
            if self.args.save_audio {
                match self.args.opts.decode_options_for(&self.engine.session.model).and_then(|d| refine::Config::new(&self.engine, &d)) {
                    Ok(cfg) => {
                        self.refine = Some(refine::spawn(cfg, &self.engine.session));
                        self.refine_msg = Some("cleaning up the transcript...".into());
                    }
                    Err(e) => self.toast(format!("clean-up unavailable: {e:#}")),
                }
            }
        }
        if let Some(h) = &self.refine {
            let mut dirty = false;
            let mut done = false;
            while let Ok(m) = h.rx.try_recv() {
                match m {
                    refine::Msg::Progress { done, total } => self.refine_msg = Some(format!("cleaning up {done}/{total}")),
                    refine::Msg::Update { index, start_ms, text, confidence } => dirty |= refine::apply(&mut self.engine.session, index, start_ms, text, confidence),
                    refine::Msg::Done(r) => {
                        self.refine_msg = Some(match r {
                            Ok(n) => format!("cleaned up {n} line(s)"),
                            Err(e) => format!("clean-up: {e}"),
                        });
                        done = true;
                    }
                }
            }
            if dirty {
                self.save();
            }
            if done {
                self.refine = None;
            }
        }
    }

    fn stop_recording(&mut self) {
        if let Some(r) = self.rec.as_mut() {
            r.stop();
        }
    }

    // ------------------------------------------------------------------ notes

    fn commit_note(&mut self) {
        let Some(p) = self.note_page else { return };
        if let Some(d) = self.engine.session.slides.as_mut() {
            let t = self.note_buf.trim().to_string();
            let changed = d.notes.get(&p).map(|s| s.as_str()).unwrap_or("") != t;
            if changed {
                if t.is_empty() {
                    d.notes.remove(&p);
                } else {
                    d.notes.insert(p, t);
                }
                self.note_dirty = None;
                self.save();
            }
        }
    }

    fn export_markdown(&mut self) {
        let path = self.engine.store.session_path(&self.engine.session.id).with_extension("md");
        match crate::session::export(&self.engine.session, crate::session::Format::Md).map(|md| std::fs::write(&path, md)) {
            Ok(Ok(())) => self.toast(format!("exported to {}", path.display())),
            Ok(Err(e)) => self.toast(format!("export failed: {e}")),
            Err(e) => self.toast(format!("export failed: {e:#}")),
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.test_hooks(&ctx);
        self.poll_recording();
        self.poll_slides(&ctx);
        self.follow_lecture();
        self.update_context();
        if let Some(rx) = &self.dialog
            && let Ok(r) = rx.try_recv()
        {
            self.dialog = None;
            if let Some(p) = r {
                self.open_pdf(p);
            }
        }
        // a PDF dropped on the window
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).filter(|p| !p.as_os_str().is_empty()).collect());
        if let Some(p) = dropped.into_iter().find(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("pdf"))) {
            self.open_pdf(p);
        }
        // keyboard: slide navigation when not typing
        if !ctx.egui_wants_keyboard_input() {
            let (next, prev) = ctx.input(|i| {
                (
                    i.key_pressed(Key::ArrowRight) || i.key_pressed(Key::PageDown) || i.key_pressed(Key::Space),
                    i.key_pressed(Key::ArrowLeft) || i.key_pressed(Key::PageUp),
                )
            });
            if next {
                self.go_to(self.page + 1, true, None);
            }
            if prev && self.page > 0 {
                self.go_to(self.page - 1, true, None);
            }
        }
        if self.note_dirty.is_some_and(|t| t.elapsed() > Duration::from_secs(2)) {
            self.commit_note();
        }

        self.top_bar(ui);
        self.transcript_panel(ui);
        self.slide_panel(ui);
        self.show_toasts(&ctx);

        let busy = self.rec.is_some() || self.loading.is_some() || self.refine.is_some() || self.texts.iter().any(|t| t.is_none());
        ctx.request_repaint_after(Duration::from_millis(if busy { 80 } else { 500 }));
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.commit_note();
        // stop and save what was captured; give the last chunks a few seconds
        if let Some(r) = self.rec.as_mut() {
            r.stop();
            let t = Instant::now();
            while t.elapsed() < Duration::from_secs(8) {
                match r.poll(&mut self.engine, Duration::from_millis(100)) {
                    Ok(true) | Err(_) => break,
                    Ok(false) => {}
                }
            }
        }
        if let Some(h) = self.refine.take() {
            // apply what the clean-up finished so far
            while let Ok(m) = h.rx.try_recv() {
                if let refine::Msg::Update { index, start_ms, text, confidence } = m {
                    refine::apply(&mut self.engine.session, index, start_ms, text, confidence);
                }
            }
        }
        let _ = self.engine.save();
    }
}

// ---------------------------------------------------------------------- panels

impl App {
    fn top_bar(&mut self, ui: &mut egui::Ui) {
        egui::Panel::top("top").show(ui, |ui| {
            let mut stop = false;
            ui.horizontal(|ui| {
                ui.add_space(4.0);
                match (&self.rec, &self.loading) {
                    (_, Some(_)) => {
                        ui.add(egui::Spinner::new());
                        ui.label("loading model…");
                    }
                    (Some(r), _) if r.is_listening() => {
                        if ui.add(egui::Button::new(RichText::new("⏹ Stop").strong()).fill(Color32::from_rgb(160, 40, 40))).clicked() {
                            stop = true;
                        }
                        let t = r.elapsed().as_secs();
                        ui.label(RichText::new(format!("● {:02}:{:02}:{:02}", t / 3600, t / 60 % 60, t % 60)).color(Color32::from_rgb(230, 70, 70)).strong());
                        let db = 20.0 * r.level().max(1e-6).log10();
                        ui.add(egui::ProgressBar::new(((db + 60.0) / 60.0).clamp(0.0, 1.0)).desired_width(80.0).desired_height(8.0));
                        let p = r.pending(&self.engine);
                        if p > 0 {
                            ui.label(RichText::new(format!("{p} transcribing")).weak());
                        }
                    }
                    (Some(r), _) => {
                        ui.add(egui::Spinner::new());
                        ui.label(format!("finishing {} chunk(s)…", r.pending(&self.engine)));
                        if matches!(r.status(), Status::Done) {
                            ui.label("done");
                        }
                    }
                    (None, None) => {
                        if ui.add(egui::Button::new(RichText::new("⏺ Record").strong()).fill(Color32::from_rgb(40, 110, 60))).clicked() {
                            self.start_recording();
                        }
                    }
                }
                if let Some(m) = &self.refine_msg {
                    ui.label(RichText::new(m).color(Color32::from_rgb(86, 182, 194)));
                }
                ui.separator();
                if ui.button("📂 Open slides (PDF)…").clicked() && self.dialog.is_none() {
                    let (tx, rx) = channel();
                    std::thread::spawn(move || {
                        let _ = tx.send(pick_pdf());
                    });
                    self.dialog = Some(rx);
                }
                if self.pages() > 0 {
                    ui.checkbox(&mut self.follow, "Follow lecture")
                        .on_hover_text("Turn slides automatically by matching what is being said to the slide text.\nTurning a slide yourself pauses this for 30 s.");
                    let ocr = self.texts.iter().filter(|t| t.is_some()).count();
                    if ocr < self.texts.len() {
                        ui.label(RichText::new(format!("reading slides {ocr}/{}", self.texts.len())).weak());
                    }
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Export notes (.md)").clicked() {
                        self.commit_note();
                        self.export_markdown();
                    }
                    let s = &self.engine.session;
                    ui.label(RichText::new(format!("{} · {} lines · {}", s.title, s.segments.len(), s.model)).weak());
                });
            });
            if stop {
                self.stop_recording();
            }
        });
    }

    fn slide_panel(&mut self, ui: &mut egui::Ui) {
        egui::CentralPanel::default().show(ui, |ui| {
            let n = self.pages();
            if n == 0 {
                ui.centered_and_justified(|ui| {
                    ui.label(RichText::new(if self.slides.is_some() { "Opening slides…" } else { "Open the lecture slides (PDF) with the button above, or drop a PDF here." }).size(18.0).weak());
                });
                return;
            }
            // toolbar
            ui.horizontal(|ui| {
                if ui.button("◀").clicked() && self.page > 0 {
                    self.go_to(self.page - 1, true, None);
                }
                let mut shown = self.page + 1;
                let r = ui.add(egui::DragValue::new(&mut shown).range(1..=n).speed(0.2));
                if r.changed() {
                    self.go_to(shown - 1, true, None);
                }
                ui.label(format!("/ {n}"));
                if ui.button("▶").clicked() {
                    self.go_to(self.page + 1, true, None);
                }
                ui.separator();
                for (t, label, tip) in [
                    (Tool::Pointer, "👆", "Select (no drawing)"),
                    (Tool::Pen, "✏ Pen", "Draw on the slide"),
                    (Tool::Highlighter, "🖍 Highlight", "Highlight on the slide"),
                    (Tool::Eraser, "⌫ Erase", "Erase strokes"),
                ] {
                    ui.selectable_value(&mut self.tool, t, label).on_hover_text(tip);
                }
                if self.tool == Tool::Pen {
                    for c in PEN_COLORS {
                        let (rect, resp) = ui.allocate_exact_size(Vec2::splat(16.0), Sense::click());
                        ui.painter().circle_filled(rect.center(), 7.0, c);
                        if c == self.pen_color {
                            ui.painter().circle_stroke(rect.center(), 8.0, egui::Stroke::new(1.5, Color32::WHITE));
                        }
                        if resp.clicked() {
                            self.pen_color = c;
                        }
                    }
                }
                let has = self.engine.session.slides.as_ref().is_some_and(|d| d.strokes.get(&self.page).is_some_and(|s| !s.is_empty()));
                if has && ui.button("Clear drawing").clicked() {
                    if let Some(d) = self.engine.session.slides.as_mut() {
                        d.strokes.remove(&self.page);
                    }
                    self.save();
                }
                if let Some(d) = &self.engine.session.slides {
                    let said: usize = self.engine.session.segments.iter().filter(|s| s.slide == Some(self.page)).count();
                    let _ = d;
                    if said > 0 {
                        ui.label(RichText::new(format!("{said} line(s) on this slide")).weak());
                    }
                }
            });

            // notes for this slide (bottom), slide image (rest)
            let page = self.page;
            if self.note_page != Some(page) {
                self.commit_note();
                self.note_page = Some(page);
                self.note_buf = self.engine.session.slides.as_ref().and_then(|d| d.notes.get(&page).cloned()).unwrap_or_default();
            }
            egui::Panel::bottom("slide_notes").resizable(true).default_size(120.0).min_size(60.0).show(ui, |ui| {
                ui.label(RichText::new(format!("Notes for slide {}", page + 1)).strong());
                let r = ui.add(egui::TextEdit::multiline(&mut self.note_buf).desired_width(f32::INFINITY).desired_rows(4).hint_text("Your notes for this slide…"));
                if r.changed() {
                    self.note_dirty = Some(Instant::now());
                }
                if r.lost_focus() {
                    self.commit_note();
                }
            });
            egui::CentralPanel::default().show(ui, |ui| self.slide_canvas(ui));
        });
    }

    fn slide_canvas(&mut self, ui: &mut egui::Ui) {
        let avail = ui.available_rect_before_wrap();
        let Some(tex) = self.textures.get(&self.page) else {
            ui.centered_and_justified(|ui| ui.add(egui::Spinner::new().size(32.0)));
            return;
        };
        let size = tex.size_vec2();
        let scale = (avail.width() / size.x).min(avail.height() / size.y);
        let rect = Rect::from_center_size(avail.center(), size * scale);
        let tex_id = tex.id();
        let sense = if self.tool == Tool::Pointer { Sense::click() } else { Sense::click_and_drag() };
        let resp = ui.allocate_rect(rect, sense);
        let painter = ui.painter_at(rect);
        painter.image(tex_id, rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);

        let to_norm = |p: Pos2| [((p.x - rect.min.x) / rect.width()).clamp(0.0, 1.0), ((p.y - rect.min.y) / rect.height()).clamp(0.0, 1.0)];
        let to_screen = |p: &[f32; 2]| Pos2::new(rect.min.x + p[0] * rect.width(), rect.min.y + p[1] * rect.height());
        match self.tool {
            Tool::Pen | Tool::Highlighter => {
                if resp.drag_started() {
                    let (color, width) = if self.tool == Tool::Pen {
                        (self.pen_color, 0.0025)
                    } else {
                        (Color32::from_rgba_unmultiplied(255, 230, 0, 90), 0.018)
                    };
                    self.drawing = Some(Stroke { color: color.to_array(), width, points: vec![] });
                }
                if let (Some(st), Some(p)) = (self.drawing.as_mut(), resp.interact_pointer_pos()) {
                    let np = to_norm(p);
                    if st.points.last().is_none_or(|l| (l[0] - np[0]).abs() + (l[1] - np[1]).abs() > 0.001) {
                        st.points.push(np);
                    }
                }
                if resp.drag_stopped()
                    && let Some(st) = self.drawing.take()
                    && st.points.len() > 1
                {
                    let page = self.page;
                    if let Some(d) = self.engine.session.slides.as_mut() {
                        d.strokes.entry(page).or_default().push(st);
                    }
                    self.save();
                }
            }
            Tool::Eraser => {
                if (resp.dragged() || resp.clicked())
                    && let Some(p) = resp.interact_pointer_pos()
                {
                    let np = to_norm(p);
                    let page = self.page;
                    let mut removed = false;
                    if let Some(d) = self.engine.session.slides.as_mut()
                        && let Some(strokes) = d.strokes.get_mut(&page)
                    {
                        let before = strokes.len();
                        strokes.retain(|s| !s.points.iter().any(|q| (q[0] - np[0]).hypot((q[1] - np[1]) * rect.height() / rect.width()) < 0.015));
                        removed = strokes.len() != before;
                    }
                    if removed {
                        self.save();
                    }
                }
            }
            Tool::Pointer => {}
        }
        // strokes
        let strokes = self.engine.session.slides.as_ref().and_then(|d| d.strokes.get(&self.page)).cloned().unwrap_or_default();
        for st in strokes.iter().chain(self.drawing.iter()) {
            let pts: Vec<Pos2> = st.points.iter().map(to_screen).collect();
            let [r, g, b, a] = st.color;
            let stroke = egui::Stroke::new((st.width * rect.width()).max(1.0), Color32::from_rgba_premultiplied(r, g, b, a));
            if pts.len() == 1 {
                painter.circle_filled(pts[0], stroke.width / 2.0, stroke.color);
            } else {
                painter.add(egui::Shape::line(pts, stroke));
            }
        }
        // what the follower matched (tiny hint at the bottom-left)
        if self.rec.as_ref().is_some_and(|r| r.is_listening()) && self.follow && self.follower.ready() {
            let hold = self.manual_at.filter(|t| t.elapsed() < MANUAL_HOLD).map(|t| (MANUAL_HOLD - t.elapsed()).as_secs());
            let txt = match hold {
                Some(s) => format!("following paused for {s}s (you turned the slide)"),
                None => "following the lecture".into(),
            };
            painter.text(rect.left_bottom() + Vec2::new(8.0, -8.0), egui::Align2::LEFT_BOTTOM, txt, egui::FontId::proportional(12.0), Color32::from_rgba_unmultiplied(80, 80, 80, 200));
        }
    }

    fn transcript_panel(&mut self, ui: &mut egui::Ui) {
        egui::Panel::right("transcript").resizable(true).default_size(460.0).min_size(280.0).show(ui, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.heading("Transcript");
                ui.label(RichText::new("double-click a line to amend · right-click for more").weak().small());
            });
            ui.separator();
            // add a note at the current moment
            egui::Panel::bottom("add_note").show(ui, |ui| {
                ui.horizontal(|ui| {
                    let r = ui.add(egui::TextEdit::singleline(&mut self.new_note).hint_text("Add a note at this moment…").desired_width(ui.available_width() - 60.0));
                    let enter = r.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                    if (ui.button("Add").clicked() || enter) && !self.new_note.trim().is_empty() {
                        let at = self.now_ms();
                        self.engine.session.notes.push(Note { at_ms: at, text: self.new_note.trim().to_string(), created_at: Local::now() });
                        self.new_note.clear();
                        self.save();
                    }
                });
            });
            let entries: Vec<(bool, usize)> = self
                .engine
                .session
                .entries()
                .iter()
                .map(|e| match e {
                    Entry::Line(i, _) => (true, *i),
                    Entry::Note(i, _) => (false, *i),
                })
                .collect();
            let follow_bottom = self.scroll_to_line.is_none();
            egui::ScrollArea::vertical().stick_to_bottom(follow_bottom).auto_shrink([false, false]).show(ui, |ui| {
                if entries.is_empty() {
                    ui.label(RichText::new("Press ⏺ Record to start. Lines appear here as people speak.").weak());
                }
                let mut action: Option<Box<dyn FnOnce(&mut App)>> = None;
                let mut last_slide: Option<u32> = None;
                for (is_line, i) in entries {
                    if is_line {
                        let seg = self.engine.session.segments[i].clone();
                        if seg.slide.is_some() && seg.slide != last_slide {
                            last_slide = seg.slide;
                            let sl = seg.slide.unwrap_or(0);
                            ui.add_space(4.0);
                            let b = ui.add(egui::Button::new(RichText::new(format!("Slide {}", sl + 1)).small().strong()).fill(Color32::from_rgb(45, 52, 64)));
                            if b.on_hover_text("Show this slide").clicked() {
                                action = Some(Box::new(move |a: &mut App| a.go_to(sl, true, None)));
                            }
                        }
                        // editing this line?
                        if let Some(Editing::Line(k, buf)) = &mut self.editing
                            && *k == i
                        {
                            let r = ui.add(egui::TextEdit::multiline(buf).desired_width(f32::INFINITY).desired_rows(2));
                            r.request_focus();
                            let (save, cancel) = ui.input(|inp| (inp.key_pressed(Key::Enter) && !inp.modifiers.shift, inp.key_pressed(Key::Escape)));
                            ui.horizontal(|ui| {
                                if ui.button("Save").clicked() || save {
                                    let text = buf.trim().to_string();
                                    action = Some(Box::new(move |a: &mut App| {
                                        if !text.is_empty() {
                                            a.engine.session.segments[i].amend(&text);
                                            a.save();
                                        }
                                        a.editing = None;
                                    }));
                                }
                                if ui.button("Cancel").clicked() || cancel {
                                    action = Some(Box::new(|a: &mut App| a.editing = None));
                                }
                                ui.label(RichText::new("Enter saves · Shift+Enter new line · Esc cancels").weak().small());
                            });
                            continue;
                        }
                        let color = PALETTE[(seg.speaker as usize).saturating_sub(1) % PALETTE.len()];
                        let mut job = egui::text::LayoutJob::default();
                        let fmt = |c: Color32| egui::TextFormat { color: c, font_id: egui::FontId::proportional(14.0), ..Default::default() };
                        job.append(&format!("{} ", fmt_ts(seg.start_ms, false)), 0.0, fmt(Color32::GRAY));
                        if let Some(l) = &seg.language {
                            job.append(&format!("[{l}] "), 0.0, fmt(Color32::GRAY));
                        }
                        job.append(&format!("{}: ", self.engine.session.segment_label(&seg)), 0.0, fmt(color));
                        job.append(&seg.text, 0.0, fmt(ui.visuals().text_color()));
                        if seg.edited() {
                            job.append("  (edited)", 0.0, fmt(Color32::DARK_GRAY));
                        }
                        let r = ui.add(egui::Label::new(job).wrap().sense(Sense::click()));
                        if self.scroll_to_line == Some(i) {
                            r.scroll_to_me(Some(egui::Align::Center));
                            self.scroll_to_line = None;
                        }
                        if r.double_clicked() {
                            let t = seg.text.clone();
                            action = Some(Box::new(move |a: &mut App| a.editing = Some(Editing::Line(i, t))));
                        }
                        if r.clicked()
                            && let Some(sl) = seg.slide
                            && sl != self.page
                            && !self.rec.as_ref().is_some_and(|r| r.is_listening())
                        {
                            action = Some(Box::new(move |a: &mut App| a.go_to(sl, true, None)));
                        }
                        r.context_menu(|ui| {
                            if ui.button("✏ Amend text").clicked() {
                                let t = seg.text.clone();
                                action = Some(Box::new(move |a: &mut App| a.editing = Some(Editing::Line(i, t))));
                                ui.close();
                            }
                            if ui.button("🗒 Note on this line").clicked() {
                                let t = seg.note.clone().unwrap_or_default();
                                action = Some(Box::new(move |a: &mut App| a.editing = Some(Editing::LineNote(i, t))));
                                ui.close();
                            }
                            if ui.button("👤 Name this speaker").clicked() {
                                let id = seg.speaker;
                                let t = self.engine.session.speaker(id).and_then(|s| s.name.clone()).unwrap_or_default();
                                action = Some(Box::new(move |a: &mut App| a.editing = Some(Editing::Speaker(id, t))));
                                ui.close();
                            }
                            if seg.edited() && ui.button("↺ Restore transcribed text").clicked() {
                                action = Some(Box::new(move |a: &mut App| {
                                    let s = &mut a.engine.session.segments[i];
                                    if let Some(o) = s.original.take() {
                                        s.text = o;
                                    }
                                    a.save();
                                }));
                                ui.close();
                            }
                            if let Some(sl) = seg.slide
                                && ui.button(format!("Show slide {}", sl + 1)).clicked()
                            {
                                action = Some(Box::new(move |a: &mut App| a.go_to(sl, true, None)));
                                ui.close();
                            }
                        });
                        // note on the line (or editing it)
                        match &mut self.editing {
                            Some(Editing::LineNote(k, buf)) if *k == i => {
                                ui.horizontal(|ui| {
                                    ui.label("🗒");
                                    let r = ui.add(egui::TextEdit::singleline(buf).desired_width(ui.available_width() - 110.0).hint_text("note…"));
                                    r.request_focus();
                                    let enter = r.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                                    if ui.button("Save").clicked() || enter {
                                        let t = buf.trim().to_string();
                                        action = Some(Box::new(move |a: &mut App| {
                                            a.engine.session.segments[i].note = (!t.is_empty()).then_some(t);
                                            a.editing = None;
                                            a.save();
                                        }));
                                    }
                                    if ui.button("✖").clicked() || ui.input(|i| i.key_pressed(Key::Escape)) {
                                        action = Some(Box::new(|a: &mut App| a.editing = None));
                                    }
                                });
                            }
                            Some(Editing::Speaker(id, buf)) if *id == seg.speaker && action.is_none() && self.engine.session.segments.iter().position(|s| s.speaker == *id) == Some(i) => {
                                ui.horizontal(|ui| {
                                    ui.label("👤");
                                    let r = ui.add(egui::TextEdit::singleline(buf).desired_width(ui.available_width() - 110.0).hint_text("speaker name"));
                                    r.request_focus();
                                    let enter = r.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                                    let id = *id;
                                    if ui.button("Save").clicked() || enter {
                                        let t = buf.trim().to_string();
                                        action = Some(Box::new(move |a: &mut App| {
                                            if !t.is_empty() && let Err(e) = a.engine.session.rename_speaker(id, &t) {
                                                a.toast(format!("{e:#}"));
                                            }
                                            a.editing = None;
                                            a.save();
                                        }));
                                    }
                                    if ui.button("✖").clicked() || ui.input(|i| i.key_pressed(Key::Escape)) {
                                        action = Some(Box::new(|a: &mut App| a.editing = None));
                                    }
                                });
                            }
                            _ => {
                                if let Some(n) = &seg.note {
                                    ui.label(RichText::new(format!("   🗒 {n}")).color(Color32::from_rgb(229, 192, 123)));
                                }
                            }
                        }
                    } else {
                        let note = self.engine.session.notes[i].clone();
                        if let Some(Editing::Note(k, buf)) = &mut self.editing
                            && *k == i
                        {
                            ui.horizontal(|ui| {
                                let r = ui.add(egui::TextEdit::singleline(buf).desired_width(ui.available_width() - 110.0));
                                r.request_focus();
                                let enter = r.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                                if ui.button("Save").clicked() || enter {
                                    let t = buf.trim().to_string();
                                    action = Some(Box::new(move |a: &mut App| {
                                        if t.is_empty() {
                                            a.engine.session.notes.remove(i);
                                        } else {
                                            a.engine.session.notes[i].text = t;
                                        }
                                        a.editing = None;
                                        a.save();
                                    }));
                                }
                                if ui.button("✖").clicked() {
                                    action = Some(Box::new(|a: &mut App| a.editing = None));
                                }
                            });
                            continue;
                        }
                        let r = ui.add(
                            egui::Label::new(RichText::new(format!("{}  📌 {}", fmt_ts(note.at_ms, false), note.text)).color(Color32::from_rgb(229, 192, 123)))
                                .wrap()
                                .sense(Sense::click()),
                        );
                        if r.double_clicked() {
                            let t = note.text.clone();
                            action = Some(Box::new(move |a: &mut App| a.editing = Some(Editing::Note(i, t))));
                        }
                        r.context_menu(|ui| {
                            if ui.button("✏ Edit note").clicked() {
                                let t = note.text.clone();
                                action = Some(Box::new(move |a: &mut App| a.editing = Some(Editing::Note(i, t))));
                                ui.close();
                            }
                            if ui.button("🗑 Delete note").clicked() {
                                action = Some(Box::new(move |a: &mut App| {
                                    a.engine.session.notes.remove(i);
                                    a.save();
                                }));
                                ui.close();
                            }
                        });
                    }
                }
                if let Some(f) = action {
                    f(self);
                }
            });
        });
    }

    #[allow(deprecated)]
    fn show_toasts(&mut self, ctx: &egui::Context) {
        let now = Instant::now();
        self.toasts.retain(|(_, until)| *until > now);
        if self.toasts.is_empty() {
            return;
        }
        egui::Area::new(egui::Id::new("toasts")).anchor(egui::Align2::LEFT_BOTTOM, Vec2::new(12.0, -12.0)).show(ctx, |ui| {
            for (m, _) in self.toasts.iter().rev().take(4) {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.label(m);
                });
            }
        });
    }
}

/// Windows' own "Open file" dialog, limited to PDFs.
fn pick_pdf() -> Option<PathBuf> {
    use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree};
    use windows::Win32::UI::Shell::Common::COMDLG_FILTERSPEC;
    use windows::Win32::UI::Shell::{FileOpenDialog, IFileOpenDialog, SIGDN_FILESYSPATH};
    use windows::core::w;
    unsafe {
        let _ = CoInitializeEx(None, COINIT_APARTMENTTHREADED);
        let d: IFileOpenDialog = CoCreateInstance(&FileOpenDialog, None, CLSCTX_INPROC_SERVER).ok()?;
        let filters = [COMDLG_FILTERSPEC { pszName: w!("PDF slides"), pszSpec: w!("*.pdf") }];
        d.SetFileTypes(&filters).ok()?;
        d.SetTitle(w!("Open lecture slides")).ok()?;
        d.Show(None).ok()?;
        let item = d.GetResult().ok()?;
        let p = item.GetDisplayName(SIGDN_FILESYSPATH).ok()?;
        let s = p.to_string().ok();
        CoTaskMemFree(Some(p.0 as _));
        s.map(PathBuf::from)
    }
}
