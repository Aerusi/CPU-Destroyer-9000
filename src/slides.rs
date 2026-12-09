//! Lecture slides: open a PDF with Windows' own PDF renderer (Windows.Data.Pdf, the engine
//! behind Edge's viewer), read each slide's text with Windows' built-in OCR
//! (Windows.Media.Ocr), and follow the lecture by matching the live transcript to slide text.
//!
//! No third-party code parses the PDF, and nothing in it (scripts, links, attachments) is
//! ever executed: pages are only rasterised to pixels.

use anyhow::{Context, Result, bail};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender, channel};
use windows::Data::Pdf::{PdfDocument, PdfPageRenderOptions};
use windows::Graphics::Imaging::{BitmapAlphaMode, BitmapDecoder, BitmapPixelFormat, SoftwareBitmap};
use windows::Media::Ocr::OcrEngine;
use windows::Storage::StorageFile;
use windows::Storage::Streams::{Buffer, DataReader, InMemoryRandomAccessStream};
use windows::core::HSTRING;

/// An RGBA image of a rendered page.
pub struct PageImage {
    pub page: u32,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

struct Deck {
    doc: PdfDocument,
}

fn init_winrt() {
    // Multi-threaded apartment for this thread; "already initialised" is fine.
    unsafe {
        let _ = windows::Win32::System::WinRT::RoInitialize(windows::Win32::System::WinRT::RO_INIT_MULTITHREADED);
    }
}

impl Deck {
    fn open(path: &Path) -> Result<Self> {
        let abs = std::fs::canonicalize(path).with_context(|| format!("can't open {}", path.display()))?;
        // canonicalize gives \\?\C:\..., which StorageFile doesn't accept
        let s = abs.to_string_lossy().trim_start_matches(r"\\?\").to_string();
        let file = StorageFile::GetFileFromPathAsync(&HSTRING::from(s))?.join()?;
        let doc = PdfDocument::LoadFromFileAsync(&file)?.join().context("Windows could not read this PDF")?;
        if doc.IsPasswordProtected()? {
            bail!("the PDF is password protected");
        }
        Ok(Self { doc })
    }

    fn pages(&self) -> Result<u32> {
        Ok(self.doc.PageCount()?)
    }

    fn bitmap(&self, page: u32, width: u32, format: BitmapPixelFormat) -> Result<SoftwareBitmap> {
        let p = self.doc.GetPage(page)?;
        let opts = PdfPageRenderOptions::new()?;
        opts.SetDestinationWidth(width)?;
        let stream = InMemoryRandomAccessStream::new()?;
        p.RenderWithOptionsToStreamAsync(&stream, &opts)?.join()?;
        stream.Seek(0)?;
        let dec = BitmapDecoder::CreateAsync(&stream)?.join()?;
        Ok(dec.GetSoftwareBitmapConvertedAsync(format, BitmapAlphaMode::Premultiplied)?.join()?)
    }

    fn render(&self, page: u32, width: u32) -> Result<PageImage> {
        let sb = self.bitmap(page, width, BitmapPixelFormat::Rgba8)?;
        let (w, h) = (sb.PixelWidth()? as u32, sb.PixelHeight()? as u32);
        let len = w * h * 4;
        let buf = Buffer::Create(len)?;
        sb.CopyToBuffer(&buf)?;
        let mut rgba = vec![0u8; buf.Length()? as usize];
        DataReader::FromBuffer(&buf)?.ReadBytes(&mut rgba)?;
        Ok(PageImage { page, width: w, height: h, rgba })
    }

    fn text(&self, page: u32, ocr: &OcrEngine) -> Result<String> {
        let max = OcrEngine::MaxImageDimension().unwrap_or(2600).min(2400);
        let sb = self.bitmap(page, max, BitmapPixelFormat::Bgra8)?;
        Ok(ocr.RecognizeAsync(&sb)?.join()?.Text()?.to_string_lossy())
    }
}

pub enum Request {
    Render { page: u32, width: u32 },
}

pub enum Event {
    Opened { pages: u32 },
    Page(PageImage),
    /// Recognised text of one page (sent for every page after opening).
    Text { page: u32, text: String },
    Error(String),
}

/// A PDF handled on its own thread, so rendering and OCR never freeze the window.
pub struct Slides {
    pub path: PathBuf,
    req: Sender<Request>,
    pub events: Receiver<Event>,
}

impl Slides {
    pub fn open(path: PathBuf, cached_text: Option<Vec<String>>) -> Self {
        let (req, req_rx) = channel::<Request>();
        let (ev_tx, events) = channel::<Event>();
        let p = path.clone();
        std::thread::spawn(move || {
            init_winrt();
            let deck = match Deck::open(&p) {
                Ok(d) => d,
                Err(e) => {
                    let _ = ev_tx.send(Event::Error(format!("{e:#}")));
                    return;
                }
            };
            let pages = deck.pages().unwrap_or(0);
            let _ = ev_tx.send(Event::Opened { pages });
            let ocr = OcrEngine::TryCreateFromUserProfileLanguages().ok();
            let mut next_text = 0u32;
            let have_text = cached_text.as_ref().is_some_and(|t| t.len() == pages as usize);
            if let Some(t) = cached_text.filter(|_| have_text) {
                for (i, text) in t.into_iter().enumerate() {
                    let _ = ev_tx.send(Event::Text { page: i as u32, text });
                }
                next_text = pages;
            }
            loop {
                // Renders first (the user is waiting); OCR the remaining pages in between.
                let r = if next_text < pages && ocr.is_some() {
                    match req_rx.try_recv() {
                        Ok(r) => Some(r),
                        Err(std::sync::mpsc::TryRecvError::Empty) => None,
                        Err(_) => return,
                    }
                } else {
                    match req_rx.recv() {
                        Ok(r) => Some(r),
                        Err(_) => return,
                    }
                };
                match r {
                    Some(Request::Render { page, width }) => {
                        let ev = match deck.render(page, width) {
                            Ok(img) => Event::Page(img),
                            Err(e) => Event::Error(format!("page {}: {e:#}", page + 1)),
                        };
                        if ev_tx.send(ev).is_err() {
                            return;
                        }
                    }
                    None => {
                        let text = ocr.as_ref().and_then(|o| deck.text(next_text, o).ok()).unwrap_or_default();
                        if ev_tx.send(Event::Text { page: next_text, text }).is_err() {
                            return;
                        }
                        next_text += 1;
                    }
                }
            }
        });
        Self { path, req, events }
    }

    pub fn render(&self, page: u32, width: u32) {
        let _ = self.req.send(Request::Render { page, width });
    }
}

// ------------------------------------------------------------------ following the lecture

const STOP: &[&str] = &[
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are", "was", "were", "be", "been", "it", "this",
    "that", "these", "those", "with", "as", "at", "by", "from", "we", "you", "i", "they", "he", "she", "our", "your",
    "their", "so", "if", "but", "not", "no", "do", "does", "did", "have", "has", "had", "can", "will", "would", "could",
    "should", "about", "what", "which", "who", "how", "when", "where", "why", "all", "any", "some", "more", "most", "very",
    "just", "also", "there", "here", "then", "than", "into", "out", "up", "down", "over", "its", "it's", "i'm", "don't",
    "going", "gonna", "okay", "ok", "yeah", "right", "like", "one", "two", "get", "got", "go", "say", "said", "know",
    "think", "really", "thing", "things", "let", "let's", "me", "my", "us", "them", "his", "her", "him", "want", "need",
    "lah", "lor", "leh", "meh", "hor", "ah", "um", "uh",
];

/// Lowercase word stems (crude suffix stripping, so "strategies" ~ "strategy").
pub fn terms(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric() && c != '\'')
        .map(|w| w.trim_matches('\'').to_lowercase())
        .filter(|w| w.chars().count() >= 3 && !STOP.contains(&w.as_str()) && !w.chars().all(|c| c.is_ascii_digit()))
        .map(|w| stem(&w))
        .collect()
}

fn stem(w: &str) -> String {
    for suf in ["ies", "ing", "ed", "es", "s", "ly"] {
        if let Some(b) = w.strip_suffix(suf)
            && b.chars().count() >= 4
        {
            return if suf == "ies" { format!("{b}y") } else { b.to_string() };
        }
    }
    w.to_string()
}

/// Matches what is being said to the slide it belongs to.
#[derive(Default)]
pub struct Follower {
    /// term -> weight, per page (tf-idf, normalised)
    pages: Vec<HashMap<String, f32>>,
    idf: HashMap<String, f32>,
    candidate: Option<(u32, u32)>,
}

pub struct Suggestion {
    pub page: u32,
    pub score: f32,
}

impl Follower {
    pub fn new(texts: &[String]) -> Self {
        let n = texts.len().max(1) as f32;
        let docs: Vec<Vec<String>> = texts.iter().map(|t| terms(t)).collect();
        let mut df: HashMap<String, f32> = HashMap::new();
        for d in &docs {
            let mut seen: Vec<&String> = d.iter().collect();
            seen.sort();
            seen.dedup();
            for t in seen {
                *df.entry(t.clone()).or_default() += 1.0;
            }
        }
        // terms on (almost) every slide (course code, lecturer name, footer) carry no signal
        let idf: HashMap<String, f32> = df.iter().map(|(t, &c)| (t.clone(), ((n + 1.0) / (c + 0.5)).ln().max(0.0))).collect();
        let pages = docs
            .iter()
            .map(|d| {
                let mut v: HashMap<String, f32> = HashMap::new();
                for t in d {
                    *v.entry(t.clone()).or_default() += 1.0;
                }
                for (t, w) in v.iter_mut() {
                    *w = (1.0 + w.ln()) * idf.get(t).copied().unwrap_or(0.0);
                }
                let norm = v.values().map(|w| w * w).sum::<f32>().sqrt().max(1e-6);
                v.values_mut().for_each(|w| *w /= norm);
                v
            })
            .collect();
        Self { pages, idf, candidate: None }
    }

    pub fn ready(&self) -> bool {
        !self.pages.is_empty()
    }

    /// Similarity of the recent speech to every page.
    pub fn scores(&self, recent: &[(String, f32)]) -> Vec<f32> {
        let mut q: HashMap<String, f32> = HashMap::new();
        for (text, weight) in recent {
            for t in terms(text) {
                if let Some(idf) = self.idf.get(&t) {
                    *q.entry(t).or_default() += weight * idf;
                }
            }
        }
        let norm = q.values().map(|w| w * w).sum::<f32>().sqrt();
        if norm < 1e-6 {
            return vec![0.0; self.pages.len()];
        }
        self.pages.iter().map(|p| q.iter().map(|(t, w)| w * p.get(t).copied().unwrap_or(0.0)).sum::<f32>() / norm).collect()
    }

    /// Decide whether to move from `current`. `recent` = (text, weight) of the last lines,
    /// newer lines weighted higher. Moves only when another slide clearly and repeatedly fits
    /// better (lecturers mostly go forward, so nearby later slides get a small bonus).
    pub fn update(&mut self, current: u32, recent: &[(String, f32)]) -> Option<Suggestion> {
        let scores = self.scores(recent);
        if scores.is_empty() {
            return None;
        }
        let dist = |p: u32| p as i64 - current as i64;
        let near = |p: u32| (-1..=3).contains(&dist(p));
        let bonus = |p: u32| -> f32 {
            match dist(p) {
                0 => 1.0,
                1 => 1.15,
                2..=3 => 1.05,
                -1 => 1.0,
                _ => 0.75,
            }
        };
        let cur = scores.get(current as usize).copied().unwrap_or(0.0);
        let (best, best_score) = scores
            .iter()
            .enumerate()
            .map(|(i, &s)| (i as u32, s * bonus(i as u32)))
            .max_by(|a, b| a.1.total_cmp(&b.1))?;
        // Jumping far (skipping ahead or going back a lot) is rare in a lecture and shared
        // vocabulary ("engineers", "economic") easily fakes it, so it needs much more evidence.
        let (min, margin, needed) = if near(best) { (0.12, 1.25, 2) } else { (0.25, 1.6, 3) };
        if best == current || best_score < min || best_score < cur * margin + 0.03 {
            self.candidate = None;
            return None;
        }
        let streak = match self.candidate {
            Some((p, n)) if p == best => n + 1,
            _ => 1,
        };
        self.candidate = Some((best, streak));
        if streak >= needed {
            self.candidate = None;
            Some(Suggestion { page: best, score: best_score })
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follows_matching_slide() {
        let texts = vec![
            "ECON101 Lecture 3: Introduction to Markets".to_string(),
            "Supply and demand: buyers, sellers, market price".to_string(),
            "Elasticity: how quantity responds to price changes".to_string(),
            "Problem set 2: questions due next Friday, discuss in tutorial".to_string(),
        ];
        let mut f = Follower::new(&texts);
        let said = |s: &str| vec![(s.to_string(), 1.0)];
        let talk = said("so buyers and sellers meet in the market, and supply and demand set the price");
        assert!(f.update(0, &talk).is_none(), "needs two confirmations");
        assert_eq!(f.update(0, &talk).map(|s| s.page), Some(1));
        let talk = said("now problem set two, the questions are due next Friday, we discuss them in the tutorial");
        f.update(1, &talk);
        assert_eq!(f.update(1, &talk).map(|s| s.page), Some(3));
        // a far jump needs three confirmations
        let talk = said("supply and demand again, buyers and sellers and the market price");
        assert!(f.update(3, &talk).is_none() && f.update(3, &talk).is_none());
        assert_eq!(f.update(3, &talk).map(|s| s.page), Some(1));
        // chit-chat doesn't move the slide
        let talk = said("okay can everyone hear me alright");
        assert!(f.update(3, &talk).is_none() && f.update(3, &talk).is_none());
    }

    /// VOXLOG_PDF=<file.pdf>: open with Windows, render page 1 and OCR the first pages.
    #[test]
    fn real_pdf() {
        let Ok(p) = std::env::var("VOXLOG_PDF") else { return };
        init_winrt();
        let d = Deck::open(Path::new(&p)).unwrap();
        let n = d.pages().unwrap();
        println!("pages: {n}");
        let img = d.render(0, 1280).unwrap();
        println!("page 1: {}x{} ({} bytes)", img.width, img.height, img.rgba.len());
        let ocr = OcrEngine::TryCreateFromUserProfileLanguages().unwrap();
        if let Ok(out) = std::env::var("VOXLOG_PDF_DUMP") {
            let all: Vec<String> = (0..n).map(|i| format!("=== {}
{}", i + 1, d.text(i, &ocr).unwrap_or_default())).collect();
            std::fs::write(out, all.join("
")).unwrap();
        }
        for i in 0..n.min(4) {
            let t = std::time::Instant::now();
            let text = d.text(i, &ocr).unwrap();
            println!("--- page {} ({:.2}s): {}", i + 1, t.elapsed().as_secs_f32(), text.chars().take(160).collect::<String>());
        }
    }
}

#[cfg(test)]
mod replay {
    /// VOXLOG_FOLLOW_SESSION=<session.json>: replay a recorded session's lines through the
    /// follower the way the GUI does and print where it would turn the slides.
    #[test]
    fn replay_session() {
        let Ok(p) = std::env::var("VOXLOG_FOLLOW_SESSION") else { return };
        let s: crate::session::Session = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
        let deck = s.slides.as_ref().unwrap();
        let mut f = super::Follower::new(&deck.text);
        let mut page = deck.timeline.first().map(|c| c.page).unwrap_or(0);
        for n in 1..=s.segments.len() {
            let segs = &s.segments[..n];
            let latest = segs[n - 1].start_ms;
            let recent: Vec<(String, f32)> = segs
                .iter()
                .rev()
                .take_while(|x| latest.saturating_sub(x.start_ms) <= 60_000)
                .map(|x| (x.text.clone(), 0.5f32.powf(latest.saturating_sub(x.start_ms) as f32 / 20_000.0)))
                .collect();
            if let Some(sug) = f.update(page, &recent) {
                println!("{} -> slide {} (score {:.2})", crate::session::fmt_ts(latest, false), sug.page + 1, sug.score);
                page = sug.page;
            }
        }
        println!("final slide {}", page + 1);
    }
}
