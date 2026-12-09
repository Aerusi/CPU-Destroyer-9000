//! Session save files (JSON), voice profiles, and transcript export.

use crate::speaker::{Match, MatchParams, VoicePrint, choose, score};
use anyhow::{Context, Result, bail};
use chrono::{DateTime, Local};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

pub const MAX_CENTROID_WEIGHT: f32 = 120.0;
/// Minimum speech (seconds) in a segment for it to update a speaker's voiceprint.
pub const MIN_UPDATE_SECS: f32 = 1.0;
/// Match score (<= 1.0 = same speaker) below which a match counts as confident.
pub const CONFIDENT_SCORE: f32 = 0.8;
/// Overlap marker for a second voice that doesn't match any known speaker.
pub const ANOTHER_VOICE: u32 = 0;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Speaker {
    pub id: u32,
    pub name: Option<String>,
    pub voiceprint: VoicePrint,
    #[serde(default)]
    pub total_ms: u64,
    /// Name of the saved voice profile this speaker was recognised as, if any.
    #[serde(default)]
    pub profile: Option<String>,
}

impl Speaker {
    pub fn label(&self) -> String {
        self.name.clone().unwrap_or_else(|| format!("Speaker {}", self.id))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Segment {
    pub start_ms: u64,
    pub end_ms: u64,
    pub speaker: u32,
    /// Other speakers heard at the same time (overlapping speech).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub overlap: Vec<u32>,
    /// Spoken language when it isn't English (multilingual models with language detection).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    pub text: String,
    /// Your note on this line.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// The transcribed text before you amended it (set = edited by you; never auto-cleaned).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub original: Option<String>,
    /// Lecture slide (0-based page) showing when this was said.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slide: Option<u32>,
    pub recorded_at: DateTime<Local>,
    #[serde(default)]
    pub voiceprint: Option<VoicePrint>,
    #[serde(default)]
    pub speaker_distance: Option<f32>,
    /// How sure the transcriber was of the text, 0..1 (None in sessions from older versions).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
}

impl Segment {
    pub fn edited(&self) -> bool {
        self.original.is_some()
    }

    /// Replace the text by hand, remembering what was transcribed.
    pub fn amend(&mut self, text: &str) {
        let text = text.trim();
        if text == self.text {
            return;
        }
        if self.original.is_none() {
            self.original = Some(std::mem::take(&mut self.text));
        }
        self.text = text.to_string();
        if self.original.as_deref() == Some(text) {
            self.original = None; // changed back
        }
    }
}

/// A pen/highlighter stroke on a slide; points are relative to the page (0..1).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Stroke {
    pub color: [u8; 4],
    pub width: f32,
    pub points: Vec<[f32; 2]>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SlideChange {
    pub at_ms: u64,
    pub page: u32,
}

/// The lecture slides used in a session, with your annotations.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Deck {
    pub path: String,
    pub pages: u32,
    /// Recognised text per page (cached so the PDF isn't read again).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub text: Vec<String>,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub notes: std::collections::BTreeMap<u32, String>,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub strokes: std::collections::BTreeMap<u32, Vec<Stroke>>,
    /// When each slide came up (session timeline).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub timeline: Vec<SlideChange>,
}

impl Deck {
    /// The slide showing at `ms` on the session timeline.
    pub fn slide_at(&self, ms: u64) -> Option<u32> {
        self.timeline.iter().take_while(|c| c.at_ms <= ms).last().map(|c| c.page)
    }

    pub fn record_change(&mut self, at_ms: u64, page: u32) {
        if self.timeline.last().is_some_and(|c| c.page == page) {
            return;
        }
        // keep the timeline ordered (a later correction replaces anything after it)
        self.timeline.retain(|c| c.at_ms < at_ms);
        self.timeline.push(SlideChange { at_ms, page });
    }
}

/// A note not attached to a line, at a point on the session timeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Note {
    pub at_ms: u64,
    pub text: String,
    pub created_at: DateTime<Local>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Run {
    pub started_at: DateTime<Local>,
    pub ended_at: Option<DateTime<Local>>,
    pub source: String,
    pub offset_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Session {
    pub version: u32,
    pub id: String,
    pub title: String,
    pub created_at: DateTime<Local>,
    pub updated_at: DateTime<Local>,
    pub model: String,
    pub language: Option<String>,
    /// Total audio duration processed so far; new runs continue the timeline from here.
    pub total_audio_ms: u64,
    pub speakers: Vec<Speaker>,
    pub segments: Vec<Segment>,
    /// Standalone notes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<Note>,
    /// Lecture slides and annotations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slides: Option<Deck>,
    pub runs: Vec<Run>,
    /// Speaker merges performed in this process (from -> into), not saved.
    #[serde(skip)]
    merged: std::collections::HashMap<u32, u32>,
}

impl Session {
    /// Delete a transcript line (and its speaking time from the speaker's total).
    pub fn remove_segment(&mut self, i: usize) -> Segment {
        let seg = self.segments.remove(i);
        if let Some(sp) = self.speakers.iter_mut().find(|s| s.id == seg.speaker) {
            sp.total_ms = sp.total_ms.saturating_sub(seg.end_ms.saturating_sub(seg.start_ms));
        }
        seg
    }

    pub fn new(title: Option<String>, model: &str, language: Option<String>) -> Self {
        let now = Local::now();
        let id = now.format("%Y%m%d-%H%M%S").to_string();
        Self {
            version: 1,
            title: title.unwrap_or_else(|| format!("Session {}", now.format("%Y-%m-%d %H:%M"))),
            id,
            created_at: now,
            updated_at: now,
            model: model.to_string(),
            language,
            total_audio_ms: 0,
            speakers: Vec::new(),
            segments: Vec::new(),
            notes: Vec::new(),
            slides: None,
            runs: Vec::new(),
            merged: Default::default(),
        }
    }

    pub fn speaker(&self, id: u32) -> Option<&Speaker> {
        self.speakers.iter().find(|s| s.id == id)
    }

    pub fn speaker_label(&self, id: u32) -> String {
        self.speaker(id).map(|s| s.label()).unwrap_or_else(|| format!("Speaker {id}"))
    }

    /// "Alice" or, with overlapping speech, "Alice (+Bob)".
    pub fn segment_label(&self, seg: &Segment) -> String {
        let mut l = self.speaker_label(seg.speaker);
        if !seg.overlap.is_empty() {
            let others: Vec<String> = seg
                .overlap
                .iter()
                .map(|&o| if o == ANOTHER_VOICE { "another voice".to_string() } else { self.speaker_label(o) })
                .collect();
            l += &format!(" (+{})", others.join(", +"));
        }
        l
    }

    /// Resolve a speaker reference: numeric id, or (case-insensitive) name/label.
    pub fn find_speaker(&self, r: &str) -> Result<u32> {
        let r = r.trim();
        let rl = r.to_lowercase();
        if let Some(s) = self.speakers.iter().find(|s| {
            r.parse::<u32>().ok() == Some(s.id) || s.label().to_lowercase() == rl
        }) {
            return Ok(s.id);
        }
        bail!(
            "no speaker '{r}' in this session (speakers: {})",
            self.speakers.iter().map(|s| format!("{} [{}]", s.label(), s.id)).collect::<Vec<_>>().join(", ")
        )
    }

    fn next_speaker_id(&self) -> u32 {
        self.speakers.iter().map(|s| s.id).max().unwrap_or(0) + 1
    }

    /// Assign a voiceprint to a speaker (existing, from a saved profile, or new).
    /// Returns (speaker id, distance).
    pub fn assign_speaker(
        &mut self,
        vp: Option<&VoicePrint>,
        dur_ms: u64,
        profiles: &Profiles,
        params: &MatchParams,
    ) -> (u32, Option<f32>) {
        let Some(vp) = vp else {
            // Not enough voiced audio to tell: attribute to the previous speaker.
            let id = match self.segments.last() {
                Some(s) => s.speaker,
                None => self.new_speaker(None, None, None),
            };
            if let Some(s) = self.speakers.iter_mut().find(|s| s.id == id) {
                s.total_ms += dur_ms;
            }
            return (id, None);
        };
        let in_session: Vec<&str> =
            self.speakers.iter().filter_map(|s| s.profile.as_deref()).collect();
        let avail: Vec<&Profile> = profiles
            .profiles
            .iter()
            .filter(|p| !in_session.contains(&p.name.as_str()))
            .collect();
        let speaker_prints: Vec<&VoicePrint> = self.speakers.iter().map(|s| &s.voiceprint).collect();
        let profile_prints: Vec<&VoicePrint> = avail.iter().map(|p| &p.voiceprint).collect();
        let (m, dist) = choose(vp, &speaker_prints, &profile_prints, params);
        let id = match m {
            Match::Existing(i) => {
                let s = &mut self.speakers[i];
                if s.voiceprint.is_empty() {
                    s.voiceprint = vp.clone();
                } else if vp.weight >= MIN_UPDATE_SECS && dist <= CONFIDENT_SCORE {
                    // Only confident matches on enough speech update the speaker's voiceprint;
                    // otherwise one borderline match could drag it towards someone else's
                    // voice and snowball into everyone becoming the same speaker.
                    s.voiceprint = s.voiceprint.merge(vp, MAX_CENTROID_WEIGHT);
                }
                s.id
            }
            Match::Profile(j) => {
                let p = avail[j];
                let print = p.voiceprint.merge(vp, MAX_CENTROID_WEIGHT);
                let (name, pname) = (p.name.clone(), p.name.clone());
                self.new_speaker(Some(name), Some(pname), Some(print))
            }
            Match::New => self.new_speaker(None, None, Some(vp.clone())),
        };
        if let Some(s) = self.speakers.iter_mut().find(|s| s.id == id) {
            s.total_ms += dur_ms;
        }
        let mut id = id;
        for (from, into) in self.consolidate(params.threshold) {
            if id == from {
                id = into;
            }
        }
        (id, dist.is_finite().then_some(dist))
    }

    /// Merge speaker clusters whose centroids have become close enough to be the same
    /// person (early clusters built from short utterances are noisy). Two speakers with
    /// different names are never merged. Returns the (from, into) merges performed.
    pub fn consolidate(&mut self, threshold: f32) -> Vec<(u32, u32)> {
        let mut merges = Vec::new();
        loop {
            let mut best: Option<(u32, u32, f32)> = None;
            for a in 0..self.speakers.len() {
                for b in a + 1..self.speakers.len() {
                    let (sa, sb) = (&self.speakers[a], &self.speakers[b]);
                    if sa.voiceprint.is_empty() || sb.voiceprint.is_empty() {
                        continue;
                    }
                    if let (Some(x), Some(y)) = (&sa.name, &sb.name)
                        && x != y {
                            continue;
                        }
                    let sc = score(&sa.voiceprint, &sb.voiceprint, threshold);
                    if sc <= 1.0 && best.is_none_or(|b| sc < b.2) {
                        let (keep, gone) = if sa.id < sb.id { (sa.id, sb.id) } else { (sb.id, sa.id) };
                        best = Some((gone, keep, sc));
                    }
                }
            }
            let Some((from, into, _)) = best else { break };
            if self.merge_speakers(from, into).is_err() {
                break;
            }
            for m in merges.iter_mut() {
                let m: &mut (u32, u32) = m;
                if m.1 == from {
                    m.1 = into;
                }
            }
            merges.push((from, into));
        }
        merges
    }

    fn new_speaker(&mut self, name: Option<String>, profile: Option<String>, vp: Option<VoicePrint>) -> u32 {
        let id = self.next_speaker_id();
        self.speakers.push(Speaker {
            id,
            name,
            voiceprint: vp.unwrap_or_default(),
            total_ms: 0,
            profile,
        });
        id
    }

    pub fn rename_speaker(&mut self, id: u32, name: &str) -> Result<()> {
        let s = self.speakers.iter_mut().find(|s| s.id == id).context("no such speaker")?;
        s.name = Some(name.to_string());
        Ok(())
    }

    /// Merge speaker `from` into `into`.
    /// Follow speaker merges to the id a speaker currently lives under.
    pub fn resolve_merged(&self, mut id: u32) -> u32 {
        while let Some(&n) = self.merged.get(&id) {
            id = n;
        }
        id
    }

    pub fn merge_speakers(&mut self, from: u32, into: u32) -> Result<()> {
        if from == into {
            bail!("cannot merge a speaker into itself");
        }
        let fi = self.speakers.iter().position(|s| s.id == from).context("no such speaker")?;
        let f = self.speakers.remove(fi);
        let t = self.speakers.iter_mut().find(|s| s.id == into).context("no such speaker")?;
        t.voiceprint = if t.voiceprint.is_empty() {
            f.voiceprint
        } else if f.voiceprint.is_empty() {
            t.voiceprint.clone()
        } else {
            t.voiceprint.merge(&f.voiceprint, MAX_CENTROID_WEIGHT)
        };
        t.total_ms += f.total_ms;
        self.merged.insert(from, into);
        if t.name.is_none() {
            t.name = f.name;
        }
        if t.profile.is_none() {
            t.profile = f.profile;
        }
        for seg in &mut self.segments {
            if seg.speaker == from {
                seg.speaker = into;
            }
            for o in seg.overlap.iter_mut() {
                if *o == from {
                    *o = into;
                }
            }
            let main = seg.speaker;
            seg.overlap.retain(|&o| o != main);
            seg.overlap.dedup();
        }
        Ok(())
    }

    /// Re-run speaker assignment over all stored segment voiceprints, optionally forcing
    /// the number of speakers by merging the closest clusters.
    pub fn recluster(&mut self, profiles: &Profiles, params: &MatchParams, target: Option<usize>) {
        let segs = std::mem::take(&mut self.segments);
        self.speakers.clear();
        for mut seg in segs {
            seg.overlap.clear();
            let dur = seg.end_ms - seg.start_ms;
            let (id, d) = self.assign_speaker(seg.voiceprint.as_ref(), dur, profiles, params);
            seg.speaker = id;
            seg.speaker_distance = d;
            self.segments.push(seg);
        }
        if let Some(n) = target {
            while self.speakers.len() > n.max(1) {
                let mut best = (0, 0, f32::INFINITY);
                for a in 0..self.speakers.len() {
                    for b in a + 1..self.speakers.len() {
                        let d = self.speakers[a].voiceprint.distance(&self.speakers[b].voiceprint);
                        if d < best.2 {
                            best = (a, b, d);
                        }
                    }
                }
                let (from, into) = (self.speakers[best.1].id, self.speakers[best.0].id);
                if self.merge_speakers(from, into).is_err() {
                    break;
                }
            }
        }
    }
}

/// Remove control characters (e.g. terminal escape sequences) from model output.
pub fn sanitize(text: &str) -> String {
    text.chars()
        .filter(|c| !c.is_control())
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn fmt_ts(ms: u64, srt: bool) -> String {
    let (h, m, s, r) = (ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000);
    if srt { format!("{h:02}:{m:02}:{s:02},{r:03}") } else { format!("{h:02}:{m:02}:{s:02}") }
}

#[derive(Debug, Clone, Copy, clap::ValueEnum)]
pub enum Format {
    Txt,
    Md,
    Srt,
    Json,
}

/// Transcript lines and standalone notes in time order.
pub enum Entry<'a> {
    Line(usize, &'a Segment),
    Note(usize, &'a Note),
}

impl Session {
    pub fn entries(&self) -> Vec<Entry<'_>> {
        let mut v: Vec<(u64, u8, Entry)> = self.segments.iter().enumerate().map(|(i, s)| (s.start_ms, 0, Entry::Line(i, s))).collect();
        v.extend(self.notes.iter().enumerate().map(|(i, n)| (n.at_ms, 1, Entry::Note(i, n))));
        v.sort_by_key(|e| (e.0, e.1));
        v.into_iter().map(|e| e.2).collect()
    }
}

pub fn export(s: &Session, fmt: Format) -> Result<String> {
    let mut o = String::new();
    match fmt {
        Format::Json => o = serde_json::to_string_pretty(s)?,
        Format::Txt => {
            o += &format!("{}\n{}\n\n", s.title, s.created_at.format("%Y-%m-%d %H:%M"));
            for e in s.entries() {
                match e {
                    Entry::Line(_, seg) => {
                        let lang = seg.language.as_deref().map(|l| format!(" [{l}]")).unwrap_or_default();
                        o += &format!("[{}]{lang} {}: {}\n", fmt_ts(seg.start_ms, false), s.segment_label(seg), seg.text);
                        if let Some(n) = &seg.note {
                            o += &format!("           NOTE: {n}\n");
                        }
                    }
                    Entry::Note(_, n) => o += &format!("[{}] NOTE: {}\n", fmt_ts(n.at_ms, false), n.text),
                }
            }
        }
        Format::Md => {
            o += &format!("# {}\n\n*{}* · model `{}`\n\n", s.title, s.created_at.format("%Y-%m-%d %H:%M"), s.model);
            o += "## Speakers\n\n";
            for sp in &s.speakers {
                o += &format!("- **{}** — {:.0}s\n", sp.label(), sp.total_ms as f64 / 1000.0);
            }
            o += "\n## Transcript\n\n";
            if let Some(d) = &s.slides {
                o += &format!("Slides: `{}` ({} pages)\n\n", d.path, d.pages);
            }
            let mut last: Option<String> = None;
            let mut last_slide: Option<u32> = None;
            for e in s.entries() {
                match e {
                    Entry::Line(_, seg) => {
                        if let (Some(deck), Some(sl)) = (&s.slides, seg.slide)
                            && last_slide != Some(sl)
                        {
                            last_slide = Some(sl);
                            o += &format!("\n### Slide {}\n", sl + 1);
                            if let Some(n) = deck.notes.get(&sl) {
                                o += &format!("\n> 🗒 {}\n", n.replace('\n', "\n> "));
                            }
                            last = None;
                        }
                        let label = s.segment_label(seg);
                        if last.as_deref() != Some(label.as_str()) {
                            o += &format!("\n**{}** `{}`\n\n", label, fmt_ts(seg.start_ms, false));
                            last = Some(label);
                        }
                        o += &format!("{}\n", seg.text);
                        if let Some(n) = &seg.note {
                            o += &format!("\n> 📝 {n}\n\n");
                        }
                    }
                    Entry::Note(_, n) => {
                        o += &format!("\n> 📝 `{}` {}\n\n", fmt_ts(n.at_ms, false), n.text);
                        last = None;
                    }
                }
            }
        }
        Format::Srt => {
            for (i, seg) in s.segments.iter().enumerate() {
                o += &format!(
                    "{}\n{} --> {}\n{}: {}{}\n\n",
                    i + 1,
                    fmt_ts(seg.start_ms, true),
                    fmt_ts(seg.end_ms, true),
                    s.segment_label(seg),
                    seg.text,
                    seg.note.as_deref().map(|n| format!("\n[{n}]")).unwrap_or_default()
                );
            }
        }
    }
    Ok(o)
}

// ---------------------------------------------------------------- storage

#[derive(Clone)]
pub struct Store {
    pub root: PathBuf,
}

impl Store {
    pub fn new(root: PathBuf) -> Result<Self> {
        fs::create_dir_all(root.join("sessions"))
            .with_context(|| format!("creating data directory {}", root.display()))?;
        Ok(Self { root })
    }

    pub fn session_path(&self, id: &str) -> PathBuf {
        self.root.join("sessions").join(format!("{id}.json"))
    }

    pub fn audio_path(&self, id: &str) -> PathBuf {
        self.root.join("sessions").join(format!("{id}.wav"))
    }

    pub fn save(&self, s: &Session) -> Result<()> {
        write_atomic(&self.session_path(&s.id), &serde_json::to_vec_pretty(s)?)
    }

    pub fn list(&self) -> Result<Vec<Session>> {
        let mut v = Vec::new();
        for e in fs::read_dir(self.root.join("sessions"))? {
            let p = e?.path();
            if p.extension().is_some_and(|x| x == "json") {
                match fs::read(&p).map_err(anyhow::Error::from).and_then(|d| Ok(serde_json::from_slice::<Session>(&d)?)) {
                    Ok(s) => v.push(s),
                    Err(e) => eprintln!("warning: skipping {}: {e}", p.display()),
                }
            }
        }
        v.sort_by_key(|s| s.created_at);
        Ok(v)
    }

    /// Resolve a session reference: exact id, unique id prefix, title (case-insensitive),
    /// or "last"/"latest".
    pub fn resolve(&self, r: &str) -> Result<Session> {
        let all = self.list()?;
        if all.is_empty() {
            bail!("there are no saved sessions yet");
        }
        if r == "last" || r == "latest" {
            return Ok(all.last().unwrap().clone());
        }
        if let Some(s) = all.iter().find(|s| s.id == r) {
            return Ok(s.clone());
        }
        let rl = r.to_lowercase();
        let m: Vec<&Session> = all
            .iter()
            .filter(|s| s.id.starts_with(r) || s.title.to_lowercase() == rl)
            .collect();
        match m.len() {
            1 => Ok(m[0].clone()),
            0 => bail!("no session matches '{r}' (see `cpu-destroyer-9000 sessions`)"),
            _ => bail!("'{r}' is ambiguous: {}", m.iter().map(|s| s.id.as_str()).collect::<Vec<_>>().join(", ")),
        }
    }

    pub fn delete(&self, id: &str) -> Result<()> {
        fs::remove_file(self.session_path(id))?;
        let _ = fs::remove_file(self.audio_path(id));
        Ok(())
    }

    pub fn profiles_path(&self) -> PathBuf {
        self.root.join("profiles.json")
    }

    pub fn load_profiles(&self) -> Result<Profiles> {
        let p = self.profiles_path();
        if !p.exists() {
            return Ok(Profiles::default());
        }
        serde_json::from_slice(&fs::read(&p)?).with_context(|| format!("parsing {}", p.display()))
    }

    pub fn save_profiles(&self, p: &Profiles) -> Result<()> {
        write_atomic(&self.profiles_path(), &serde_json::to_vec_pretty(p)?)
    }
}

fn write_atomic(path: &Path, data: &[u8]) -> Result<()> {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, data)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Profile {
    pub name: String,
    pub voiceprint: VoicePrint,
    pub created_at: DateTime<Local>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Profiles {
    pub profiles: Vec<Profile>,
}

impl Profiles {
    pub fn upsert(&mut self, name: &str, vp: VoicePrint) {
        if let Some(p) = self.profiles.iter_mut().find(|p| p.name.eq_ignore_ascii_case(name)) {
            p.voiceprint = vp;
        } else {
            self.profiles.push(Profile { name: name.to_string(), voiceprint: vp, created_at: Local::now() });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Test print: points on a circle; x values ~5 apart are different speakers.
    fn vp(x: f32) -> VoicePrint {
        let a = x / 3.0;
        VoicePrint { emb: vec![a.cos(), a.sin(), 0.0], log_f0: None, weight: 3.0 }
    }

    fn params() -> MatchParams {
        MatchParams { threshold: 1.0, max_speakers: None }
    }

    fn add(s: &mut Session, v: f32, profiles: &Profiles) -> u32 {
        let p = vp(v);
        let start = s.total_audio_ms;
        let (id, d) = s.assign_speaker(Some(&p), 1000, profiles, &params());
        s.segments.push(Segment {
            start_ms: start,
            end_ms: start + 1000,
            speaker: id,
            overlap: vec![],
            language: None,
            text: format!("text {v}"),
            note: None,
            original: None,
            slide: None,
            recorded_at: Local::now(),
            voiceprint: Some(p),
            speaker_distance: d,
            confidence: None,
        });
        s.total_audio_ms += 1000;
        id
    }

    #[test]
    fn diarization_rename_merge_roundtrip() {
        let profiles = Profiles::default();
        let mut s = Session::new(Some("t".into()), "tiny.en", None);
        let a = add(&mut s, 0.0, &profiles);
        let b = add(&mut s, 5.0, &profiles);
        assert_ne!(a, b);
        assert_eq!(add(&mut s, 0.1, &profiles), a);
        assert_eq!(add(&mut s, 5.1, &profiles), b);
        s.rename_speaker(a, "Alice").unwrap();
        assert_eq!(s.find_speaker("alice").unwrap(), a);
        assert_eq!(s.find_speaker(&b.to_string()).unwrap(), b);
        let txt = export(&s, Format::Txt).unwrap();
        assert!(txt.contains("Alice: text 0"));
        s.merge_speakers(b, a).unwrap();
        assert_eq!(s.speakers.len(), 1);
        assert!(s.segments.iter().all(|x| x.speaker == a));

        let dir = std::env::temp_dir().join(format!("voxlog_test_{}", std::process::id()));
        let store = Store::new(dir.clone()).unwrap();
        store.save(&s).unwrap();
        let l = store.resolve("last").unwrap();
        assert_eq!(l.segments.len(), 4);
        assert_eq!(l.speaker_label(a), "Alice");
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn profiles_name_new_speakers() {
        let mut profiles = Profiles::default();
        profiles.upsert("Bob", vp(5.0));
        let mut s = Session::new(None, "tiny.en", None);
        let a = add(&mut s, 0.0, &profiles);
        let b = add(&mut s, 5.05, &profiles);
        assert_eq!(s.speaker_label(a), "Speaker 1");
        assert_eq!(s.speaker_label(b), "Bob");
        assert_eq!(add(&mut s, 5.1, &profiles), b);
    }

    #[test]
    fn recluster_to_target() {
        let profiles = Profiles::default();
        let mut s = Session::new(None, "tiny.en", None);
        for v in [0.0, 5.0, 10.0, 0.1, 5.1] {
            add(&mut s, v, &profiles);
        }
        assert_eq!(s.speakers.len(), 3);
        s.recluster(&profiles, &params(), Some(2));
        assert_eq!(s.speakers.len(), 2);
        assert_eq!(s.segments.len(), 5);
    }

    #[test]
    fn sanitize_strips_escapes() {
        assert_eq!(sanitize("hi\u{1b}[31m there\n\u{7}"), "hi[31m there");
        assert_eq!(fmt_ts(3_723_456, true), "01:02:03,456");
    }
}
