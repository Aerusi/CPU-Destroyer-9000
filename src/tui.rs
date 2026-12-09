//! Interactive terminal view: live transcript, amend lines, add notes, name speakers.

use crate::pipeline::Engine;
use crate::recorder::{Recorder, Status};
use crate::refine;
use crate::session::{Entry, Note, fmt_ts};
use anyhow::Result;
use chrono::Local;
use ratatui::Frame;
use ratatui::crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::layout::{Constraint, Layout, Position, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, List, ListItem, ListState, Paragraph};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use unicode_width::UnicodeWidthChar;

static ACTIVE: AtomicBool = AtomicBool::new(false);

/// Put the terminal back to normal (used by the crash handler).
pub fn restore_terminal() {
    if ACTIVE.swap(false, Ordering::SeqCst) {
        ratatui::restore();
    }
}

const COLORS: [Color; 8] =
    [Color::Cyan, Color::Green, Color::Magenta, Color::Yellow, Color::LightBlue, Color::LightRed, Color::LightCyan, Color::LightGreen];

/// Confidence colour (light, easy to read on dark terminals): green when sure, yellow when
/// unsure, red when probably wrong.
fn confidence_color(c: f32) -> Color {
    if c >= 0.75 {
        Color::Rgb(144, 238, 144) // light green
    } else if c >= 0.5 {
        Color::Rgb(255, 236, 139) // light yellow
    } else {
        Color::Rgb(255, 160, 160) // light red
    }
}

fn speaker_color(id: u32) -> Color {
    COLORS[(id as usize).saturating_sub(1) % COLORS.len()]
}

#[derive(Clone, Copy, PartialEq)]
enum Item {
    Line(usize),
    Note(usize),
}

enum Target {
    Text(usize),
    LineNote(usize),
    Note(Option<usize>, u64),
    Speaker(u32),
}

struct Input {
    target: Target,
    title: String,
    buf: Vec<char>,
    cur: usize,
}

impl Input {
    fn new(target: Target, title: String, text: &str) -> Self {
        let buf: Vec<char> = text.chars().collect();
        Self { cur: buf.len(), buf, target, title }
    }

    fn text(&self) -> String {
        self.buf.iter().collect::<String>().trim().to_string()
    }

    fn key(&mut self, k: &KeyEvent) {
        match k.code {
            KeyCode::Char('u') if k.modifiers.contains(KeyModifiers::CONTROL) => {
                self.buf.clear();
                self.cur = 0;
            }
            KeyCode::Char(c) => {
                self.buf.insert(self.cur, c);
                self.cur += 1;
            }
            KeyCode::Backspace if self.cur > 0 => {
                self.cur -= 1;
                self.buf.remove(self.cur);
            }
            KeyCode::Delete if self.cur < self.buf.len() => {
                self.buf.remove(self.cur);
            }
            KeyCode::Left => self.cur = self.cur.saturating_sub(1),
            KeyCode::Right => self.cur = (self.cur + 1).min(self.buf.len()),
            KeyCode::Home => self.cur = 0,
            KeyCode::End => self.cur = self.buf.len(),
            _ => {}
        }
    }
}

enum RefineState {
    Off,
    Running(usize, usize),
    Done(usize),
    Failed(String),
}

struct Ui {
    sel: usize,
    follow: bool,
    input: Option<Input>,
    flash: Option<(String, Instant)>,
    list: ListState,
    refine: RefineState,
    seen_msgs: usize,
    /// When q was pressed once (a second press within a few seconds confirms).
    confirm_quit: Option<Instant>,
    /// Line index and time of a first `d` press (a second press on the same line deletes it).
    confirm_delete: Option<(usize, Instant)>,
}

pub fn run(
    mut engine: Engine,
    mut rec: Option<Recorder>,
    stop: Arc<AtomicBool>,
    duration: Option<u64>,
    mut refine_cfg: Option<refine::Config>,
) -> Result<()> {
    engine.quiet = true;
    let mut term = ratatui::init();
    ACTIVE.store(true, Ordering::SeqCst);
    let mut ui = Ui { sel: 0, follow: true, input: None, flash: None, list: ListState::default(), refine: RefineState::Off, seen_msgs: 0, confirm_quit: None, confirm_delete: None };
    let mut refine: Option<refine::Handle> = None;
    let mut quit_when_done = false;
    let result = (|| -> Result<()> {
        loop {
            // window closed / duration reached
            if let Some(r) = rec.as_mut() {
                let timed_out = duration.is_some_and(|d| r.elapsed() >= Duration::from_secs(d));
                if r.is_listening() && (stop.load(Ordering::SeqCst) || timed_out) {
                    r.stop();
                }
                if stop.load(Ordering::SeqCst) {
                    quit_when_done = true; // the console window is closing: save and go
                }
                if r.poll(&mut engine, Duration::ZERO)? && refine.is_none() && !quit_when_done
                    && let Some(cfg) = refine_cfg.take()
                {
                    ui.refine = RefineState::Running(0, engine.session.segments.len());
                    refine = Some(refine::spawn(cfg, &engine.session));
                }
            }
            if let Some(h) = &refine {
                let mut dirty = false;
                while let Ok(m) = h.rx.try_recv() {
                    match m {
                        refine::Msg::Progress { done, total } => ui.refine = RefineState::Running(done, total),
                        refine::Msg::Update { index, start_ms, text, confidence } => dirty |= refine::apply(&mut engine.session, index, start_ms, text, confidence),
                        refine::Msg::Done(Ok(n)) => ui.refine = RefineState::Done(n),
                        refine::Msg::Done(Err(e)) => ui.refine = RefineState::Failed(e),
                    }
                }
                if dirty {
                    engine.save()?;
                }
            }
            let rec_done = rec.as_ref().is_none_or(|r| matches!(r.status(), Status::Done));
            if quit_when_done && rec_done {
                break;
            }
            term.draw(|f| ui.draw(f, &engine, rec.as_ref()))?;
            if !event::poll(Duration::from_millis(60))? {
                continue;
            }
            let Event::Key(k) = event::read()? else { continue };
            if k.kind != KeyEventKind::Press {
                continue;
            }
            if ui.input.is_some() {
                ui.input_key(&k, &mut engine)?;
                continue;
            }
            let ctrl_c = k.code == KeyCode::Char('c') && k.modifiers.contains(KeyModifiers::CONTROL);
            // Esc never stops anything: it just brings you back to the live view.
            if k.code == KeyCode::Esc {
                ui.confirm_quit = None;
                if !ui.follow {
                    ui.follow = true;
                    ui.say("back to live");
                }
                continue;
            }
            if ctrl_c || k.code == KeyCode::Char('q') {
                // ask first: one stray key press shouldn't end a recording
                let confirmed = ui.confirm_quit.is_some_and(|t| t.elapsed() < Duration::from_secs(4));
                let listening = rec.as_ref().is_some_and(|r| r.is_listening());
                let finishing = rec.as_ref().is_some_and(|r| !r.is_listening() && !matches!(r.status(), Status::Done));
                if !confirmed {
                    ui.confirm_quit = Some(Instant::now());
                    ui.say(if listening {
                        "stop recording? press q again to stop (Esc to keep listening)"
                    } else if finishing {
                        "exit? press q again to exit as soon as the last chunks are done"
                    } else {
                        "exit? press q again to close (everything is saved)"
                    });
                    continue;
                }
                ui.confirm_quit = None;
                match rec.as_mut() {
                    Some(r) if r.is_listening() => {
                        r.stop();
                        ui.say("stopped listening; finishing the last chunks... (q twice to exit)");
                    }
                    Some(r) if !matches!(r.status(), Status::Done) => {
                        quit_when_done = true;
                        ui.say("will exit as soon as the last chunks are transcribed");
                    }
                    _ => break,
                }
                continue;
            }
            ui.confirm_quit = None;
            if k.code == KeyCode::Char('p') {
                match rec.as_mut() {
                    Some(r) if r.is_listening() => {
                        let pause = !r.is_paused();
                        r.set_paused(pause);
                        ui.say(if pause { "paused: nothing is recorded until you press p again" } else { "recording again" });
                    }
                    _ => ui.say("not recording"),
                }
                continue;
            }
            ui.key(&k, &mut engine, rec.as_ref())?;
        }
        Ok(())
    })();
    if let Some(h) = refine.take() {
        h.cancel();
    }
    let saved = engine.save();
    ratatui::restore();
    ACTIVE.store(false, Ordering::SeqCst);
    for m in &engine.messages {
        eprintln!("{m}");
    }
    eprintln!(
        "session '{}' ({}): {} lines, {} notes -> {}",
        engine.session.title,
        engine.session.id,
        engine.session.segments.len(),
        engine.session.notes.len() + engine.session.segments.iter().filter(|s| s.note.is_some()).count(),
        engine.store.session_path(&engine.session.id).display()
    );
    result.and(saved)
}

impl Ui {
    fn say(&mut self, msg: impl Into<String>) {
        self.flash = Some((msg.into(), Instant::now()));
    }

    fn items(engine: &Engine) -> Vec<Item> {
        engine
            .session
            .entries()
            .into_iter()
            .map(|e| match e {
                Entry::Line(i, _) => Item::Line(i),
                Entry::Note(i, _) => Item::Note(i),
            })
            .collect()
    }

    fn key(&mut self, k: &KeyEvent, engine: &mut Engine, rec: Option<&Recorder>) -> Result<()> {
        let items = Self::items(engine);
        let n = items.len();
        let page = 10;
        if k.code != KeyCode::Char('d') {
            self.confirm_delete = None;
        }
        match k.code {
            KeyCode::Up | KeyCode::Char('k') => self.move_to(self.sel.saturating_sub(1), n),
            KeyCode::Down | KeyCode::Char('j') => self.move_to(self.sel + 1, n),
            KeyCode::PageUp => self.move_to(self.sel.saturating_sub(page), n),
            KeyCode::PageDown => self.move_to(self.sel + page, n),
            KeyCode::Home | KeyCode::Char('g') => self.move_to(0, n),
            KeyCode::End | KeyCode::Char('G') => {
                self.follow = true;
                self.sel = n.saturating_sub(1);
            }
            KeyCode::Char('a') => {
                // note at "now" while following a recording, else at the selected line
                let at = match (rec, self.follow) {
                    (Some(r), true) if r.is_listening() => engine.offset_ms() + r.elapsed().as_millis() as u64,
                    _ => match items.get(self.sel) {
                        Some(Item::Line(i)) => engine.session.segments[*i].start_ms,
                        Some(Item::Note(i)) => engine.session.notes[*i].at_ms,
                        None => engine.session.total_audio_ms,
                    },
                };
                self.input = Some(Input::new(Target::Note(None, at), format!("New note at {}", fmt_ts(at, false)), ""));
            }
            KeyCode::Char('e') | KeyCode::Enter => match items.get(self.sel) {
                Some(Item::Line(i)) => {
                    let s = &engine.session.segments[*i];
                    self.input = Some(Input::new(Target::Text(*i), format!("Amend line at {}", fmt_ts(s.start_ms, false)), &s.text));
                }
                Some(Item::Note(i)) => {
                    let nt = &engine.session.notes[*i];
                    self.input = Some(Input::new(Target::Note(Some(*i), nt.at_ms), "Edit note".into(), &nt.text));
                }
                None => {}
            },
            KeyCode::Char('n') => match items.get(self.sel) {
                Some(Item::Line(i)) => {
                    let s = &engine.session.segments[*i];
                    let cur = s.note.clone().unwrap_or_default();
                    self.input = Some(Input::new(Target::LineNote(*i), format!("Note on line at {}", fmt_ts(s.start_ms, false)), &cur));
                }
                Some(Item::Note(i)) => {
                    let nt = &engine.session.notes[*i];
                    self.input = Some(Input::new(Target::Note(Some(*i), nt.at_ms), "Edit note".into(), &nt.text));
                }
                None => self.say("nothing selected yet"),
            },
            KeyCode::Char('s') => {
                if let Some(Item::Line(i)) = items.get(self.sel) {
                    let id = engine.session.segments[*i].speaker;
                    let cur = engine.session.speaker(id).and_then(|s| s.name.clone()).unwrap_or_default();
                    self.input = Some(Input::new(Target::Speaker(id), format!("Name for {}", engine.session.speaker_label(id)), &cur));
                }
            }
            KeyCode::Char('u') => {
                if let Some(Item::Line(i)) = items.get(self.sel) {
                    let s = &mut engine.session.segments[*i];
                    if let Some(o) = s.original.take() {
                        s.text = o;
                        engine.save()?;
                        self.say("restored the transcribed text");
                    }
                }
            }
            KeyCode::Char('d') => match items.get(self.sel) {
                Some(Item::Line(i)) => {
                    let i = *i;
                    let confirmed = self.confirm_delete.is_some_and(|(j, t)| j == i && t.elapsed() < Duration::from_secs(4));
                    if confirmed {
                        self.confirm_delete = None;
                        engine.session.remove_segment(i);
                        engine.save()?;
                        self.say("line deleted");
                    } else {
                        // stop following so new lines don't move the selection before the second press
                        self.follow = false;
                        self.confirm_delete = Some((i, Instant::now()));
                        self.say("delete this line? press d again (any other key cancels)");
                    }
                }
                Some(Item::Note(_)) => self.say("that's a note: x deletes notes"),
                None => {}
            },
            KeyCode::Char('x') | KeyCode::Delete => match items.get(self.sel) {
                Some(Item::Note(i)) => {
                    engine.session.notes.remove(*i);
                    engine.save()?;
                    self.say("note deleted");
                }
                Some(Item::Line(i)) if engine.session.segments[*i].note.is_some() => {
                    engine.session.segments[*i].note = None;
                    engine.save()?;
                    self.say("note removed from line");
                }
                _ => {}
            },
            _ => {}
        }
        Ok(())
    }

    fn move_to(&mut self, i: usize, n: usize) {
        self.sel = i.min(n.saturating_sub(1));
        self.follow = n == 0 || self.sel + 1 >= n;
    }

    fn input_key(&mut self, k: &KeyEvent, engine: &mut Engine) -> Result<()> {
        let Some(inp) = self.input.as_mut() else { return Ok(()) };
        match k.code {
            KeyCode::Esc => self.input = None,
            KeyCode::Enter => {
                let text = inp.text();
                let s = &mut engine.session;
                let msg = match inp.target {
                    Target::Text(_) if text.is_empty() => "a line can't be empty (Esc to cancel)".to_string(),
                    Target::Text(i) => {
                        s.segments[i].amend(&text);
                        "line amended (u restores the original)".into()
                    }
                    Target::LineNote(i) => {
                        s.segments[i].note = (!text.is_empty()).then_some(text);
                        "note saved".into()
                    }
                    Target::Note(Some(i), _) if text.is_empty() => {
                        s.notes.remove(i);
                        "note deleted".into()
                    }
                    Target::Note(Some(i), _) => {
                        s.notes[i].text = text;
                        "note saved".into()
                    }
                    Target::Note(None, _) if text.is_empty() => "empty note discarded".into(),
                    Target::Note(None, at) => {
                        s.notes.push(Note { at_ms: at, text, created_at: Local::now() });
                        "note added".into()
                    }
                    Target::Speaker(_) if text.is_empty() => "name unchanged".into(),
                    Target::Speaker(id) => match s.rename_speaker(id, &text) {
                        Ok(()) => format!("speaker named {text}"),
                        Err(e) => format!("{e:#}"),
                    },
                };
                let keep_open = matches!(inp.target, Target::Text(_)) && inp.text().is_empty();
                if !keep_open {
                    self.input = None;
                    engine.save()?;
                }
                self.say(msg);
            }
            _ => inp.key(k),
        }
        Ok(())
    }

    fn draw(&mut self, f: &mut Frame, engine: &Engine, rec: Option<&Recorder>) {
        // surface new engine messages (errors, "saved") in the footer
        if engine.messages.len() > self.seen_msgs {
            self.seen_msgs = engine.messages.len();
            if let Some(m) = engine.messages.last() {
                self.say(m.clone());
            }
        }
        let input_h = if self.input.is_some() { 3 } else { 0 };
        let [head, body, inp_r, foot] =
            Layout::vertical([Constraint::Length(1), Constraint::Min(3), Constraint::Length(input_h), Constraint::Length(1)]).areas(f.area());
        f.render_widget(Paragraph::new(self.header(engine, rec)), head);

        // transcript
        let items = Self::items(engine);
        if self.follow {
            self.sel = items.len().saturating_sub(1);
        }
        self.sel = self.sel.min(items.len().saturating_sub(1));
        let width = body.width.saturating_sub(3).max(10) as usize;
        let s = &engine.session;
        let list_items: Vec<ListItem> = items
            .iter()
            .map(|it| match *it {
                Item::Line(i) => {
                    let seg = &s.segments[i];
                    let conf = match seg.confidence {
                        Some(c) => (format!("{:>3.0}% ", c * 100.0), Style::new().fg(confidence_color(c))),
                        None => ("     ".into(), Style::new()),
                    };
                    let mut parts = vec![conf, (format!("[{}] ", fmt_ts(seg.start_ms, false)), Style::new().fg(Color::DarkGray))];
                    if let Some(l) = &seg.language {
                        parts.push((format!("[{l}] "), Style::new().fg(Color::DarkGray)));
                    }
                    parts.push((
                        format!("{}: ", s.segment_label(seg)),
                        Style::new().fg(speaker_color(seg.speaker)).add_modifier(Modifier::BOLD),
                    ));
                    parts.push((seg.text.clone(), Style::new()));
                    if seg.edited() {
                        parts.push((" (edited)".into(), Style::new().fg(Color::DarkGray).add_modifier(Modifier::ITALIC)));
                    }
                    let mut lines = wrap(&parts, width, 16);
                    if let Some(n) = &seg.note {
                        lines.extend(wrap(
                            &[("                note: ".into(), Style::new().fg(Color::Yellow)), (n.clone(), Style::new().fg(Color::Yellow))],
                            width,
                            22,
                        ));
                    }
                    ListItem::new(lines)
                }
                Item::Note(i) => {
                    let n = &s.notes[i];
                    let st = Style::new().fg(Color::Yellow);
                    ListItem::new(wrap(
                        &[("     ".into(), Style::new()), (format!("[{}] ", fmt_ts(n.at_ms, false)), Style::new().fg(Color::DarkGray)), ("NOTE: ".into(), st.add_modifier(Modifier::BOLD)), (n.text.clone(), st)],
                        width,
                        16,
                    ))
                }
            })
            .collect();
        let empty = list_items.is_empty();
        let list = List::new(list_items)
            .block(Block::new().borders(Borders::TOP | Borders::BOTTOM).border_style(Style::new().fg(Color::DarkGray)))
            .highlight_style(Style::new().bg(Color::Rgb(40, 44, 52)))
            .highlight_symbol("▌ ");
        self.list.select(if empty { None } else { Some(self.sel) });
        f.render_stateful_widget(list, body, &mut self.list);
        if empty {
            let msg = match rec {
                Some(r) if r.is_listening() => "Listening... lines appear here as people speak.",
                _ => "No transcript yet.",
            };
            f.render_widget(Paragraph::new(msg).style(Style::new().fg(Color::DarkGray)), Rect { y: body.y + 1, height: 1, ..body });
        }

        // input box
        if let Some(inp) = &self.input {
            f.render_widget(Clear, inp_r);
            let block = Block::bordered().title(format!(" {} — Enter save · Esc cancel ", inp.title)).border_style(Style::new().fg(Color::Yellow));
            let inner = block.inner(inp_r);
            let w = inner.width.max(1) as usize;
            // scroll horizontally so the cursor stays visible
            let widths: Vec<usize> = inp.buf.iter().map(|c| c.width().unwrap_or(0)).collect();
            let mut start = 0;
            while widths[start..inp.cur].iter().sum::<usize>() >= w {
                start += 1;
            }
            let mut shown = String::new();
            let mut used = 0;
            for (c, cw) in inp.buf[start..].iter().zip(&widths[start..]) {
                if used + cw > w {
                    break;
                }
                shown.push(*c);
                used += cw;
            }
            f.render_widget(Paragraph::new(shown).block(block), inp_r);
            let cx = widths[start..inp.cur].iter().sum::<usize>() as u16;
            f.set_cursor_position(Position { x: inner.x + cx, y: inner.y });
        }

        // footer
        let flash = self.flash.as_ref().filter(|(_, t)| t.elapsed() < Duration::from_secs(6)).map(|(m, _)| m.clone());
        let help = if self.input.is_some() {
            "type to edit · ←/→ Home/End move · Ctrl+U clear".to_string()
        } else {
            let q = match rec {
                Some(r) if r.is_listening() => "q q stop",
                Some(r) if !matches!(r.status(), Status::Done) => "q q exit when done",
                _ => "q q quit",
            };
            let back = if self.follow { "" } else { "Esc back to live · " };
            let pause = match rec {
                Some(r) if r.is_paused() => "p resume · ",
                Some(r) if r.is_listening() => "p pause · ",
                _ => "",
            };
            format!("{back}↑↓ select · e amend · n note · a add note · s name speaker · u undo edit · d d delete line · x delete note · {pause}{q}")
        };
        let foot_line = match flash {
            Some(m) => Line::from(Span::styled(m, Style::new().fg(Color::Yellow))),
            None => Line::from(Span::styled(help, Style::new().fg(Color::DarkGray))),
        };
        f.render_widget(Paragraph::new(foot_line), foot);
    }

    fn header(&self, engine: &Engine, rec: Option<&Recorder>) -> Line<'static> {
        let s = &engine.session;
        let mut spans = Vec::new();
        match rec {
            Some(r) => {
                let t = r.elapsed().as_secs();
                let clock = format!("{:02}:{:02}:{:02}", t / 3600, t / 60 % 60, t % 60);
                match r.status() {
                    Status::Recording if r.is_paused() => spans.push(Span::styled(
                        format!(" ❚❚ PAUSED {clock} – p to resume "),
                        Style::new().fg(Color::Black).bg(Color::Yellow).add_modifier(Modifier::BOLD),
                    )),
                    Status::Recording => {
                        spans.push(Span::styled(" ● REC ", Style::new().fg(Color::White).bg(Color::Red).add_modifier(Modifier::BOLD)));
                        spans.push(Span::raw(format!(" {clock} ")));
                        // level meter (dBFS -60..0)
                        let db = 20.0 * r.level().max(1e-6).log10();
                        let bars = (((db + 60.0) / 60.0).clamp(0.0, 1.0) * 10.0).round() as usize;
                        spans.push(Span::styled("▮".repeat(bars), Style::new().fg(if bars > 8 { Color::Red } else { Color::Green })));
                        spans.push(Span::styled("▯".repeat(10 - bars), Style::new().fg(Color::DarkGray)));
                    }
                    Status::Finishing => spans.push(Span::styled(
                        format!(" ■ STOPPED {clock} – transcribing the last chunks "),
                        Style::new().fg(Color::Black).bg(Color::Yellow),
                    )),
                    Status::Done => spans.push(Span::styled(format!(" ■ STOPPED {clock} "), Style::new().fg(Color::Black).bg(Color::Gray))),
                }
                let p = r.pending(engine);
                if p > 0 {
                    spans.push(Span::styled(format!("  {p} chunk(s) transcribing"), Style::new().fg(Color::Yellow)));
                }
            }
            None => spans.push(Span::styled(" EDIT ", Style::new().fg(Color::Black).bg(Color::Cyan))),
        }
        match &self.refine {
            RefineState::Off => {}
            RefineState::Running(d, t) => spans.push(Span::styled(format!("  cleaning up {d}/{t}"), Style::new().fg(Color::Cyan))),
            RefineState::Done(n) => spans.push(Span::styled(format!("  cleaned up {n} line(s)"), Style::new().fg(Color::Cyan))),
            RefineState::Failed(e) => spans.push(Span::styled(format!("  clean-up: {e}"), Style::new().fg(Color::Red))),
        }
        spans.push(Span::styled(
            format!("  │ {} │ {} lines · {} speakers · {}", s.title, s.segments.len(), s.speakers.len(), s.model),
            Style::new().fg(Color::DarkGray),
        ));
        Line::from(spans)
    }
}

/// What to open from the start screen.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Launch {
    Terminal,
    Window,
}

const LAUNCH_OPTIONS: [(Launch, &str, &str); 2] = [
    (Launch::Terminal, "Terminal view", "record right here: live transcript, amend, notes, pause"),
    (Launch::Window, "Lecture window", "slides + transcript in a window (drop a PDF on it)"),
];

/// Start screen shown when the exe is double-clicked: pick the terminal view or the window.
/// None = closed without choosing.
pub fn landing() -> Result<Option<Launch>> {
    let mut term = ratatui::init();
    ACTIVE.store(true, Ordering::SeqCst);
    let mut sel = 0usize;
    let result = (|| -> Result<Option<Launch>> {
        loop {
            term.draw(|f| draw_landing(f, sel))?;
            let Event::Key(k) = event::read()? else { continue };
            if k.kind != KeyEventKind::Press {
                continue;
            }
            match k.code {
                KeyCode::Up | KeyCode::Char('k') => sel = sel.saturating_sub(1),
                KeyCode::Down | KeyCode::Char('j') => sel = (sel + 1).min(LAUNCH_OPTIONS.len() - 1),
                KeyCode::Enter => return Ok(Some(LAUNCH_OPTIONS[sel].0)),
                KeyCode::Char('1') | KeyCode::Char('t') => return Ok(Some(Launch::Terminal)),
                KeyCode::Char('2') | KeyCode::Char('w') | KeyCode::Char('g') => return Ok(Some(Launch::Window)),
                KeyCode::Esc | KeyCode::Char('q') => return Ok(None),
                KeyCode::Char('c') if k.modifiers.contains(KeyModifiers::CONTROL) => return Ok(None),
                _ => {}
            }
        }
    })();
    ratatui::restore();
    ACTIVE.store(false, Ordering::SeqCst);
    result
}

fn draw_landing(f: &mut Frame, sel: usize) {
    let mut lines = vec![
        Line::from(Span::styled("🔥 CPU DESTROYER 9000 🔥", Style::new().fg(Color::Rgb(255, 160, 90)).add_modifier(Modifier::BOLD))),
        Line::from(Span::styled("offline transcription that knows who said what", Style::new().fg(Color::DarkGray))),
        Line::raw(""),
    ];
    for (i, (_, name, desc)) in LAUNCH_OPTIONS.iter().enumerate() {
        let on = i == sel;
        let st = if on { Style::new().fg(Color::Black).bg(Color::Rgb(144, 238, 144)).add_modifier(Modifier::BOLD) } else { Style::new() };
        lines.push(Line::from(vec![
            Span::styled(format!(" {} {}. {name} ", if on { "▶" } else { " " }, i + 1), st),
            Span::styled(format!("  {desc}"), Style::new().fg(Color::DarkGray)),
        ]));
    }
    lines.push(Line::raw(""));
    lines.push(Line::from(Span::styled("↑↓ + Enter, or 1 / 2 · Esc to close", Style::new().fg(Color::DarkGray))));
    let h = lines.len() as u16;
    let area = f.area();
    let top = area.height.saturating_sub(h) / 2;
    let r = Rect { x: area.x + 2, y: area.y + top, width: area.width.saturating_sub(2), height: h.min(area.height) };
    f.render_widget(Paragraph::new(lines), r);
}

/// Word-wrap styled text to `width` columns; continuation lines are indented by `indent`.
fn wrap(parts: &[(String, Style)], width: usize, indent: usize) -> Vec<Line<'static>> {
    let indent = indent.min(width / 2);
    let mut lines: Vec<Line> = Vec::new();
    let mut cur: Vec<Span> = Vec::new();
    let mut col = 0usize;
    let new_line = |lines: &mut Vec<Line<'static>>, cur: &mut Vec<Span<'static>>, col: &mut usize| {
        lines.push(Line::from(std::mem::take(cur)));
        cur.push(Span::raw(" ".repeat(indent)));
        *col = indent;
    };
    for (text, style) in parts {
        // split into words keeping the spaces; CJK characters wrap individually
        let mut word = String::new();
        let flush_word = |word: &mut String, lines: &mut Vec<Line<'static>>, cur: &mut Vec<Span<'static>>, col: &mut usize| {
            if word.is_empty() {
                return;
            }
            let w: usize = word.chars().map(|c| c.width().unwrap_or(0)).sum();
            if *col + w > width && *col > indent {
                new_line(lines, cur, col);
                let trimmed = word.trim_start().to_string();
                *word = trimmed;
            }
            let w: usize = word.chars().map(|c| c.width().unwrap_or(0)).sum();
            cur.push(Span::styled(std::mem::take(word), *style));
            *col += w;
        };
        for c in text.chars() {
            let wide = c.width().unwrap_or(0) >= 2;
            if (c == ' ' && !word.trim().is_empty()) || wide {
                flush_word(&mut word, &mut lines, &mut cur, &mut col);
            }
            word.push(c);
            if wide {
                flush_word(&mut word, &mut lines, &mut cur, &mut col);
            }
        }
        flush_word(&mut word, &mut lines, &mut cur, &mut col);
    }
    if !cur.is_empty() {
        lines.push(Line::from(cur));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wraps_text_and_cjk() {
        let parts = vec![("[00:00:01] ".to_string(), Style::new()), ("alpha beta gamma delta epsilon".to_string(), Style::new())];
        let lines = wrap(&parts, 20, 4);
        assert!(lines.len() >= 2);
        for l in &lines {
            assert!(l.width() <= 20, "{l:?}");
        }
        let lines = wrap(&[("我们先去喝咖啡吧然后再去买东西".to_string(), Style::new())], 10, 0);
        assert!(lines.iter().all(|l| l.width() <= 10) && lines.len() >= 3);
    }
}

#[cfg(test)]
mod ui_tests {
    use super::*;
    use crate::session::{Segment, Session, Store};
    use crate::speaker::MatchParams;
    use ratatui::backend::TestBackend;

    fn key(c: KeyCode) -> KeyEvent {
        KeyEvent::new(c, KeyModifiers::NONE)
    }

    fn screen(t: &ratatui::Terminal<TestBackend>) -> String {
        let b = t.backend().buffer();
        (0..b.area.height).map(|y| (0..b.area.width).map(|x| b[(x, y)].symbol().to_string()).collect::<String>() + "\n").collect()
    }

    #[test]
    fn landing_screen_draws() {
        let mut term = ratatui::Terminal::new(TestBackend::new(90, 12)).unwrap();
        term.draw(|f| draw_landing(f, 1)).unwrap();
        let out = screen(&term);
        assert!(out.contains("1. Terminal view") && out.contains("▶ 2. Lecture window"), "{out}");
    }

    #[test]
    fn edit_note_and_name_flow() {
        let dir = std::env::temp_dir().join(format!("voxlog-tui-{}", std::process::id()));
        let store = Store::new(dir.clone()).unwrap();
        let mut s = Session::new(Some("UI test".into()), "base.en", None);
        let p = MatchParams { threshold: 1.0, max_speakers: None };
        s.speakers.push(crate::session::Speaker { id: 1, name: None, voiceprint: Default::default(), total_ms: 0, profile: None });
        for (i, t) in ["Hello everyone, welcome to lecture three.", "Today we cover the water cycle."].iter().enumerate() {
            s.segments.push(Segment {
                start_ms: i as u64 * 4000,
                end_ms: i as u64 * 4000 + 3000,
                speaker: 1,
                overlap: vec![],
                language: None,
                text: t.to_string(),
                note: None,
                original: None,
                slide: None,
                recorded_at: Local::now(),
                voiceprint: None,
                speaker_distance: None,
                confidence: Some(0.87),
            });
        }
        let mut engine = Engine::new(store, s, p).unwrap();
        engine.quiet = true;
        let mut ui = Ui { sel: 0, follow: true, input: None, flash: None, list: ListState::default(), refine: RefineState::Off, seen_msgs: 0, confirm_quit: None, confirm_delete: None };
        let mut term = ratatui::Terminal::new(TestBackend::new(90, 12)).unwrap();
        term.draw(|f| ui.draw(f, &engine, None)).unwrap();
        let out = screen(&term);
        assert!(out.contains("EDIT") && out.contains("the water cycle") && out.contains(" 87% [00:00:04]"), "{out}");

        // amend the selected (last) line
        ui.key(&key(KeyCode::Char('e')), &mut engine, None).unwrap();
        for _ in 0..16 {
            ui.input_key(&key(KeyCode::Backspace), &mut engine).unwrap();
        }
        for c in "rain and rivers.".chars() {
            ui.input_key(&key(KeyCode::Char(c)), &mut engine).unwrap();
        }
        ui.input_key(&key(KeyCode::Enter), &mut engine).unwrap();
        let seg = &engine.session.segments[1];
        assert_eq!(seg.text, "Today we cover rain and rivers.");
        assert_eq!(seg.original.as_deref(), Some("Today we cover the water cycle."));

        // note on the line, then a standalone note
        ui.key(&key(KeyCode::Char('n')), &mut engine, None).unwrap();
        for c in "exam topic".chars() {
            ui.input_key(&key(KeyCode::Char(c)), &mut engine).unwrap();
        }
        ui.input_key(&key(KeyCode::Enter), &mut engine).unwrap();
        assert_eq!(engine.session.segments[1].note.as_deref(), Some("exam topic"));
        ui.key(&key(KeyCode::Up), &mut engine, None).unwrap();
        ui.key(&key(KeyCode::Char('a')), &mut engine, None).unwrap();
        for c in "check slide 3".chars() {
            ui.input_key(&key(KeyCode::Char(c)), &mut engine).unwrap();
        }
        ui.input_key(&key(KeyCode::Enter), &mut engine).unwrap();
        assert_eq!(engine.session.notes.len(), 1);
        assert_eq!(engine.session.notes[0].at_ms, 0);

        // name the speaker
        ui.key(&key(KeyCode::Char('g')), &mut engine, None).unwrap();
        ui.key(&key(KeyCode::Char('s')), &mut engine, None).unwrap();
        for c in "Dr Smith".chars() {
            ui.input_key(&key(KeyCode::Char(c)), &mut engine).unwrap();
        }
        ui.input_key(&key(KeyCode::Enter), &mut engine).unwrap();
        term.draw(|f| ui.draw(f, &engine, None)).unwrap();
        let out = screen(&term);
        assert!(out.contains("Dr Smith:") && out.contains("NOTE: check slide 3") && out.contains("note: exam topic") && out.contains("(edited)"), "{out}");
        println!("{out}");

        // undo restores the transcription
        ui.key(&key(KeyCode::End), &mut engine, None).unwrap();
        ui.key(&key(KeyCode::Char('u')), &mut engine, None).unwrap();
        assert_eq!(engine.session.segments[1].text, "Today we cover the water cycle.");
        // d asks first; d again on the same line deletes it
        ui.key(&key(KeyCode::Char('g')), &mut engine, None).unwrap();
        ui.key(&key(KeyCode::Char('d')), &mut engine, None).unwrap();
        assert_eq!(engine.session.segments.len(), 2);
        ui.key(&key(KeyCode::Char('j')), &mut engine, None).unwrap(); // another key cancels
        ui.key(&key(KeyCode::Char('g')), &mut engine, None).unwrap();
        ui.key(&key(KeyCode::Char('d')), &mut engine, None).unwrap();
        ui.key(&key(KeyCode::Char('d')), &mut engine, None).unwrap();
        assert_eq!(engine.session.segments.len(), 1);
        assert!(engine.session.segments[0].text.starts_with("Today"));
        // saved to disk
        let saved = engine.store.resolve("last").unwrap();
        assert_eq!(saved.notes.len(), 1);
        assert_eq!(saved.segments.len(), 1);
        let _ = std::fs::remove_dir_all(dir);
    }
}
