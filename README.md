# 🔥 CPU DESTROYER 9000 🔥

> *"it's over 9000"* — your CPU fan, probably

You talk. It writes it down. It knows **who** said it. Nobody in the cloud hears a thing. 🤫

Fully offline, 100% Rust 🦀, zero Python, zero cmake, zero tears (some tears).

*(it actually only uses half your CPU threads at below-normal priority. the name is aspirational.)*

## what it do 🧠

- 🎙️ **mic → text, live.** Whisper runs on your own CPU. Several chunks at once. Speed.
- 🕵️ **who said that??** Neural voiceprints figure out `Speaker 1`, `Speaker 2`… then you name them and it
  remembers them *forever* (or until you `forget-profile` them, which is cold)
- 🗣️ **people talking over each other?** Flagged: `Alice (+Bob)`. Drama, documented.
- 📊 **lecture mode:** your PDF slides next to the live transcript, and the slides **turn themselves** by listening
  to the lecturer. You may now nap. 😴
- ✍️ **fix it live:** amend lines, add notes, name speakers while it's still recording
- 🗑️ **`d` `d`**: yeet a line you didn't want captured
- ⏸️ **`p`**: pause. Say your secret things. Press `p` again. It heard nothing. 🙈
- 🧹 **clean-up pass:** after you stop, it re-listens with more context and fixes its own homework
- 💾 **crash-safe sessions** → export to txt / Markdown / SRT / JSON

## speedrun 🏃

```
cargo build --release
cpu-destroyer-9000 record -t "very important meeting"
```

…or just double-click `cpu-destroyer-9000.exe` and pick your fighter: 🖥️ **terminal view** or 🪟 **lecture
window**. Drag a PDF onto it to go straight to lecture mode.

In the terminal view: `↑↓` pick · `e` fix · `d d` yeet line · `n` note · `s` name speaker · `p` pause · `q q` stop

## the boring (important) stuff 🤓

- 📖 [Usage: every command, key and option](docs/usage.md)
- ⚙️ [How it works, CPU use & limitations](docs/how-it-works.md)
- 🔒 [Model safety: why the downloaded models won't pwn you](docs/model-safety.md)

## disclaimer

No CPUs were actually destroyed in the making of this software. Results may vary. Your laptop fan may achieve
liftoff with `large-v3-turbo`. 🚁

## license

[MIT](LICENSE): do whatever, just keep the notice. 📜
