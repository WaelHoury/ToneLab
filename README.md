<h1 align="center"><img src="ui/mark.svg" width="32" height="32" alt=""> ToneLab</h1>

<p align="center"><strong>Recreate a guitar tone with your own rig.</strong><br>
Compare the pick attack, the way notes ring, and what survives in mono. Then listen blind.</p>

<p align="center">
  <a href="https://github.com/WaelHoury/ToneLab/releases/latest"><strong>Download ToneLab</strong></a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="docs/guide.md">Studio guide</a> &nbsp;·&nbsp;
  <a href="#ai-skill">AI skill</a> &nbsp;·&nbsp;
  <a href="TESTING.md">Benchmarks</a>
</p>

<p align="center">
  <a href="https://github.com/WaelHoury/ToneLab/actions/workflows/studio.yml"><img alt="Studio checks" src="https://github.com/WaelHoury/ToneLab/actions/workflows/studio.yml/badge.svg"></a>
  <a href="#quick-start"><img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-25645d"></a>
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-c06b23"></a>
</p>

![ToneLab playing its built-in demo with stereo meters, a shared playhead and a comparison of the Ribbon and Drive takes](docs/studio.png)

ToneLab is a local studio for guitarists, producers, and AI assistants. Give it a reference and a few recordings of your guitar. It lines up the notes, measures where the takes differ, and lets you switch between them at the same loudness. Export a corrected WAV, a cabinet impulse response, or a recipe you can apply to another performance.

**Start with audio files.** The core runs on your computer with Python and a browser. You can try it without a guitar, a plugin, an account, or an AI subscription.

## Precision matching in 2.2

[Refine a saved AmpliTube rig](docs/precision.md), lock device controls, choose specific pedals, import a cabinet response, or fit individual harmonics. Recording diagnostics can flag repeated audio blocks before matching. Blind review rounds keep the source and listening feedback separate and can seed the next revision.

## Quick start

[Download and extract the source ZIP](https://github.com/WaelHoury/ToneLab/releases/latest) or clone this repository. On Windows, install 64-bit Python 3.11 and open PowerShell in the folder containing `app.py`.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B app.py serve --audio-only
```

In the studio, choose **Quick start → Try the local demo**. Press <kbd>Space</kbd> to play the eight-second phrase. Use <kbd>1</kbd>, <kbd>2</kbd>, and <kbd>3</kbd> to switch between the reference and two anonymous takes. Pick the closer one, then reveal the names and check the ending.

<details>
<summary><strong>After listening, reveal how the demo was made</strong></summary>

**Ribbon** has the reference's core sound but lacks its echo. **Drive** adds distortion and rolls off the highs. Loop a single note to hear the difference in the decay.

</details>

<details>
<summary><strong>Launch again, stop the studio, or try macOS and Linux</strong></summary>

On Windows, run `& ".\Start ToneLab.cmd" --audio-only` to repeat the audio-only session. Double-clicking **Start ToneLab.cmd** opens the standard studio with optional plugin features. Use the power switch in the studio to shut down the local server.

On macOS or Linux, the following route is available for evaluation. Windows is the tested platform.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
sh start-tonelab.sh --audio-only
```

</details>

## Match your own recording

1. **Find an exposed phrase.** Ten to thirty seconds with a few clear attacks, a ringing note, and a short rest works well. In **Reference**, try the left and right channels separately.
2. **Change the rig, keep the performance.** Record one dry guitar track and export it through two or more settings. Load the reference and exports in **Match**. Reserve part of the phrase to check the settings on notes the search never used.
3. **Check the result by ear.** In **Listen**, drag across the waveform to loop a tricky passage. Switch takes blind. Keep the original alongside any correction and try the winner on a second performance.

| What you hear | Where to look |
| --- | --- |
| The chords sound close, but the arpeggio gets lost | **Note alignment** compares individual attacks and sustain, with estimates of string and fret. |
| The stereo image collapses on a phone | **Mono** finds cancellations by frequency band and can write a repaired copy. |
| The two sides need different cabinets | **Cabinet IR** fits separate left and right responses at 48 kHz and checks the pair in mono. |
| The performance is in a different tuning | **Tuning** shifts pitch at the original tempo and checks pick timing for drift. |
| The notes fit, but the space sounds wrong | **Effects** estimates delay, decay, stereo width, and modulation. |

[Explore all ten modules](docs/guide.md#the-ten-modules) · [Read a match report](docs/guide.md#how-to-interpret-a-match)

### Optional AmpliTube and TONEX workflow

Start with your own dry recording, authorized plugins, and presets. ToneLab can reamp a batch, search pedals, one or two amp paths, cabinets, and effects together, then verify preset recall. A persistent local worker keeps the plugin loaded between renders.

The experimental native preset bridge supports **AmpliTube 5.10.8 on Windows**. It requires your own templates and explicit permission to load the plugin. [Read the setup and backup instructions](docs/guide.md#choose-a-connection) before using it.

## For scripts and AI assistants

The CLI describes its job options as JSON, validates inputs, and returns session reports with paths to audio and measurements. Activate the virtual environment first. This example creates a new demo folder and ranks the two takes on the reserved ending.

```sh
python app.py capabilities
python app.py demo demo-session
python app.py benchmark demo-session/suite.json
```

For your own audio, start with the [example job](docs/guide.md#command-line-and-codex). Run `python app.py check job.json` before `python app.py run job.json`. An assistant can also send JSON directly to `python app.py run -` over standard input.

### AI skill

The [ToneLab skill](skill/tonelab/SKILL.md) teaches an assistant to inspect the available rig, compare takes, and verify a match on a second passage. The [field guide](skill/tonelab/references/studio.md) includes JSON examples for any assistant that can run local commands.

To use it with Codex, copy the **entire** [`skill/tonelab`](skill/tonelab) folder to `~/.codex/skills/tonelab`. Keep your existing copy if you have customized it. Set `TONELAB_APP` to the absolute path of this checkout's `app.py` in the environment where Codex runs, then start a new chat. [Other setup options](docs/guide.md#command-line-and-codex)

> Use $tonelab to compare my two guitar takes with the reference. Focus on the attack of the picked notes, reserve the ending for a second check, and give me a blind A/B listen.

Audio processing happens locally. Files or reports you choose to share with an AI service follow that service's data policies. [Local storage and privacy](docs/guide.md#local-storage-and-distribution)

## How close is close?

In the [2.1 synthetic benchmark](TESTING.md#version-21-checks), ToneLab detected **567 of 576** picks within 25 ms across 16 ringing arpeggios, with 9 extra detections. On four stereo targets, fitting independent cabinet responses reduced mean error on reserved audio from **1.48 to 0.45 dB**.

These are controlled tests. A lower error means the measured features are closer. Performance, pickup choice, and other instruments in a mix can still change which take you prefer.

[Reproduce the tests](docs/guide.md#verify-the-build) · [Inspect the results](benchmark-v21-results.json) · [Known limitations](TESTING.md#limitations)

## License

ToneLab is available under the [MIT license](LICENSE). It is independent of IK Multimedia. Plugins, commercial models, presets, impulse-response libraries, and personal recordings are excluded from the distribution.
