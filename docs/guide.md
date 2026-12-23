# ToneLab 2.2 studio guide

[Precision matching and preset import](precision.md) covers individual harmonics, control locks, recording diagnostics and independent review.

[Overview](../README.md) · [First match](#a-first-match-in-five-minutes) · [Modules](#the-ten-modules) · [Plugin setup](#choose-a-connection) · [CLI](#command-line-and-codex) · [Tests](#verify-the-build)

ToneLab helps guitarists rebuild a recorded tone with their own guitar and rig. Compare an isolated reference with several takes, design a correction, and listen at the same loudness. A local Python worker handles the audio. The mixer runs in your browser on 127.0.0.1. No account, telemetry, online service or Codex subscription is required to use ToneLab.

## Get started

Windows and 64-bit Python 3.11 are the tested setup. Unzip the source and open PowerShell in the folder containing `app.py`. Install the core once.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B app.py doctor
.\.venv\Scripts\python.exe -B app.py serve
```

Double-click **Start ToneLab.cmd** on later runs. Click the power switch to stop the server. Closing the tab alone leaves it running. The launcher chooses a free local port, so use the address it prints. The Ready lamp opens diagnostics.

For an offline installation use a local wheel directory and add `--no-index --find-links C:\wheels` to the pip command. The source archive contains no dependencies. Standard pip setup may need internet access once. The audio workflow requires no IK installation. On other platforms use a Python 3.11 environment with the same requirements and `python app.py serve`. Other platforms have not been verified.

### Try it without any vendor software

For a completely audio-only session, run `python app.py serve --audio-only` or `"Start ToneLab.cmd" --audio-only`. On macOS or Linux, after creating the environment, run `sh start-tonelab.sh --audio-only`. The audio-only switch disables the vendor catalog, plugin jobs and preset installation in this instance. Set `TONELAB_AUDIO_ONLY=1` for the same behavior on the command line. In the regular studio, processing still starts in audio mode for Match. Plugin loading requires separate consent on each job.

Choose **Quick start → Try the local demo**. ToneLab generates an eight-second guitar-like phrase and two exports on your computer. Switch between takes, reveal them, then open a row in **Note alignment** to loop a particular note. The sample is synthetic. No network, microphone or hardware changes are involved.

## A first match in five minutes

1. **Start with the dry guitar.** Record a clean, unprocessed DI in your DAW with comfortable headroom. Keep the pickup, volume, tone and interface gain fixed. Export the same performance through two candidate rigs. If a mono guitar was recorded on one side of a stereo file, select that side.
2. **Choose a reference.** Prefer 10–30 seconds of exposed guitar with distinct picks, a sustained note and a short rest. Audition the original, left, right, mid and side channels. Try the optional guitar separator when needed. A vocal, a bass line or separation artifacts can dominate a measurement.
3. **Open Match.** Keep Audio files selected. Drop the reference and the processed takes in their separate slots. Set start times in seconds. Use Balanced for a first pass. Pick attack emphasizes the onset, while Sustain gives more weight to tails and harmonic balance.
4. **Read the reserved column.** Lower is closer on those features. Compare against the starting take. Check if a better spectrum came at the expense of attack or sustain. Try a second passage before keeping a setting.
5. **Listen.** Drag across the waveform to loop one lick. Press Space to play or pause and 1–9 to switch takes at the same playhead. Full clears the region. Blind test hides the identities, measurements and EQ view. Each take uses the same visual guide so its waveform cannot reveal the rig. Pick a take to save the preference and reveal its name. Repeating the test reshuffles the takes. Start with low monitoring volume.
6. **Keep the result.** Download a raw WAV for production, a matched WAV for listening, or the designed filter for a convolver. The native bridge can also produce a verified AmpliTube preset. Installing a copy is a separate action.

Turn knobs by dragging up or sideways. Hold Shift for fine changes, double-click to reset or enter a value in the field. The monitor knob and the two VU-style indicators follow browser playback only. Use the digital peak readings for headroom.

## What 2.1 adds

- **Complete chain search.** AmpliTube amps, acoustic simulator, compressor, EQ, drive, cabinets and effects are chosen and adjusted together, with one amp or two real amp paths.
- **Left and right cabinets.** Each side gets its own impulse response, checked so the pair still works in mono.
- **Every pick counts.** Ringing arpeggios are matched pick by pick for tone, attack and ring. The estimates include the likely string.
- **Tuning.** Hear a take in another tuning at the original tempo. The first, middle and last picks are measured, so hidden drift is reported.
- **Mono.** Phase cancellation is measured by band and repaired with the smallest change that works.
- **AmpliTube stays loaded.** Later jobs reuse the open plugin, so the long start happens once.

## The ten modules

| Module | What to use it for |
| --- | --- |
| Reference | Inspect a local passage, estimated pitch, bends, harmonic balance, attack and spectrum. Set a higher pitch floor for a high lead obscured by bass. |
| Guitar | Save the original DI, a pickup profile and soft, medium and hard note groups. The suggested trim is optional. No mixer settings change. |
| Models | Filter a local TONEX catalog by text or `amp:Marshall`. Measure exported takes or scan authorized models. Catalog names alone have no sound score. |
| Reamp | Render the same DI through a batch of user-supplied VST3 presets or compatible TONEX models in AmpliTube. Requires the optional host. |
| Match | Compare exports, optimize smooth filters or search selected amp controls and cabinets in the experimental bridge. Retain the baseline. |
| Cabinet IR | Make a 2,048-sample, 48 kHz minimum-phase WAV. Select amp-only exclusively for a signal with no cabinet. Apply post-EQ after a complete rig. |
| Effects | Estimate delay, possible feedback, decay, stereo width and periodic movement. Weak or ambiguous evidence can leave a field blank. |
| Tuning | Move a take by up to 12 semitones at the same tempo, or let ToneLab measure the difference to a reference. |
| Mono | Check what a stereo take loses in mono and write a repaired copy. |
| Listen | Run randomized, loudness-matched auditions with an optional reference. Saved preferences are per session. |

A catalog scan checks up to 256 chosen model IDs. The native scan uses up to six active seconds per model and retains the first 12 passing previews. Full reamp batches keep up to 32. For exported files you may select one matching model per take in the same order, or leave every box clear to index by audio. The catalog badge shows the latest measurement for each ID. Measured sounds also shows earlier compatible settings. A newer rejection suppresses older successes. Compare settings and DI ranges before trusting a ranking.

## Using the new controls

**Reference preparation.** Choose Survey only for a channel comparison. Focus keeps material at a stereo position between −1 and 1. Reduce percussion uses a harmonic mask. Combined applies both. Ambiguous results can leave the passage unchanged. The suggested position identifies coherent sound, which could be another instrument. Compare cleanup to the original before fitting. With named passages the cleanup runs separately on each section and leaves the gaps intact. A YouTube bookmark stores the video ID and optional timestamp. Use link time only for a full local copy. No media is downloaded.

**Guitar calibration.** Save at least nine isolated notes at three intensities. Keep the interface gain and playing phrase consistent between profiles. Compare a new profile with the old one at a different pickup or knob setting. The relative trim recommendation is limited for peak headroom and remains manual.

**Measured sounds.** In Models, index several exports with a setting label and the original DI. Match the length and starting point. For labeled models use the same model ID on successive scans to compare settings. The optional AT5 gain sweep tests up to two additional gain settings for each full-rig model. Browse Measured sounds from Models or Match to rank the full recordings or a single picking group. Groups use 90 ms windows sorted by input level when a synchronized DI is available. The response ratio is output span divided by DI span. Without DI, groups are based on output level alone. Exact DI matching uses the recorded samples. It does not verify how a supplied export was made.

**Notes & validation.** Pair exposed lead notes in playing order. The table shows signed pitch, bend, onset and sustain differences and an unsigned distance over eight harmonic levels. The alignment accounts for drift, missed notes and extra attacks. It leaves audio untouched. Open a row to audition the corresponding note in each take or export Notes.csv. A chord or a second guitar can defeat alignment. Low evidence suppresses the comparisons. The earlier constant-lag measurement remains a separate check.

Use Add passages to specify 2–12 non-overlapping sections of at least half a second, with at least one Fit and one Reserve. Choose independent reference and take times within the selected recording window. Allow for the shortest recorded take. Regions of one role receive equal weight. Selection measures the joined training audio. Playback fit measures the same sections of the continuous render and can differ due to effect tails or gaps. Reserved scores always measure the unchanged target. A fresh performance remains the strongest check.

**Rig search.** The default workflow fits a smooth filter. Enable search to test local drive, compression, transient shaping, four EQ bands, and optional chorus, delay and room. Select the amp-only option only for an export without a cabinet. In that case provide short microphone or cabinet impulse responses, up to 32 files, each at most two seconds. Mono and stereo WAV, FLAC and AIFF are supported. The search compares individual IRs and delay- and polarity-aligned blends. Results depend on the IRs you supply. The engine cannot infer physical mic models from a mix. Allow at least one trial per IR plus seven more for other controls. Try 24–48 per input. The limit is 120 per take. Inspect headroom before using raw exports.

For an interrupted local audio search, resubmit the same inputs, options and order, add its session ID under Resume and use the same or a larger budget. Completed trials are checked against the inputs before reuse. Partial scores live in that session. The experimental AT5 search uses its own control budget. The expanded mode tries combined moves and can test ambience when enabled with enough trials. Manual effect values remain fixed. Third-party plugins are never automatically resumed.

**Complete chain.** In Match choose the experimental bridge and open Complete chain search. Choose one amp, two amps or automatic. ToneLab reads your own saved presets to learn which pedals and amps are available and which range each knob uses. It then:

1. renders the DI through each amp without a cabinet and fits a cabinet for each one,
2. tries pedals and amp controls, keeping a change only when it also helps on a half of the passage that its cabinet was not fitted to,
3. blends promising pairs into two amp paths, with a separate cabinet and level for each,
4. renders the complete chain and adjusts pedals, amps, balance, cabinets and effects together,
5. repairs mono cancellation, saves the preset, recalls the exact file and verifies every active control,
6. compares the result with the starting rig on the reserved passage.

Automatic keeps the second amp only when it is clearly closer on unseen audio. If you ask for two amps and no two-amp chain passes, nothing is selected and the report gives the reason. A working single amp is then listed as an alternative. The budget is the number of plugin renders. Use 40–60 for one amp and 60–100 for two. Every accepted, rejected and unavailable choice is listed with its error and reason. A preset that fails recall is never saved. Pedals are identified by their controls, so a pedal is available only after one of your own AmpliTube presets contains it.

**Two cabinets.** Fit left and right separately in Match or Cabinet IR when the reference is stereo. Width 1 follows the reference and 0 gives one shared cabinet. The result is a stereo WAV. In AmpliTube both sides load into the same cabinet slot. Width is reduced when it would cost the mono sum.

**Individual strings.** ToneLab finds each pick, even while other strings ring, and pairs the picks of the reference with the picks of your DI or take. When enough picks pair, they carry 35% of the score. The result shows tone, attack and ring per string, and Strings.csv lists every pick. The string and fret are estimates from pitch and playing order. Turn this off with `"strings": false`. In ringing passages the older single-pitch harmonic estimate is then left out, because it cannot follow chords.

**Another tuning.** Use Move reference under Individual strings when your guitar is tuned differently from the recording. The reference is moved to your tuning before fitting. Each named passage, each gap and the reserved ending are moved separately, so reserved audio cannot influence the fit. The Tuning module does the same to a finished take for listening. Tempo is held exactly. The report gives the time error at the first, middle and last pick, plus changes in tuning, attack and ring. Small shifts sound most natural. A shift near an octave is usually flagged.

**Mono.** A stereo sound can lose its body on a phone or a club system. ToneLab reports the loss overall and by band. The repair tries polarity, then arrival time, then a phase rotation limited to the bands that cancel. A safe file is left untouched.

**A loaded AmpliTube.** The first bridge job opens the plugin in a separate process. It stays loaded for 20 minutes after the last job, or as set in the job. Status shows it and can close it. The first TONEX amp in a newly opened plugin can take several more minutes. ToneLab allows for that once and uses a short limit afterward. If the plugin blocks completely, the job stops with a message and the process number. ToneLab does not end that process or open a second one. The process closes on its own when you open an IK application, when the studio stops or when it stops responding. Library and running-app checks happen before every load. On Windows a load or preset install also stops when another program, such as a DAW, has the TONEX library open, even if it has not written anything yet. While the plugin is open, ToneLab recognizes the library files its own process holds, so it no longer blocks itself. A foreign program using the library still stops the job. You can install a verified preset while the plugin stays loaded.

**Tuning & listening preferences.** Preview a request such as “less fizz, more vocal and a tighter pick attack”. A bounded local phrase dictionary maps supported words to measurable changes. Read the preview before running. Normally these modify the fitting target. Direct adjustments instead change your full-rig export with the reference left untouched. Direct edits require audio mode and no additional search. Already recorded distortion cannot be undone. The optional listening bias compares one saved pick per session to competing takes. It uses the median difference across choices with limited influence. A new pick replaces the previous vote in that session. Link to a prior session to trace revisions.

**Reusable recipes.** Each offline search or direct edit writes Recipe-N.json. Replay it on an export from the same starting rig. Supply the original IRs in the same order if used. The output must be a new file. The result is a processed WAV. AmpliTube presets remain distinct.

```powershell
python app.py tune "slightly warmer, less fizzy"
python app.py library --reference SESSION --touch hard
python app.py replay Recipe-1.json next-take.wav new-render.wav --seconds 24
python app.py demo new-demo-folder
python app.py benchmark new-demo-folder/suite.json
```

“Snappy” raises the pick attack. “Smooth” softens the edge of the tone and leaves the attack alone. “Softer attack” lowers it.

See the [2.2 field guide](../skill/tonelab/references/studio.md) for job formats and examples. Whole-phrase measurements keep the analysis-v2 scale and older session reports still open. Scores that include individual picks are lower or higher than 2.0 scores of the same take, so compare takes again in one session. Recipes from 2.0 keep their original sound.

## Choose a connection

**Exported audio is the default.** WAV and FLAC are preferred. SoundFile handles common audio formats. An existing FFmpeg on PATH can decode additional local formats such as M4A, MP4 and WebM. The browser accepts files up to 512 MB. Each processing window is 0.5–180 seconds, with up to 32 processed takes. Processing uses 48 kHz throughout.

**Optional VST3 hosting** requires an installed, authorized IK plugin and the extra dependency installed with `.\.venv\Scripts\python.exe -m pip install -r requirements-vst.txt`. Close IK standalones and any DAW sessions using the plugins before a batch. Keep an independent backup of your presets and library. Choose TONEX or AmpliTube, select the raw DI and add trusted `.vstpreset` files exported by your DAW for that same plugin. Enable loading for that job. This route renders audio and supports filter matching. ToneLab checks the VST3 container and compares the plugin class with the loaded host before recalling the exact bytes it inspected. Invalid selections are reported per file. A valid header cannot establish the safety or sound of a preset. Use only your own trusted exports. Windows testing covered local Pedalboard host exports. Separate DAW exports can differ.

**Optional native preset bridge** was tested on Windows with AmpliTube 5.10.8 and TONEX 1.10.1 installed. Only that AmpliTube version is enabled. The adapter assembles a preset using your own local templates, sends it to the plugin's in-memory state and verifies the returned controls, selected model, cabinet and audio. It depends on a particular plugin state layout. It is experimental and unaffiliated with IK Multimedia.

To use the bridge, put two of your own small AmpliTube presets in `%LOCALAPPDATA%\ToneLab\templates`. Both must be single-path `Chain11` presets with a TONEX amp on path A. Use a simple chain and remove unnecessary processing.

- `native.at5p` supplies Cab A for the built-in TONEX cabinet path. Use the TONEX cabinet and bypass Cab A.
- `space.at5p` supplies the main chain with a custom IR loaded in Cab A and the TONEX cabinet off. In the first three master rack slots put chorus, delay and reverb in that order. The expected exposed controls are `ChorusLevel` and `Rate`, `DelayTime`, `Feedback` and `Mix`, then `DecayTime` and `Mix`. The bridge bypasses unused effects and verifies active controls. Other settings can be inherited from the template.

Run `python app.py templates` to check their structure without loading a plugin. Test one known model first. Start with a low monitor level and a short, clean DI. Select an amp-only capture in Match only with cabinet fitting enabled. The bridge can take several minutes to initialize the first time. Later jobs reuse the open plugin. Cancel requests wait for the next processing step. A refused or unstable recall is excluded. No model content is extracted, distributed or unlocked.

**What changes on disk.** ToneLab reads TONEX catalog metadata with a read-only SQLite connection and refuses a busy journal. Loading an IK plugin can still trigger the vendor's own library writes, authorization checks or other behavior. The worker runs separately with your user permissions. Use the audio workflow to avoid loading vendor code. ToneLab does not open a live audio interface, change routing or control a running DAW. Native render files stay in the session. Install copy rechecks the verified preset digest, then creates a new file under the AmpliTube Presets folder without replacing existing files. It never writes a TONEX preset. The install action was tested with a temporary destination.

**Optional guitar separation** uses a local Demucs 4.0.1 environment with PyTorch, SciPy and SoundFile. Set `TONELAB_DEMUCS` to that environment's Python executable. Supply the trusted six-source checkpoint `5c90dfd2-34c22ccb.th` under `.cache/torch/hub/checkpoints` in your user profile. The helper requires the exact checksum in `isolate.py`. It has no model downloader. Check the separated audio by ear.

## How to interpret a match

**Analysis v2** includes half-sample pitch tracking, high-note refinement and level-independent transient measurements. Set the pitch floor as low as 45 Hz for downtuned guitars. Historic reports retain their original results. Check the version next to the JSON report and score all finalists together when comparing generations. The shortlist omits harmonic differences when versions differ.

Automatic DI selection preserves the active channel if its partner is silent or at least 60 dB lower. It also checks for near cancellation. Choose a channel explicitly if a stereo file contains two different signals. Export multichannel files to mono or stereo first.

Match, Cabinet IR and Listen crop their working copies to the shortest available span after all start offsets. The report lists any unequal lengths. A silent fitting section cannot win a match. Native reamping stops before plugin loading when the fitting DI is silent. Match exports the top three candidates and includes all scored trials in the report. Cabinet IR writes one response per usable input.

Unless you specify named passages, the search uses the first 72% of a usable passage and reserves the final 28% for evaluation. Clips under four seconds and quiet endings may lack a usable holdout. The report flags this. For meaningful comparisons use similar performances and equal start points. The held segment is part of the same recording. A new performance is a stronger test.

The score is a weighted feature error in dB. It includes a level-independent third-octave spectrum, attack relative to the body, early high-frequency energy, tail level, dynamics and estimated harmonic balance. The score caps extreme differences and penalizes missing measurements when a target feature was measurable. A smaller value indicates closer measurements. It cannot identify unique gear, recover a studio chain from a full mix or guarantee playing feel. An IR shapes linear frequency response. It cannot recreate nonlinear drive or dynamics.

The separate alignment diagnostic searches ±300 ms at 4 ms resolution over at most 45 seconds. It reports the median absolute attack difference when at least three events align. The attack component in the optimization table is a difference of aggregate measurements, so these numbers can move in opposite directions. A positive band difference means the take has more relative energy. The EQ display overlays the reference in blue-green and the active take in amber.

When optional ambience is enabled, only a strong echo automatically sets a nonzero delay mix. Manual values override estimates. Decay, chorus and feedback remain listening suggestions. A quiet repeat or a repeated muted riff can be inconclusive. The listening copies share an integrated loudness target of −18 LUFS or lower for sample-peak headroom. Raw renders retain their processing gain and may exceed full scale.

## Command line and Codex

Run these commands from the ToneLab directory using its Python environment. The full job examples and operator workflow are in [the bundled skill](../skill/tonelab/SKILL.md).

```powershell
python app.py doctor
python app.py survey "D:\music\reference.wav" --start 1:45 --seconds 24 --low 180 --out "D:\music\survey-01"
python app.py run job.json
python app.py history
python app.py shortlist SESSION --focus punch
python app.py reel SESSION --seconds 3
python app.py capabilities
python app.py capabilities --devices
python app.py check job.json
python app.py host status
```

`capabilities` prints every job option with its type, range, tasks and working examples as JSON. `--devices` adds the pedals and amps found in your presets. `check` validates a job without opening audio or a plugin. It names missing inputs, missing files and invalid values as JSON and exits with 1 when the job is not ready. A misspelled option such as `budegt` stops with a suggestion. Other unknown options are listed as warnings. Names that start with `x_` are yours and are ignored. `host start --allow-plugin` loads AmpliTube ahead of time and `host stop` closes it.

Use a new folder for each survey. Replace SESSION with an ID from history. A basic audio-only `job.json` looks like this.

```json
{
  "task": "match",
  "title": "Lead tone test",
  "reference": "D:/music/reference.wav",
  "start": 105,
  "wet": ["D:/music/rig-one.wav", "D:/music/rig-two.wav"],
  "seconds": 20,
  "focus": "punch"
}
```

To add the optional Codex skill on another computer, copy `skill/tonelab` into the user's Codex skills directory as `tonelab`. Set `TONELAB_APP` to the absolute path of this application's `app.py`, or write that full path on one line in `app-location.txt` in the ToneLab home folder. The helper prefers the app's local virtual environment. Start a fresh Codex chat and try “Use $tonelab to compare these two guitar takes against my reference. Start with exported audio.” The standalone app works independently of Codex. Anything you deliberately share with another service follows that service's own data handling.

## Local storage and distribution

- `TONELAB_HOME` defaults to `%LOCALAPPDATA%\ToneLab` on Windows or `$HOME/.local/share/ToneLab` on other systems. It holds personal templates, optional `local.json` and the app pointer.
- `TONELAB_DATA` defaults to that same directory. It holds copies of browser imports in `audio`, a sound index in `index.sqlite`, and `sessions` with results, audio, preferences, job files and logs. These can contain personal paths. To reclaim space, close the studio and remove only unneeded ToneLab data after saving any work you want to keep.
- `TONELAB_IK` defaults to the IK Multimedia folder under Documents. Set an absolute path if Documents is redirected.
- Use only a trusted local machine. Keep this loopback service private. Do not expose it through a network proxy.

The original ToneLab source is offered under the [MIT license](../LICENSE). Third-party software, plugin licenses, names, model weights, user recordings, templates and IR rights remain separate. This distribution includes none of that content. Check the licenses of any dependencies before redistributing binaries. Share only the source archive or a reviewed copy of the source tree. Keep your data directory outside the repository.

### Preparing the public archive

Run `python release.py ToneLab-source.zip` from the source directory to create a fresh archive. It includes a named list of source files, tests, synthetic results, documentation, a screenshot of the synthetic demo and generic skill files. Review any local edits first. The command refuses to overwrite an existing ZIP. Keep personal notes in the installed copy of the skill, outside this tree. The program was tested on Windows. The portable shell launcher is provided for audio-only evaluation on other platforms. Check your environment with doctor before using it.

## Verify the build

```powershell
python -m unittest discover -s tests -t . -v
python benchmark.py
python benchmark_stress.py
python benchmark_extended.py
python benchmark_v2.py
python benchmark_v21.py
node tests/test_studio.js
```

The 2.1 benchmark uses four processes for about two minutes. Use `--workers 1` on a small computer, or name single parts such as `python benchmark_v21.py picks pitch`. The Node command is optional and exercises the interface using simulated asynchronous requests. The [extended benchmark](../benchmark-extended-results.json) includes a 93-case pitch sweep, a 32-take comparison, a three-minute stereo pass and local media conversion tests when FFmpeg is installed. See [the test report](../TESTING.md) for reproduction notes, results and limitations.

The tests use temporary audio, simulated host responses and temporary preset destinations. The [core benchmark](../benchmark-results.json) covers pitch, delays, held-out IR fitting, loudness and CPU timing. The [stress benchmark](../benchmark-stress-results.json) covers muted riffs, chords, sustains, single-note leads, filtered echoes and timing offsets. Fixtures are deterministic synthetic signals. Timings depend on hardware and exclude source separation, file import and IK initialization. Commercial songs can yield different results.
