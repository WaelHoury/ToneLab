---
name: tonelab
description: Use ToneLab for guitar tone reverse engineering, complete AmpliTube chain search with one or two amps and pedals, left/right cabinet fitting, pick-by-pick matching of ringing arpeggios, tempo-true pitch shifting, mono compatibility repair, note alignment, local song excerpts, cabinet and effect matching, listening preferences, reference analysis, guitar DI profiles, TONEX catalog and sound searches, offline reamping, AmpliTube tone reconstruction, cabinet IR fitting, effects estimates and blind, level-matched auditions. Use for improving an existing guitar match or evaluating a specific passage.
---

# ToneLab 2.2

For existing .at5p presets, use `controls FILE` and refine a copy with base_preset, controls and vary. For native chain searches inspect device names and saved parameters before using amp_controls or fixed_pedals. Use harmonic_ir on sustained single notes with common pitches, ir_bands for narrow corrections, and cleanup set to inspect before repair. See [precision controls and listening](references/studio.md#precision-and-review).

When the user requests independent agent feedback, set blind_review and follow the review steps in the field guide. Keep the reviewer blind to identities, scores and earlier opinions.

Run `py -3.11 -B "<skill-dir>/scripts/tonelab.py" doctor` on Windows. The helper also accepts a normal Python 3.11 interpreter and TONELAB_APP pointing to app.py. Use `history`, `show SESSION`, `index`, or `catalog "amp:Marshall" --category CLEAN --amps` when useful. The catalog is metadata. A model must pass audio and recall checks before describing it as usable.

Use `run JOB.json` or send a JSON object to `run -` via stdin. Use absolute local paths. For isolated evaluation set TONELAB_DATA to an empty scratch directory. The CLI writes a session under that data root. The response names its folder, result.json, each raw take and matched listening WAV. Copy requested deliverables to the user's output folder when appropriate. Keep private audio and presets outside source packages.

**Learn the options first.** `capabilities` prints every job option with its type, range, tasks and valid examples as JSON. `capabilities --devices` adds the pedals and amps found in the user's own presets. `check JOB.json` validates a job without opening audio or a plugin. Fix everything in `problems`. `missing_options` and `missing_files` name absent inputs. Misspelled names stop the job and other unknown names appear in warnings.

**Workflow.** For matching, chain search, calibration, replay and testing options read [the field guide](references/studio.md). Use `--version` to check the app. Use `show SESSION` to inspect the full result, including note pairs and effect confidence. Use raw files for further work.

## Start with the sound

1. Use `survey "C:/music/song.wav" --start 1:45 --seconds 24 --low 180 --out NEW_SCRATCH_SUBFOLDER` to compare matched stereo, left, right, mid and side previews. Inspect suggested four-second phrases and audition them. The clearest pitch can be a vocal. Lower the pitch floor to 69 for low guitar notes. For a link, use `song "URL"` to parse a timestamp offline. Check the original against any separated stem before fitting.
2. Use `library --reference SESSION --touch all` for all measured settings and `shortlist SESSION --query amp:Marshall --focus punch --profile PROFILE_SESSION` on a reference analysis. Omit optional filters for all measured sounds. Prioritize a matching DI. Untested names are suggestions only. Use `templates` before the experimental bridge. Include a starting rig and a control take.
3. Use `reel SESSION --seconds 3` for a matched sequence and local cue sheet. It excludes the raw DI and reference. Inspect the held-out score, band differences, and time-aligned attack errors. For a final blind check, compare two or more raw renders with the optional reference. Keep identities hidden until a choice is made. Do not silently substitute an earlier recreation for an artist recording.

For a song link, identify the requested timestamps and use an available local copy or ask for the relevant audio. ToneLab does not fetch URLs. Adjust the start if the file is already trimmed. For low tunings the pitch floor can go down to 45 Hz. Check channel and clipping warnings before fitting. The default DI mix preserves a single active side. Compare scores measured by the same analysis version. To recheck older takes, run a new comparison of their raw renders against the same reference and keep the original reports.

## Choose the right tool

| Goal | Job |
| --- | --- |
| Recreate a tone in AmpliTube from a DI | match, mode at5, `"chain":"auto"` |
| Two amps on purpose | match, mode at5, `"chain":"dual"` |
| Different left and right cabinets | `"stereo_ir":true` in match or ir |
| Fingerpicked or ringing passage | nothing extra. Picks are matched when enough pair. Read `strings` |
| Take and recording use different tunings | `"reference_shift"` in match, ir or compare |
| Hear a take in another tuning | task pitch with `semitones`, or with a reference to detect it |
| Sound disappears on a phone or in mono | task mono |

Judge a result in this order: `warnings`, `excluded`, `chain.comparison` (held, then fit), `chain.confidence`, per-pick errors in `clips[].strings`, then a blind listen. Low confidence or a worse held score than the starting rig means the new chain is not an improvement. Say so and offer the starting rig, the other finalist or a longer passage. With `"chain":"dual"`, `chain.selected` is null when no two-amp chain passed. Report `chain.second_amp.reason`. A take in `chain.alternatives` uses one amp. Never present it as the requested dual rig.

## Jobs

- Analyze a passage with `{"task":"analyze","reference":"C:/music/song.wav","start":105,"seconds":20,"channel":"mix"}`. Channel can be mix, left, right, center, side or guitar (optional cached Demucs). Use effects for delay and ambience. Set low to 180 or 220 Hz for a high lead when the bass dominates. Compare original and separated clips. Separation may remove the lead. Quiet or polyphonic material can invalidate estimates.
- Capture a playing profile with `{"task":"profile","di":"C:/music/dry.wav","di_start":0,"seconds":30,"guitar":"Guitar","pickup":"Neck","volume":10,"tone":10}`. Use di_channel left or right for a single active channel. Save separate profiles per pickup and setting. Reuse the raw DI file from the relevant session, never its normalized audition. Prefer a fresh DI of the actual passage when available.
- For an audio-only match use `{"task":"match","reference":"C:/music/target.wav","wet":["C:/music/a.wav","C:/music/b.wav"],"seconds":20,"focus":"punch"}`. Other focus values are balanced and sustain. Use wet_start, start and di_start in seconds for separate offsets. Choose comparable phrases and check the reserved passage. For a fixed IR use task ir, strength 0–1.25, tilt −2 to 2 dB/octave. Only set amp_only true on a verified cabless signal. A post-EQ filter is for a completed rig.
- Index recorded model outputs with task scan and wet files, optionally supplying matching models GUIDs in order. Compare with `{"task":"compare","wet":["C:/music/a.wav","C:/music/b.wav"]}`. Run serve to audition in a browser. Use prefer SESSION Take-02.wav only for an expressed choice.
- Plugin jobs require mode at5, tonex or amplitube, allow_plugin true and a raw di. Use only for requested reamping or plugin matches. Wait for IK standalones to close naturally, avoid concurrent DAW use, and never modify drivers, mixer routing, IK databases, authorizations or existing presets. Vendor plugin initialization can take several minutes and can update its own library. Leave enough time for a cold start. Before a real plugin validation, check for active audio sessions, keep a private snapshot of the relevant settings and presets, and compare them afterward. Distinguish vendor housekeeping from preset or routing changes. If a command loses progress, inspect its session status and local worker log before loading the plugin again.
- For a complete chain use `{"task":"match","mode":"at5","allow_plugin":true,"chain":"auto","reference":"C:/music/target.wav","di":"C:/music/dry.wav","models":["GUID","GUID"],"pedals":["acoustic","compressor","eq"],"ambience":true,"seconds":20,"budget":60}`. Give 2–5 contrasting models or amps. `amps` accepts names from `capabilities --devices` or `["auto"]`. The budget is the number of plugin renders. Each finalist becomes a verified preset with its cabinet WAVs and a Chain-NN.json of all settings.
- AmpliTube stays loaded between jobs for `host_idle_minutes` (default 20, 0 closes it). `host status` shows it and `host stop` closes it when the user is done. Run several variations in one sitting to avoid repeated loading. The first TONEX amp after opening can take several extra minutes. Let it finish. Never end the process by force while it renders.
- For the opt-in AT5 bridge use `{"task":"match","mode":"at5","allow_plugin":true,"models":["GUID from catalog"],"reference":"C:/music/target.wav","di":"C:/music/dry.wav","seconds":15,"gain":4.5,"trim":0,"budget":16,"custom_ir":true,"ambience":true}`. Change task to scan or reamp and omit reference to test models or export dry rigs. Optional controls include attack_bias in dB, delay mix, ms, feedback, room, decay and chorus. For tonex or amplitube mode supply presets as an array of trusted .vstpreset paths exported by a host for that exact plugin. The standard path produces audio. For a recall check, render two distinct states A, B and then A again from the same DI. Check for an audible difference between A and B, repeatability of A and any rejected selections. Never assume equal audio proves the plugin malfunctioned.

Report exclusions, estimated effects, held-out and baseline component errors, and timing. Lower scores mean closer measured features, never a percentage of accuracy. Leave the prior version available. Recommend a blind listen if attack and spectral results disagree. Only when specifically asked to install a verified preset use `install SESSION Take-XX.wav --confirm-new-preset`. It creates a new file without replacing existing presets. Do not start or switch the live rig unless asked.
