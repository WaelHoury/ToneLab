# ToneLab 2.2 field guide

Commands below are arguments to the local skill script. Use doctor first, then `capabilities` for the current option list. Start with exported audio. ToneLab cannot record live audio, fetch a song or infer the artist's unique equipment. If a link is the only input, identify the requested interval and locate a matching local file or ask for one.

## Reference and performance

- `song "URL"` extracts a YouTube video ID and optional start_s. The song_url field saves a bookmark. Set start separately. Use zero for a file already trimmed to the requested point.
- Use `run -` with this JSON via standard input. Supply absolute local paths.

```json
{"task":"analyze","reference":"C:/music/mix.wav","start":105,"seconds":24,"preparation":"survey","low":150}
```

Check the proposed views, stereo pan peaks and contamination warning. Compare original and processed audio. Try preparation set to focus or combined with pan between −1 and 1, or harmonic for percussion. A value of zero is the stereo center. The channel field selects the original input first, including optional local Demucs via guitar. Low confidence can keep the original signal. A pitch track can be a vocal.

For compare, ir or match use `"align":true` to pair single notes in performance order. Check coverage, note-pair confidence, timing residuals and attack/sustain differences. Look at Notes.csv or the full result. A reported delay between takes is different from an echo. Avoid applying note corrections to chords or mixed passages. Alignment is a diagnostic only. The paired attack field is a median absolute error over time-matched picks. The alignment field compares matched notes. The held components compare aggregate descriptors. These three can rank takes differently. For named passages, measured always uses the unchanged reference. Compare the selection score with playback fit when an effect tail crosses a passage boundary.

## Search with independent evaluation

```json
{
 "task":"match","reference":"C:/music/target.wav","wet":["C:/music/rig-a.wav","C:/music/rig-b.wav"],
 "seconds":24,"search":true,"budget":24,"ambience":true,"align":true,
 "passages":[
  {"name":"Attack","start":0,"take_start":0.2,"seconds":6,"role":"fit"},
  {"name":"Bend","start":7,"take_start":7.1,"seconds":6,"role":"fit"},
  {"name":"Ending","start":17,"take_start":17,"seconds":6,"role":"held"}
 ]
}
```

Choose 2–12 non-overlapping sections at least 0.5 s long inside the shared duration after offsets. Use the same take offsets for all renders of a single performance. The fit regions have equal weight. Without passages the default split is 72/28 when the recording allows it. Review measured errors for each phrase. Tuning biases affect fit only. Check both the starting take and the unaltered reference. Report regressions on reserved passages. For stronger evidence repeat on a new recording.

- Audio search renders drive, compression, transient shaping, four EQ bands, and optional space. For user-provided mic IRs include `"amp_only":true` and impulses with 1–32 short WAV, AIFF or FLAC paths in original order. Use only a verified cabless input. Allow at least one trial per IR plus seven more for blending and refinement. Budget is per take, maximum 120. To design a filter without IR files, omit search and use the standard Match or Cabinet IR tools.
- `replay RECIPE.json NEW-EXPORT.wav NEW-OUTPUT.wav --seconds 24` renders a recipe on a new export. Supply `--ir FILE` for each original impulse in the same order if used. Output must be a new file. The default length is 20 seconds. Choose 0.5–180 seconds. EQ gains are ordered 150, 600, 2200 and 5000 Hz. Check raw peak before playback. After direct edits, verify signed differences in warmth, air and attack versus the input. The recipe is an offline chain, separate from a vendor preset.
- To resume an interrupted audio search, resubmit the same job with resume set to its session ID and an equal or larger budget. Keep input order, target and options consistent. To link versions without resuming, set parent to a completed session ID.
- `tune "less fizz, more vocal and a tighter pick attack"` previews the local phrase parser. Pass the approved text as direction on a match. Review recognized and skipped words, especially negations. By default direction changes the fitting target relative to the reference. For a request to change a specific full-rig export directly, use Match with `"retouch":true`, the original reference and that wet file. Turn off search and ambience. This applies the direction to the take itself and scores both versions against the unchanged reference. Listen before treating the edited version as an improvement. For personal taste use `preferences` to inspect the contrast between saved picks and other takes. Only set `"use_preferences":true` if the goal includes that personal bias. Use a blind audition to decide between finalists. Save a pick only when the user has chosen one.

## Complete AmpliTube chain

Only for requested plugin work with the safeguards in SKILL.md. Run `capabilities --devices` first. It reads the user's saved presets without opening the plugin and lists the usable pedals, their control ranges and the amps. A pedal kind is available only when one of those presets contains it.

```json
{
 "task":"match","mode":"at5","allow_plugin":true,"chain":"auto",
 "reference":"C:/music/target.wav","start":0,"di":"C:/music/dry.wav","di_start":0,"seconds":20,
 "models":["GUID from catalog","second GUID"],"amps":["auto"],
 "pedals":["acoustic","compressor","eq","drive"],
 "ambience":true,"stereo_ir":true,"width":1.0,"mono_safe":true,"budget":60,"host_idle_minutes":30
}
```

- `chain` is single, dual or auto. auto keeps a second amp only when it is clearly closer on audio its cabinets were not fitted to. `dual` selects only a chain with two paths. If none passes, `selected` is null, a warning gives the reason and a verified single amp may appear under `alternatives`.
- `pedals` limits the kinds that may be used. `[]` allows none. Leave out what the reference clearly lacks to save renders.
- `budget` counts plugin renders. Use 40–60 for one amp and 60–100 for two. With fewer than about 20 only the amps, cabinets and a few controls are tested.
- A DI of the same performance gives the most reliable result. With another performance the search still ranks amps and cabinets, but attack and dynamics are less certain. Use 12 seconds or more.

`result.json` then contains `chain`:

| Field | Meaning |
| --- | --- |
| support, unsupported | What the presets allow, and each requested item that cannot be used, with the reason |
| stages | Every decision in order: stage, name, change, settings, error, previous_error, components, status and reason. Status is accepted, rejected, failed or skipped |
| two_fold_error | Error on the half of the passage each cabinet was not fitted to. A better guide than the fit |
| second_amp | used, and the reason it was kept, dropped or not available |
| comparison | Starting rig and finalists: status (starting rig, selected or alternative), layout, fit, held, picks_held and mono_loss_db |
| selected, settings | The chosen take and every active control of its chain. selected is null when no chain of the requested layout passed |
| alternatives | Other verified finalists with layout, preset, settings and confidence |
| confidence | level, supports and limits in plain words |

Each finalist also has `verified`, `digest`, `ir`, `ir_b` and `mono` on its clip, plus ToneLab-NN.at5p and Chain-NN.json in the session. Change the job according to the stages. For example, raise the budget if useful changes were skipped, add a contrasting amp if every amp has a similar error, or remove a pedal that was always rejected. The next job starts at once while AmpliTube is loaded.

## Individual picks

Picks are found by new energy, so a note counts even while other strings ring. In match, ir and compare the picks of both recordings are paired. When enough pair, they carry 35% of the score. Read `strings` on the result for pairing confidence, tempo drift and tuning difference, and `strings` on each clip for `fit` and `held`: pairs, error, components (tone_db, attack_db, ring_db, level_db) and a row per string. Signed bias fields show the direction. Strings.csv lists every pick. String and fret are estimates. Set `"strings":false` for dense strumming when pairing is weak.

`unused` in a score names whole-phrase measurements that were left out, such as the single-pitch harmonic estimate in a ringing passage.

## Tuning and tempo

```json
{"task":"pitch","wet":["C:/music/take.wav"],"semitones":1,"seconds":20}
```

The smallest change is 0.01 semitones. Leave out semitones and add a reference to detect the difference. `takes_checked` against `takes_requested` shows whether every take was usable. The rest are in `excluded`. Check `pitch.takes[]`: passed, pick_offset_ms for the first, middle and last pick, tempo_drift_ms_per_s, cents_error, attack_change_db, sustain_change_db and problems. Equal file length alone does not prove equal tempo. Never deliver a take with passed false without saying so. For recording, retuning the guitar is better. For fitting, use `reference_shift` so the plugin receives the untouched DI. For a guitar tuned one semitone lower than the recording use −1. Named passages, gaps and the reserved ending are moved separately, so changing reserved audio never changes the fit.

## Mono

```json
{"task":"mono","wet":["C:/music/stereo.wav"],"mono_safe":true}
```

`mono.takes[]` gives verdict, method, and before and after with loss_db, worst_band_db and issues. Unrelated channels lose 3 dB, which is normal width. More is cancellation. The method is unchanged, polarity, arrival time or phase rotation. Set mono_safe false for a report only. Every stereo clip of other jobs has a `mono` report too.

## AmpliTube session

`host status` reports whether the plugin is loaded, by which process, how many renders it has served and when it closes. `host start --allow-plugin --minutes 30` loads it ahead of time, which can take several minutes. `host stop` closes an idle one. Jobs are not queued. A second job is refused while one runs. The first TONEX amp in a newly opened plugin may take up to 15 minutes. Later renders are limited to two minutes plus five seconds per second of audio. If the plugin crashes or a render hangs, that setting is excluded and the plugin is opened once more. A second failure stops the job. If the process is blocked so that it cannot even stop itself, the job ends with its process number. ToneLab never ends it or opens a second one. Wait, check `host status`, and tell the user if it does not recover. A foreign program that has the IK library open, such as a DAW with an IK plugin, stops the job before AmpliTube loads. The message gives its process number. Close it and run the job again. Never delete lock or journal files.

## Calibration and measured library

For profile, set calibrate to an earlier guitar profile ID to compare warm/bright balance, level and attack in each intensity group. Request the same notes at three levels, unchanged interface gain, pickup and knob settings labeled. Relative trim is advisory. Do not change hardware or mixer settings.

For scan on exports add the original synchronized di and setting label. Check matching lengths. Then use `library --reference SESSION --profile PROFILE --exact --touch hard`. Omit --exact for provisional comparisons. Other touch values are soft, medium and all. Use --query to filter setting or model text. Touch-specific results compare spectra. Full takes use the feature score. A different profile or input level can change a ranking.

Only for explicitly requested plugin work, preserve the safeguards in SKILL.md. The optional `"sweep":true` in an AT5 scan tests two more gain positions per eligible model. During a native match `"search":true` expands parameter exploration. For effect trials enable ambience with enough budget for at least six trials per contender. Supplied effect controls stay fixed. Never treat a generic VST3 render or offline JSON recipe as an installed native preset.

## Reproducible checks

`demo NEW_FOLDER` generates an isolated synthetic example and a blind session. `benchmark PATH/TO/suite.json` ranks local recordings without opening a plugin. Use a manifest like the following, with paths relative to it. The optional expected index starts at zero and represents the known nearest take, established independently of scoring. Omit it for unlabeled comparisons.

```json
{"cases":[{"reference":"target.wav","takes":["candidate.wav","control.wav"],"seconds":20,"expected":0}]}
```

Document the number of real performances, the known processing, any abstentions and the difference between same-performance and new-performance results. Do not package personal recordings, presets, session logs or vendor assets with the source.

## Precision and review

Use `controls path/to/preset.at5p` to discover existing numeric and switch fields. In AT5 Match, give base_preset instead of chain or models to preserve a saved rig. Put exact field names and values in controls. Put only fields to explore in vary, each with a list of candidate values. The rest remain unchanged. Allow nine renders plus the trials, one extra for harmonic fitting and one for explicit EQ or direction. Review the original and the verified copy. Chain11 and Chain12 are supported.

For a new chain, use capabilities --devices. Lock parameters in amp_controls keyed by the native amp name and exact saved field names. fixed_pedals takes ordered objects with device and settings. pedals limits additional choices. Set ambience to use delay_mode, delay_filter, reverb_color and reverb_density. cabinet_ir supplies the first cabinet for a single chain or imported preset.

Enable harmonic_ir on sustained single notes with several common pitches. Review the shared partial count and any fallback. Fine EQ uses ir_bands, for example `[{"hz":2500,"db":-1,"octaves":0.18}]`. Use a custom cabinet for each active path on imported presets. In audio mode leave joint search off. For suspicious clicks, try cleanup set to inspect. Use repair on a copy when requested and compare the affected attacks. Never fill gaps.

For an independent review requested by the user, enable blind_review. When delegation is available and authorized, assign a fresh reviewer without conversation history. Pass only Review/Brief.json and the local audio paths inside Review, including the reference if present. Ask for the sample label, time-specific observations and an audible adjustment. Never expose result.json or numerical scores in the prompt. If the reviewer cannot hear the files, say so. No preference should be saved on behalf of the listener.

Use `revision SESSION Sample-01 "less fizz" --notes "check the sustain"` to print the next job for inspection. Use the actual chosen label and supported feedback. A plugin draft needs explicit local plugin opt-in. Confirm that settings are relevant and check the job. Validate the new result on reserved audio, compare by ear and report regressions. Independent review can also be performed by a human with the same folder.
