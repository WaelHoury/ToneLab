# Testing ToneLab

This build was exercised on Windows with Python 3.11.6. Run the commands in [the studio guide](docs/guide.md#verify-the-build) from a clean source directory. Use a private test data directory for manual experiments. All packaged fixtures are generated locally. No IK files, accounts or real presets are needed for the automated tests.

## Version 2.2 checks

Run `python -m unittest tests.test_precision tests.test_server -v` and `node tests/test_studio.js` from the unpacked source archive. The precision tests use local fixtures and a stand-in plugin. They cover clean and damaged inputs, recovery of a known EQ change, abstention when there are no shared notes, preset import, locked devices, selected trials, unchanged source files, exact cabinet data on recall, anonymized review and the next revision draft. The local server tests include uploading a preset and inspecting its controls without loading a plugin.

An offline Windows integration check used AmpliTube 5.10.8, a nine-second private DI, a previous render of that DI and a single-path preset with a native amp and a custom cabinet. The session made seven render calls, tested two gain settings, kept the existing cabinet when the harmonic correction did not help and verified a serialized preset. It exported the cabinet, two anonymous samples, the reference and the review brief. This checks preset handling and repeatability. It does not measure similarity to an artist or establish an improvement on other rigs. No private inputs or renders are distributed.

## Version 2.1 results on this machine

| Test | Result |
| --- | --- |
| Python regression tests | 195 passed, including child processes, real file I/O, fake hosts, the warm render process and the loopback HTTP server |
| Studio control checks | Passed in the Node simulation, including pending selections, optional files and the 2.0 and 2.1 panels |
| Extended pitch test | All 93 tones detected within 12 cents over 46.25–1,760 Hz. Worst median pitch error for one tone was 0.113 cents |
| Echoes on dry and effected guitar simulations | 71 of 90 delays within 1 ms, 19 withheld, zero incorrect readings and zero false detections in 30 dry controls |
| Rig ranking | The closer processing chain won all 15 reserved comparisons. An injected 47 ms offset measured 48 ms on all five styles |
| IR fitting | All 12 reserved comparisons improved. Mean weighted error fell from 1.958 to 0.759 dB |
| Media import | 14 of 14 mono and stereo MP3, M4A, MP4, WebM, FLAC, Opus and Ogg tests passed |
| Maximum comparison batch | 32 six-second takes plus reference, all 32 reserved scores available in 5.51 seconds |
| Long stereo recording | 180 seconds analyzed in 3.71 seconds, including pitch and effects |
| Ten-second reference | Median 96.3 ms over five passes, excluding decoding, separation and plugin loading |

Accuracy figures in this table were measured again with 2.1 and did not change. Times are from 2.0. Comparing individual picks adds about 0.3 seconds per six-second take, so the maximum batch takes about twice as long. Set `"strings": false` to skip it.

The pitch score uses each steady tone's median estimated frequency. It does not characterize polyphonic transcription. The media tests require the original channel count, the requested number of frames, less than 0.6 dB level drift, at most 4 ms of measured lag and a 374 ms delay detected within 1 ms. The maximum batch included a very quiet export. The loudness spread of the 33 playback copies rounded to 0.00000 LU. Hardware, codec builds, thread counts and the source material all affect results.

## Version 2.1 checks

Run `python benchmark_v21.py` for the [recorded results](benchmark-v21-results.json). It uses generated guitar and an invented plugin with invented pedals and amps. It proves that the search, routing, recall checks and scoring work together. It does not show how close AmpliTube can get to a particular record.

| Measurement | Observed result |
| --- | --- |
| Picks in 16 ringing arpeggios, clean and driven, within 25 ms | 567 of 576 found with 9 extra. The 2.0 detector found 341 with 63 extra |
| Pitch shift by ±1, ±3 and ±5 semitones over 14.5 seconds | First, middle and last pick within 2 ms, all 48 picks kept, no measurable drift, tuning within 1.2 cents |
| Pick attack request on ringing notes | 4 dB asked gives 2.0 dB, against 0.5 dB with a 2.0 recipe |
| Left and right cabinets on four stereo targets, reserved audio | Mean error 1.48 dB with one shared response and 0.45 dB with two. All four stay safe in mono |
| Mono repair | Inverted, late, and late and inverted sides recover fully. Comb filtering improves from −11.7 to −6.6 dB in the worst band and is still reported as unsafe |
| Hidden rig with one amp and an acoustic pedal, different performance | Reserved error 1.94 → 1.22. The exact hidden rig scores 1.14 |
| Hidden rig with two amps, different performance | Reserved error 1.07 → 0.93. The exact hidden rig scores 0.95 |

A wider development study used 18 hidden rigs, 15 of them recorded with a different performance. The chosen chain was closer than the starting rig on reserved audio in 17. In the other it was 0.16 dB further away. The study also led to a change in the score. In ringing passages the single-pitch harmonic estimate preferred the correct rig in only 49% of comparisons and could add several dB of error to an exact match. It is now left out when individual picks are available.

Two real recordings of one arpeggio were used as a private check. All first, middle and last picks stayed within 1 ms of the original after shifts of ±1 and ±3 semitones. Against 58 hand-marked picks the detector found 58 and 57. The 2.0 detector found 38 in each. The recordings and marks are not part of the source.

The warm render process was tested with a stand-in plugin in a real second process: one load for several jobs, a second job while one runs, a wrong access token, a crash, a hung render, a slow first TONEX amp, a plugin call that blocks the whole process, a failed load, cancelling during load and render, idle closing, an IK application opening, another program holding the library before the first load or later, a closing host that still holds it, and installing a preset while it stays loaded.

### Offline AmpliTube integration

During the 2.1 review, the Windows AmpliTube 5.10.8 plugin loaded in 351 seconds. The following job connected to the same process in 0.02 seconds. The TONEX catalog remained readable while the plugin held the library open. These timings depend on the machine and library.

The test used 6.5 seconds of a private bridge-pickup DI and an earlier stereo render of that performance as the target. A two-amp search chose two clean amps and acoustic simulation. Its error on the reserved ending fell from 3.39 to 1.76. The serialized preset passed recall, and the samples in all four embedded cabinet channels matched the exported WAV files. A separate A/B/A check on the earlier rig distinguished the changed pedals and reproduced the starting sound within the wet-rig tolerance. This tests matching a known render of one performance. It cannot establish how closely a rig reproduces a commercial recording.

The plugin clears the last two samples of each 2,048-sample cabinet when it saves a preset. ToneLab now clears them before it embeds or exports a cabinet, and the stand-in plugin behaves the same way in the tests. The recall check is unchanged. The first TONEX amp in a newly loaded plugin used more than 160 seconds of processor time. The longer limit for that first amp and the handling of a blocked process have only been tested with the stand-in plugin.

## Version 2.0 checks

Run `python benchmark_v2.py` for the [recorded synthetic benchmark](benchmark-v2-results.json). The supplied results use generated audio. Times are specific to this machine and CPU load.

| Measurement | Observed result |
| --- | --- |
| 47 ms offset on three differently filtered leads | 46, 47 and 47 ms |
| Three 24-trial audio searches | Reserved error 4.893 → 1.584, 5.109 → 2.299 and 6.632 → 2.826. With 2.1 the same searches reach 1.371, 2.188 and 2.761 |
| Stereo focus on ten two-source mixtures | All improved, median SI-SDR change +13.16 dB |
| Percussion suppression on ten mono mixtures | All improved, median +12.08 dB |
| Combined cleanup on ten three-source mixtures | All improved, median +13.66 dB |
| Synthetic delayed, inverted mic pair | 17 samples of delay and a 50/50 blend recovered |
| Recipe replay | Identical samples for a 384,000-frame reference export on the test machine |

SI-SDR compares the separated waveform against the known target with overall level factored out. These controlled results cannot establish separation quality on a mastered song. Exposed single-note runs are the primary alignment use case. The tests include bends, legato, omissions, timing drift, rests and chordal controls.

### Benchmarks with your own guitar

Run `python benchmark_v2.py --di "your-dry-guitar.wav"` for a controlled challenge using up to six non-overlapping eight-second sections. The program generates temporary versions with a known filter and gain structure, a similar setting and two more distant settings. The closest setting rotates between positions. One local evaluation using a real recorded DI ranked the close variation first on all six sections of one performance. That recording and its detailed measurements are private.

Use `python app.py benchmark suite.json` for real exports with known processing or a separately established listening preference. The [manifest example](skill/tonelab/references/studio.md#reproducible-checks) shows the format. A file may also be an object with file, start and channel. Use passages to score named areas. Only reserved areas determine the ranking when supplied. Add expected only when the label was independently established. Identical top scores produce a tie and no winner. Keep a second performance for a separate reliability test.

The 2.0 reviewer passes exercised the build with isolated user folders, synthetic audio, fake plugin responses and the shipped skill. They led to fixes for pickup calibration, optional upload races, ambiguous directions, independent cleanup windows, monitor playback cues, search checkpoints and gain-only or silent recalls. The browser check covered demo generation, a 1:45 bookmark, measured sound lookup, a blind reveal and matched-note loops.

## What the regression suite protects

- A one-sided stereo DI retains its recorded gain. Near-cancellation selects the stronger side and produces a note. Very quiet material receives a loudness estimate and warning. Quiet or clipped processed takes are labeled.
- Comparisons use a shared span. The held region cannot change the designed IR. Short clips, rests, unmatched take lengths and a late-only guitar entrance have dedicated tests.
- Tuning the reference keeps named passages, gaps and the reserved ending apart. Changing only the reserved audio leaves the fitting audio and the exported cabinet identical, sample by sample.
- A request for two amps never selects a chain with one. Failed blending, assembly and final recall each have a test. Automatic still falls back.
- Missing inputs, tiny pitch changes and malformed values of any type are reported before audio or a plugin opens. Pitch and mono checks fail when no take could be read.
- A failed or cancelled scan leaves the previous index intact. A recent rejection takes precedence over an old profile-specific success. Corrupt index rows and incomplete sessions are skipped.
- Simulated hosts exercise unsupported selections, changed routing, incorrect model state, stereo or polarity changes, invalid samples, headroom failures, altered IRs, cancellation before loading and failed final recalls. Target-specific cabinet fits are kept out of the model sound index.
- HTTP tests cover upload deduplication with distinct take names, worker isolation, cancellation, preference recall, explicit install confirmation and invalid requests. The interface simulation checks out-of-order uploads, changing or clearing the saved guitar profile, changing pages during a request, single-job plugin consent and 64 unique blind labels.
- A separate manual browser check imported a local WebM at 105 seconds and compared WAV and FLAC takes. Blind playback, saving a preference, reload and processing-mode changes were checked. The cached separator was exercised separately through the command line.

## Limitations

**2.1 has had one short round of real plugin checks.** They are described under Offline AmpliTube integration. The rest of the chain search was tested with a simulator built on the structure of saved AmpliTube 5.10.8 presets. Before relying on it with your own amps and pedals, run one short job with one amp and one with two amps, and check that every finalist reports a verified preset. A setting that AmpliTube stores differently is rejected by the recall check and is never saved.

String and fret are estimates. Pick matching needs similar playing in both recordings. Dense strumming usually switches it off. With a DI from another performance, attack and dynamics are less certain than tone. Pitch shifts near an octave are audible and are flagged.

The tone, codec and ranking fixtures are synthetic. Echo detection is deliberately conservative, especially on repeated muted notes. Separating a guitar from a full mix can remove important notes. Inspect the original audio as well. A web link requires a local excerpt first.

The automated stress tests use simulated plugins. A separate opt-in check used the authorized Windows VST3 plugins AmpliTube 5.10.8 and TONEX 1.10.1 in offline workers with Pedalboard 0.9.26. The AmpliTube template bridge tested two models with a 24-second recorded DI, a held-out ending, cabinet fitting, effects and a second readback of serialized presets. The TONEX test switched between two host exports differing in amp EQ and returned to the first sound. There was zero sample difference on return. Other DAWs and versions remain untested. A successful readback cannot guarantee a particular sound on another machine.

The plugins updated library bookkeeping even though the session used no install or save command. A before-and-after check covered file hashes, SQLite table contents, relevant settings and Windows endpoint defaults. Preset and model data stayed unchanged. Repeat those checks against your own backup when evaluating another plugin version. Keep private recordings, plugin states and library backups outside the source archive.

The installation tests exclusively used temporary destinations. Keep any future integration runs opt-in and separate from an active recording session.
