# Precision matching in ToneLab 2.2

In **Match**, choose the reference and the dry take or processed exports. Reserve a different phrase for checking the result. In plugin mode, close the standalone IK applications and confirm offline use for each job. The app writes a new session. Installation is always a separate step.

The CLI equivalents below use Python 3.11. Replace the paths and use your own recordings, presets and impulses. Run `python app.py check job.json` before `python app.py run job.json`. Check validates the request and file presence. The worker checks control availability and the plugin verifies recall.

## Start with an existing sound

In AmpliTube Match, open **Refine an AmpliTube preset**, select a trusted local .at5p and press **Read controls**. Leave the automatic chain and ambience searches off. A blank field preserves the saved value. A single value fixes it. Comma-separated values are alternatives, tested in order against the current best fit. Use the template's units. Keep the saved spelling of enumerated values.

```json
{
  "task": "match", "mode": "at5", "allow_plugin": true,
  "reference": "C:/music/target.wav", "di": "C:/music/my-dry.wav",
  "base_preset": "C:/music/my-rig.at5p",
  "controls": {"RackMaster/Slot1.DelayTime": 315},
  "vary": {"RackMaster/Slot1.Mix": [8, 12, 16]},
  "budget": 18, "seconds": 20, "blind_review": true
}
```

Use `python app.py controls my-rig.at5p` to see actual keys. Edit sounding devices. A mix change alone does not activate a bypassed slot. The importer accepts single and dual Chain11 and Chain12 presets. It keeps existing devices and routing, and exposes numeric controls, on/off states and supported rack modes. Model identifiers, file paths and encoded data stay protected. A setting that the plugin rejects cannot be used to verify a preset. No setting is universally valid for every device.

The starting rig and new copy are rendered separately. The search makes one pass over the varied fields, keeping an improvement before moving to the next field. Allow up to nine renders for a repeatable baseline, initial fit and final serialized recall, plus one for harmonic fitting and one for explicit EQ or direction. The output level remains locked. If recall lacks headroom, reduce `Output.Output` on the working copy. Review the reserved score, the original and the new take before choosing. Inspect `Chain-01.json` for changes and final settings.

## Build a new chain

Run `python app.py capabilities --devices` or **Show my pedals and amps**. Select the exact amp names and pedal IDs from that machine. Use the stable device model ID from the device list for repeatable jobs. Local names such as drive-1 can change after the saved preset collection changes. The example uses illustrative device names.

```json
{
  "task": "match", "mode": "at5", "allow_plugin": true,
  "reference": "C:/music/target.wav", "di": "C:/music/my-dry.wav",
  "chain": "single", "amps": ["MyAmp"], "gain": 6.5,
  "amp_controls": {"MyAmp": {"LeadVolume_MyAmp": 7, "Bass_MyAmp": 4}},
  "fixed_pedals": [{"device": "drive-1", "settings": {"Drive": 1.5}}],
  "pedals": ["eq"], "budget": 48,
  "ambience": true, "delay": 12, "ms": 305, "feedback": 16,
  "room": 18, "decay": 2.1, "delay_mode": "LR",
  "delay_filter": 4200, "reverb_color": 5200, "reverb_density": 90
}
```

Gain supplies the starting value on compatible native and TONEX amps. A native control in `amp_controls` overrides that start and stays fixed. Fixed pedals go first on each path in the specified order. Any omitted pedal settings use the saved device defaults. The separate `pedals` list controls optional search. Set it to [] to exclude extra pedals. Rack controls require the matching slots and ambience. Parameter names are case-sensitive. Check for unsupported models, rejected settings and changes in the stage log.

## Cabinets and harmonic fitting

- `cabinet_ir` accepts a short WAV, AIFF or FLAC for path A of a single-chain search or an imported preset. The loader converts to 48 kHz, pads short IRs, tapers longer IRs at 2048 samples and clears the last two samples for AmpliTube recall. A supplied IR stays fixed unless you explicitly add corrections. Check mono compatibility before use.
- `harmonic_ir: true` measures stable pitch groups common to the reference and render, independent of phrase order. It estimates up to 20 partials per pitch, weighs audible peaks more strongly, and fits a smooth residual at 128 log-spaced frequencies. A separate level per pitch accounts for different picking volumes. The automatic correction is scored against the intended training tone, including tilt, before applying explicit EQ. ToneLab keeps the broad fit if the correction scores worse. Individual residual gains are bounded at ±6 dB. The same correction is applied to both sides to preserve their relationship. It uses the fitting passages only. Check the partial count and fallback reason before trusting a fit. Chords, vocals, different notes and short attacks can make a comparison unreliable.
- `ir_bands` is a list of fine EQ changes. For example, `[{"hz":2400,"db":-1.5,"octaves":0.12}]` softens a narrow upper-midrange peak. Width is the standard deviation in octaves. Up to 32 changes can be combined. Total correction is limited to ±18 dB before peak management. Very narrow corrections are limited by the finite IR length.
- In audio mode choose **Cabinet IR** or leave joint search off in Match. Set `amp_only` only for a cabless export. In imported presets the residual needs an active custom IR on every sounding amp path. Supply a replacement for a stock single cab. Explicit changes are retained even if the score worsens. An automatic residual alone must improve the fit.

## Recording diagnostics

Set `cleanup` to `inspect` first. The report lists clipped frames, silent runs, repeated digital blocks and isolated click candidates at the original sample rate, before conversion to 48 kHz. Sample positions and block lengths refer to the selected source window. Use `block_sizes` to supply up to 32 known packet lengths in samples. `repair` keeps the source and duration, saves the original alongside edited takes and smooths abrupt repeat joins. It also median-filters isolated single-sample spikes. Quiet repeats can be reported without being changed. Clipping and silent gaps are report-only. No missing performance is generated. Review pick attacks by ear. A repaired recording cannot fix future live buffer problems.

## Independent listening and revisions

Enable `blind_review` in Match, Cabinet IR or Compare. Give a fresh reviewer only the local Review folder. Samples have anonymous random labels and matched audition levels. The folder includes Brief.json and the reference when one was supplied. Keep the answer key in result.json private. A review does not save a user preference. The app never sends audio to a service.

After approving a review, draft the next job in a UTF-8 file.

```sh
python app.py revision SESSION Sample-02 "less fizz, more vocal" --notes "Check held notes" > next.json
```

This command uses the selected raw take for an audio retouch, or its verified preset and DI for native refinement. The reference comes from the same listening round. For a plugin draft, review the controls, set allow_plugin to true when authorized, then check and run it. A spectral direction on an imported preset edits its custom cabinet. For dynamics, add explicit control trials or choose an audio retouch. A prior round with no reference needs a new match. To keep your own inputs, enter the review object in the studio or job using session, choice, direction and optional notes. Compare the reserved passage again. Do not treat a reviewer preference as objective proof of a match.
