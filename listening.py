"""Anonymous, local, level-matched listening rounds. No network or personal votes."""

import secrets
import shutil
from config import dump


def prepare(s):
    choices = [c for c in s.clips if c["role"] in ("take", "baseline")]
    if not choices:
        s.warnings.append("No candidate for independent review.")
        return
    secrets.SystemRandom().shuffle(choices)
    folder = s.folder / "Review"
    folder.mkdir()
    mapping = {}
    files = []
    for i, c in enumerate(choices, 1):
        key = f"Sample-{i:02}"
        filename = key + ".wav"
        shutil.copyfile(s.folder / c["audition"], folder / filename)
        files.append(filename)
        mapping[key] = c["file"]
    ref = next((c for c in s.clips if c["role"] == "reference"), None)
    if ref:
        shutil.copyfile(s.folder / ref["audition"], folder / "Reference.wav")
    dump(
        folder / "Brief.json",
        dict(
            files=files,
            reference="Reference.wav" if ref else None,
            instructions="Listen blind. Compare attack, body, sustain, harshness, noise and space. Give a choice, time-specific observations and a short tonal direction. Abstain when uncertain.",
            response=dict(choice="", notes="", direction=""),
        ),
    )
    s.result["blind_review"] = dict(folder="Review", samples=mapping)


def feedback(req):
    import app
    from musician import interpret

    review = req["review"]
    data = app.report(app.session(review["session"]))
    chosen = data.get("blind_review", {}).get("samples", {}).get(review["choice"])
    if not chosen:
        raise ValueError("No matching sample in that blind review.")
    direction = review["direction"]
    if not interpret(direction)["changes"]:
        raise ValueError("Use a supported review direction. Preview it with tune.")
    req["direction"] = direction
    return dict(review, file=chosen)


def revision(session, choice, direction, notes=""):
    """Build a reviewer's next job for inspection. Never run or authorize it here."""
    import app

    folder = app.session(session)
    result = app.report(folder)
    review = dict(session=session, choice=choice, direction=direction, notes=notes)
    selected = feedback(dict(review=review))["file"]
    clip = next(c for c in result["clips"] if c["file"] == selected)
    ref = next((c for c in result["clips"] if c["role"] == "reference"), None)
    di = next((c for c in result["clips"] if c["role"] == "di"), None)
    if not ref:
        raise ValueError("This round has no reference. Start a new match with one.")

    def path(name):
        p = (folder / name).resolve()
        if p.parent != folder.resolve() or not p.is_file():
            raise ValueError("The chosen session file is missing.")
        return str(p)

    job = dict(
        task="match",
        reference=path(ref["file"]),
        seconds=min(180, max(0.5, ref["duration"])),
        parent=session,
        review=review,
        blind_review=True,
    )
    if result.get("validation", {}).get("passages"):
        job["passages"] = result["validation"]["passages"]
    if di and clip.get("verified") and clip.get("preset"):
        job.update(
            mode="at5", di=path(di["file"]), base_preset=path(clip["preset"]), allow_plugin=False
        )
    else:
        job.update(mode="audio", wet=[path(selected)], retouch=True)
    return job
