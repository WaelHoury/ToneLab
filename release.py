"""Build the portable source archive from named public files only. No user folders."""

import argparse
import zipfile
from pathlib import Path

FILES = (
    """alignment.py app.py assist.py audioio.py chain.py chainfit.py config.py desktop.py dsp.py engine.py
isolate.py musician.py native.py optimizer.py options.py pitch.py preparation.py renderhost.py rig.py
stereo.py strings.py studio.py tools.py precision.py refinement.py listening.py tests/test_precision.py
benchmark.py benchmark_stress.py benchmark_extended.py benchmark_real.py benchmark_v2.py benchmark_v21.py
benchmark-results.json benchmark-extended-results.json benchmark-stress-results.json benchmark-v2-results.json
benchmark-v21-results.json docs/guide.md docs/precision.md docs/studio.png .gitattributes
ui/app.js ui/console.js ui/console.css ui/studio.js ui/studio.css ui/style.css ui/index.html ui/mark.svg
skill/tonelab/SKILL.md skill/tonelab/agents/openai.yaml skill/tonelab/scripts/tonelab.py skill/tonelab/references/studio.md
tests/__init__.py tests/synthetic.py tests/test_alignment.py tests/test_audio.py tests/test_chain.py
tests/test_echo.py tests/test_edition.py tests/test_host.py tests/test_jobs.py tests/test_optimizer.py
tests/test_preparation.py tests/test_resilience.py tests/test_rig.py tests/test_server.py tests/test_strings.py
tests/test_studio.js
requirements.txt requirements-vst.txt README.md TESTING.md LICENSE .gitignore release.py start-tonelab.sh""".split()
    + ["Start ToneLab.cmd"]
)


def build(destination):
    root = Path(__file__).resolve().parent
    destination = Path(destination)
    if destination.suffix.lower() != ".zip":
        raise ValueError("Choose a new ZIP file.")
    content = {}
    for filename in sorted(FILES):
        src = root / filename
        if not src.is_file() or src.resolve() != src or src.is_symlink():
            raise ValueError("Missing or linked release file " + filename)
        data = src.read_bytes()
        if filename == "docs/studio.png":
            if not data.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("Invalid studio screenshot.")
        else:
            data.decode("utf-8-sig")
        content["ToneLab/" + filename] = data
    if len(content) != len(FILES):
        raise ValueError("Duplicate release file.")
    with zipfile.ZipFile(destination, "x") as archive:
        for name, data in content.items():
            entry = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = (0o100755 if name.endswith(".sh") else 0o100644) << 16
            archive.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() or set(archive.namelist()) != set(content):
            raise RuntimeError("Archive verification failed.")
    print(f"{len(content)} source files · {destination.stat().st_size} bytes · {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    build(parser.parse_args().destination)
