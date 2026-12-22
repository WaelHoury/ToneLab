"""Pass commands through to the local ToneLab installation."""
import os,sys,subprocess
from pathlib import Path
here=Path(__file__).resolve()
base=Path(os.getenv("TONELAB_HOME",Path(os.environ.get("LOCALAPPDATA",Path.home()/".local"/"share"))/"ToneLab"))
pointer=base/"app-location.txt"
fallback=here.parents[3]/"app.py" if here.parents[2].name=="skill" else Path()
app=Path(os.environ.get("TONELAB_APP") or (pointer.read_text(encoding="utf-8-sig").strip() if pointer.is_file() else fallback))
if not app.is_file() or app.name!="app.py":
    raise SystemExit("Set TONELAB_APP to the full path of ToneLab's app.py.")
exe=app.parent/".venv"/("Scripts/python.exe" if os.name=="nt" else "bin/python")
sys.exit(subprocess.call([str(exe) if exe.is_file() else sys.executable,"-B",str(app),*sys.argv[1:]]))
