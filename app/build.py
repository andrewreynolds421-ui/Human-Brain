"""Build the VEGA app for this computer's system with PyInstaller (one folder, no console window).

    python app/build.py --data vega        # vega: the folder made by app/assemble.py

The workers import the project's scripts from vega/code at run time, so PyInstaller does not see their imports:
every standard-library module they import is listed here as a hidden import.
"""
import argparse, ast, glob, os, subprocess, sys

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); a = ap.parse_args()
data = os.path.abspath(a.data); here = os.path.dirname(os.path.abspath(__file__))
mods = set()
for f in glob.glob(os.path.join(data, "code", "*.py")):
    for n in ast.walk(ast.parse(open(f, encoding="utf-8").read())):
        if isinstance(n, ast.Import): mods |= {x.name.split(".")[0] for x in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level: mods.add(n.module.split(".")[0])
hidden = sorted(m for m in mods if m in sys.stdlib_module_names) + ["numpy", "torch"]
ears = os.path.exists(os.path.join(data, "ears_vega_s0.pt"))          # Stage 143: the ears need these too
if ears: hidden += ["scipy", "scipy.signal", "soundfile", "rapidfuzz", "rapidfuzz.process", "rapidfuzz.distance", "sounddevice", "wave"]
eyes = os.path.exists(os.path.join(data, "eyes_vega_s0.pt"))          # Stage 144: the eyes read pictures with Pillow
if eyes: hidden += ["PIL", "PIL.Image", "PIL.JpegImagePlugin", "PIL.PngImagePlugin"]
cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--onedir", "--windowed", "--name", "VEGA",
       "--add-data", f"{data}{os.pathsep}vega"] + ([] if eyes else ["--exclude-module", "PIL"]) + ["--exclude-module", "matplotlib"]
for m in hidden: cmd += ["--hidden-import", m]
if ears:
    cmd += ["--collect-all", "soundfile", "--collect-all", "rapidfuzz", "--collect-submodules", "scipy.signal"]
    try: import sounddevice; cmd += ["--collect-all", "sounddevice"]                    # the microphone (PortAudio)
    except Exception: pass
    try: import _sounddevice_data; cmd += ["--collect-all", "_sounddevice_data"]
    except ImportError: pass
    try: import _soundfile_data; cmd += ["--collect-all", "_soundfile_data"]          # libsndfile, shipped beside soundfile
    except ImportError: pass
cmd.append(os.path.join(here, "vega_app.py"))
print(" ".join(cmd), flush=True)
raise SystemExit(subprocess.call(cmd))
