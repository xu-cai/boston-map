"""Run a list of scenarios sequentially (each a fresh process so memory is released)."""
import sys, json, subprocess, os
specs = json.load(open(sys.argv[1]))
for name, spec in specs.items():
    if os.path.exists(f"work/scen/{name}.json") and "--force" not in sys.argv:
        continue
    r = subprocess.run([sys.executable, "model/run_scenario.py", name, json.dumps(spec)] + (["--layers"] if "--layers" in sys.argv else []),
                       capture_output=True, text=True)
    out = [l for l in r.stdout.splitlines() if l.startswith(name + ":")]
    print(out[-1] if out else f"{name}: FAILED\n" + r.stderr[-2500:], flush=True)
