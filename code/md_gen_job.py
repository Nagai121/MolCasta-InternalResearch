"""Generate a self-contained Colab job script for one replica."""
import base64
import sys
from pathlib import Path

tid = sys.argv[1]
tpl = Path("md_colab_template.py").read_text()
payload = base64.b64encode(Path(f"md_inputs/md_{tid}.npz").read_bytes()).decode()
out = Path(f"colab_jobs/md_run_{tid}.py")
out.parent.mkdir(exist_ok=True)
out.write_text(tpl.replace("__PAYLOAD__", payload).replace("__TID__", tid))
print(out, f"{out.stat().st_size / 1e6:.2f} MB")
