"""Local preview of the poster artboard: strip the DC runtime, point /_blob/ ids at local PNGs, screenshot with Chrome.
Usage: python preview.py <Main.dc.html> <png dir> <out.png>"""
import os
import re
import subprocess
import sys

src, figdir, out = sys.argv[1:4]
BLOBS = {"84ffbecce70251a206f017c53c33801c": "pf_rollouts.png", "a3ca17a656e1450bd93e39a03c1d5491": "pf_horizon.png",
         "73f5b6995e441f12063910293e035841": "pf_ndcg.png", "5f726cfe6974a04e991921622fdc63af": "pf_unseen.png",
         "df0e052634bd9445097b0d89211c25af": "pf_forget.png", "57bae4ed3f5e703948f962a4841fc223": "pf_physion.png",
         "1a7e23e42f151d529b25258643949363": "pf_params.png", "780fc764206bf16965e5e267a2c4be13": "pf_embed.png",
         "d4c875a79708c4365412d6775985dd65": "pf_hist.png", "11adabdd17a89e9d7871b386000388a1": "pf_physion_e1.png", "4a48a1e98bcc71faa0add5dd36f62711": "qr_demo.png", "2e9ef1eafddfffe33f1fb642d5ba4b4c": "bits_logo.jpeg"}
s = open(src).read()
s = s.replace('<script src="./support.js"></script>', "")
s = re.sub(r'<script type="text/x-dc".*?</script>', "", s, flags=re.S)
for k, v in BLOBS.items():
    s = s.replace(f"/_blob/{k}", "file://" + os.path.abspath(os.path.join(figdir, v)))
html = os.path.join(os.path.dirname(os.path.abspath(out)), "preview.html")
open(html, "w").write(s)
subprocess.run(["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "--headless=new", "--disable-gpu",
                "--hide-scrollbars", "--allow-file-access-from-files", "--virtual-time-budget=8000",
                "--window-size=3179,4494", f"--screenshot={os.path.abspath(out)}", "file://" + html],
               check=True, capture_output=True)
print("ok", out)
