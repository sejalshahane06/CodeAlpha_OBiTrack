import sys
from pathlib import Path
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
at.run()
assert not at.exception, f"Initial render failed: {at.exception}"
print("[PASS] Page 'Run Tracking' rendered cleanly.")

# Switch through every navigation page
nav_radio = at.sidebar.radio[0]
for page_name in ["Results Dashboard", "Audit & Events", "Methodology", "Run Tracking"]:
    nav_radio.set_value(page_name).run()
    assert not at.exception, f"Page '{page_name}' failed: {at.exception}"
    print(f"[PASS] Page '{page_name}' rendered cleanly.")

# Switch tracking mode radio
mode_radio = at.sidebar.radio[1]
for mode_name in ["ByteTrack Baseline", "Adaptive Memory Tracking"]:
    mode_radio.set_value(mode_name).run()
    assert not at.exception, f"Mode switch '{mode_name}' failed: {at.exception}"
    print(f"[PASS] Mode switch '{mode_name}' rendered cleanly.")

print("\nALL STREAMLIT UI SMOKE TESTS PASSED!")
