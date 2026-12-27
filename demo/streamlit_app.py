"""Entry point for the public demo link (Streamlit Community Cloud). See "Public demo" in the README."""

import os
import sys
from pathlib import Path

os.environ["ARGUS_PUBLIC_DEMO"] = "1"  # must be set before the app is imported

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import tender_audit_platform

tender_audit_platform.main()
