"""Regenerate reports/report.md from results/processed (equivalent to `llm-roofline report`)."""
from pathlib import Path

from llm_roofline.analysis.report import generate_report

hw = Path("results/hardware_profile.json")
print(generate_report("results/processed", hw if hw.exists() else None, "reports/report.md"))
