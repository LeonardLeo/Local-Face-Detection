"""Check documentation assets."""
from pathlib import Path
import xml.etree.ElementTree as ET
p=Path(__file__).resolve().parent/"docs/patch-benchmark.svg"
assert ET.parse(p).getroot().tag.endswith("svg")
print("Benchmark chart validated.")
