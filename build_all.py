import os, sys, math, wave, struct
from pathlib import Path

ROOT = Path('/Users/ayu/Developer/sonoretina-crossmodal-sensory-substitutor')
(ROOT / 'src' / 'sonoretina').mkdir(parents=True, exist_ok=True)
(ROOT / 'tests').mkdir(parents=True, exist_ok=True)
(ROOT / '.github' / 'workflows').mkdir(parents=True, exist_ok=True)

print('Directory hierarchy verified at', ROOT)
