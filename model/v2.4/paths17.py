from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
WORK=ROOT.parents[1]/'work/lang17'
for v in (16,15,14,13):
    sys.path.append(str(ROOT.parent/f'axiom{v}'))
