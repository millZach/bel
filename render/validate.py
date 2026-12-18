import sys
from pathlib import Path
sys.path.insert(0,str(Path('render').resolve()))
from film import main
main(True)
