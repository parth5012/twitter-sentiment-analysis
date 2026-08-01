import joblib
import os
from pathlib import Path
import sys
if __name__=='__main__':
    script_path = Path(sys.argv[0]).resolve()
    script_dir = script_path.parent
    os.chdir(script_dir)
    
model = joblib.load('model/model.pkl')
mem = joblib.Memory('./cachedir',verbose=0)

@mem.cache
def predict(x):
    return model.predict(x)

