"""Optional numerical parity check; requires Node.js and exported browser-demo files."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
import joblib
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from schema import fields_for

def main():
    df=pd.read_csv(ROOT/"data/student-mat.csv",sep=";")
    program = """require('./browser-demo/model-data.js');
require('./browser-demo/browser_model.js');
const rows=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
console.log(JSON.stringify(rows.map(r=>GradeScopeBrowser.infer(r,process.argv[1]))));"""
    for mode in ("early", "grades"):
        frame=df[list(fields_for(mode))]
        result=subprocess.check_output(["node","-e",program,mode],input=json.dumps(frame.to_dict("records")).encode(),cwd=ROOT)
        js=np.asarray(json.loads(result))
        py=np.clip(joblib.load(ROOT/f"models/{mode}.joblib").predict(frame),0,20)
        assert np.allclose(js,py,rtol=0,atol=1e-10),mode
        print(mode, "passed parity for", len(frame), "rows")
if __name__ == "__main__":
    main()
