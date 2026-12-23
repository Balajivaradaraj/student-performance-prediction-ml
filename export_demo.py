"""Export the two fitted regression models to a standalone static browser demo."""
import csv
import json
import shutil
from pathlib import Path
import joblib
from schema import MODES, fields_for

ROOT = Path(__file__).resolve().parent

def export_params(mode):
    pipeline = joblib.load(ROOT / f"models/{mode}.joblib")
    pre = pipeline.named_steps["preprocess"]
    numeric = pre.transformers_[0][2]
    categorical = pre.transformers_[1][2]
    scaler = pre.named_transformers_["numeric"]
    encoder = pre.named_transformers_["categorical"]
    reg = pipeline.named_steps["regressor"]
    params = {"numeric":numeric, "categorical":categorical, "mean":scaler.mean_.tolist(),
              "scale":scaler.scale_.tolist(), "categories":[a.tolist() for a in encoder.categories_]}
    name = type(reg).__name__
    if name == "Ridge":
        params.update(kind="ridge", coefficients=reg.coef_.tolist(), intercept=float(reg.intercept_))
    elif name in {"GradientBoostingRegressor", "RandomForestRegressor"}:
        def tree_params(est):
            tree=est.tree_
            return {"left":tree.children_left.tolist(),"right":tree.children_right.tolist(),"feature":tree.feature.tolist(),
                    "threshold":tree.threshold.tolist(),"value":tree.value[:,0,0].tolist()}
        if name == "GradientBoostingRegressor":
            params.update(kind="gradient_boosting",intercept=float(reg.init_.constant_.ravel()[0]),learning_rate=reg.learning_rate,
                          trees=[tree_params(est) for est in reg.estimators_.ravel()])
        else:
            params.update(kind="random_forest",intercept=0,learning_rate=1/len(reg.estimators_),trees=[tree_params(est) for est in reg.estimators_])
    else:
        raise ValueError(f"Unsupported export type {name}")
    return params

def build(destination):
    destination=Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    config={"modes":{m:{"name":MODES[m],"fields":fields_for(m)} for m in MODES},
            "metrics":json.loads((ROOT/"models/metrics.json").read_text())}
    models={mode:export_params(mode) for mode in MODES}
    (destination/"model-data.js").write_text("globalThis.GRADE_SCOPE_CONFIG="+json.dumps(config,separators=(",",":"))+
        ";\nglobalThis.GRADE_SCOPE_MODELS="+json.dumps(models,separators=(",",":"))+";\n")
    shutil.copy(ROOT/"static/browser_model.js",destination/"browser_model.js")
    html=(ROOT/"templates/index.html").read_text().replace("{{ url_for('static', filename='style.css') }}","./style.css").replace(
        '<script src="{{ url_for(\'static\', filename=\'app.js\') }}" defer></script>',
        '<script src="./model-data.js" defer></script><script src="./browser_model.js" defer></script><script src="./app.js" defer></script>')
    html=html.replace('href="/api/sample/grades"','href="./sample-grades.csv" download').replace("Connecting to ML model…","Loading fitted ML models…").replace("Portfolio research prototype","Browser-local model inference")
    for symbol in [" ↗"," ↓"," →"]:
        html=html.replace(symbol,"")
    html=html.replace('<span aria-hidden="true">→</span>','')
    (destination/"index.html").write_text(html)
    js=(ROOT/"static/app.js").read_text().replace(
        'const response=await fetch(url,opts);const data=await response.json();\n  if(!response.ok)throw new Error(data.error||"The service could not complete your request.");return data;',
        'return globalThis.GradeScopeBrowser.localRequest(url,opts);').replace('"/api/sample/"+mode','"./sample-"+mode+".csv"')
    js=js.replace("Predict final grade →","Predict final grade").replace("Run batch prediction →","Run batch prediction")
    (destination/"app.js").write_text(js)
    css=(ROOT/"static/style.css").read_text()+'\n:root{font-size:16px}.field label,.field select,.field input,.mode-control button,.primary,.secondary{font-size:14px}.notice,.panel-head p,.heading p,.muted{font-size:14px}.eyebrow{font-size:12px!important}.field select{appearance:none;padding-right:26px;background-image:linear-gradient(45deg,transparent 50%,#52677b 50%),linear-gradient(135deg,#52677b 50%,transparent 50%);background-position:calc(100% - 15px) 18px,calc(100% - 10px) 18px;background-size:5px 5px;background-repeat:no-repeat}@media(max-width:700px){.field label,.field select,.field input{font-size:13px}.mode-control button{font-size:12px}}\n'
    (destination/"style.css").write_text(css)
    for mode in MODES:
        fields=fields_for(mode)
        with (destination/f"sample-{mode}.csv").open("w",newline="") as fp:
            writer=csv.DictWriter(fp,fieldnames=list(fields));writer.writeheader()
            writer.writerow({k:v["default"] for k,v in fields.items()})
            writer.writerow({k:{"G1":8,"G2":9,"studytime":1,"failures":1}.get(k,v["default"]) for k,v in fields.items()})
    print("Exported fitted-model browser demo to",destination)

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("destination",nargs="?",default=str(ROOT/"browser-demo"))
    build(parser.parse_args().destination)
