/* Browser-only inference for the hosted demo, using exported fitted sklearn parameters. */
(function(root) {
  function validateBrowser(values,mode,csv=false) {
    const schema=root.GRADE_SCOPE_CONFIG.modes[mode]?.fields;
    if(!schema || !values || typeof values!=="object")throw new Error("Invalid prediction mode or student profile.");
    let clean={};
    for(const [k,s] of Object.entries(schema)){
      let val=values[k];
      if(val===undefined||val===null||val==="")throw new Error(s.label+" is required.");
      if(s.type==="int"){
        if(csv){if(!String(val).trim())throw new Error(s.label+" is required.");val=Number(val);}
        if(!Number.isInteger(val))throw new Error(s.label+" must be a whole number.");
        if((s.allowed&&!s.allowed.includes(val))||(s.min!==undefined&&(val<s.min||val>s.max)))throw new Error(s.label+" is outside the allowed range.");
      }else if(!s.allowed.includes(val))throw new Error(s.label+" must be yes or no.");
      clean[k]=val;
    }
    return clean;
  }
  function infer(values,mode) {
    const params=root.GRADE_SCOPE_MODELS[mode];
    const x=params.numeric.map((k,i)=>(values[k]-params.mean[i])/params.scale[i]);
    params.categorical.forEach((k,i)=>params.categories[i].forEach(cat=>x.push(values[k]===cat?1:0)));
    let score;
    if(params.kind==="ridge"){
      score=params.intercept+params.coefficients.reduce((acc,c,i)=>acc+c*x[i],0);
    }else{
      const xx=x.map(Math.fround);
      score=params.intercept;
      for(const tree of params.trees){
        let node=0;
        while(tree.left[node]!==-1){
          node=xx[tree.feature[node]]<=tree.threshold[node]?tree.left[node]:tree.right[node];
        }
        score+=params.learning_rate*tree.value[node];
      }
    }
    return Math.max(0,Math.min(20,score));
  }
  function parseCsv(text){
    const rows=[]; let row=[], field="", quoted=false, closed=false;
    text=text.replace(/^\uFEFF/,"");
    for(let i=0;i<text.length;i++){
      const ch=text[i];
      if(quoted){
        if(ch==='"'&&text[i+1]==='"'){field+='"';i++;}
        else if(ch==='"'){quoted=false;closed=true;}
        else field+=ch;
      }else if(ch===','||ch==='\n'||ch==='\r'){
        row.push(field);field="";closed=false;
        if(ch!==','){if(ch==='\r'&&text[i+1]==='\n')i++;if(row.length>1||row[0]!=="")rows.push(row);row=[];}
      }else if(ch==='"'&&field===""&&!closed){quoted=true;}
      else if(closed||ch==='"'){throw new Error("Invalid CSV quoting.");}
      else field+=ch;
    }
    if(quoted)throw new Error("Unclosed quoted CSV field.");
    if(field!==""||row.length||closed){row.push(field);rows.push(row);}
    return rows;
  }
  async function localRequest(url,opts){
    const config=root.GRADE_SCOPE_CONFIG;
    if(url==="/api/config")return config;
    if(url==="/api/predict"){
      const {mode,inputs}=JSON.parse(opts.body);
      const clean=validateBrowser(inputs,mode), m=config.metrics.modes[mode];
      return {mode, predicted_grade:Number(infer(clean,mode).toFixed(2)),scale:20,test_mae:m.test.mae,model:m.model};
    }
    if(url==="/api/batch"){
      const mode=opts.body.get("mode"),file=opts.body.get("file");
      if(!config.modes[mode])throw new Error("Choose a prediction mode.");
      if(!file||!file.name.toLowerCase().endsWith(".csv"))throw new Error("Upload a CSV file.");
      if(file.size>512*1024)throw new Error("File is too large. Limit: 512 KB.");
      const rows=parseCsv(await file.text()), header=rows.shift(), cols=Object.keys(config.modes[mode].fields);
      if(!header||new Set(header).size!==header.length)throw new Error("CSV must contain a unique header row.");
      const missing=cols.filter(c=>!header.includes(c));
      if(missing.length)throw new Error("Missing CSV columns: "+missing.join(", "));
      if(rows.length>500||!rows.length)throw new Error(rows.length?"Upload at most 500 data rows.":"CSV contains no student rows.");
      const results=rows.map((r,i)=>{
        if(r.length!==header.length)throw new Error("Row "+(i+2)+" has the wrong number of columns.");
        try{const clean=validateBrowser(Object.fromEntries(header.map((k,j)=>[k,r[j]])),mode,true);return {...clean,predicted_grade:Number(infer(clean,mode).toFixed(2))};}
        catch(e){throw new Error("Row "+(i+2)+": "+e.message);}
      });
      return {mode,columns:cols,rows:results,count:results.length,test_mae:config.metrics.modes[mode].test.mae};
    }
    throw new Error("Unknown local request.");
  }
  root.GradeScopeBrowser={infer,validateBrowser,parseCsv,localRequest};
})(globalThis);
