"use strict";
const $ = id => document.getElementById(id);
let config, modes = {predict: "grades", batch: "grades", analytics: "grades"};
let lastPrediction = null, batchResult = null;
const pageNames = {predict:"Predict grades", batch:"Batch predictions", analytics:"Model analytics", data:"Dataset"};
const modeDescriptions = {
  early: "Uses study-related information without previous grades. On held-out data this model performed worse than a simple median baseline. Treat it as exploratory only.",
  grades: "Use this mode when first and second period grades are available. Both assessment grades must be on the original 0–20 scale."
};

function elem(tag,text,cls) {
  const e=document.createElement(tag); if(text!==undefined)e.textContent=text; if(cls)e.className=cls; return e;
}
function stats(container, items) {
  $(container).replaceChildren(...items.map(([label,value,note])=>{
    const card=elem("div",undefined,"stat"); card.append(elem("span",label,"stat-label"),elem("span",value,"stat-value"),elem("span",note,"stat-note")); return card;
  }));
}
function openPage(page) {
  if (!Object.hasOwn(pageNames,page)) page="predict";
  document.querySelectorAll(".page").forEach(s=>s.hidden=s.id!=="page-"+page);
  document.querySelectorAll(".nav-button").forEach(b=>{const active=b.dataset.page===page;b.classList.toggle("active",active); if(active)b.setAttribute("aria-current","page");else b.removeAttribute("aria-current");});
  $("breadcrumb").textContent=pageNames[page];
  if (config) {
    if(page==="analytics") drawAnalytics();
    if(page==="data") drawDistribution();
  }
}
function selectMode(section,mode) {
  modes[section]=mode;
  document.querySelectorAll("#"+section+"-modes button").forEach(b=>{b.classList.toggle("selected", b.dataset.mode===mode);b.setAttribute("aria-pressed",String(b.dataset.mode===mode));});
  if(section==="predict") { renderFields();clearPrediction(); }
  if(section==="batch") {
    $("sample-link").href="/api/sample/"+mode; $("batch-results").hidden=true; $("batch-error").hidden=true;
    $("batch-file").value=""; $("file-label").textContent="Choose a CSV file"; batchResult=null;
  }
  if(section==="analytics") drawAnalytics();
}
function renderFields(){
  const mode=modes.predict, fieldContainer=$("input-fields");
  fieldContainer.replaceChildren();
  $("mode-note").textContent=modeDescriptions[mode];
  Object.entries(config.modes[mode].fields).forEach(([name,spec])=>{
    let input, wrap=elem("div",undefined,"field"), label=elem("label",spec.label+(spec.min!==undefined?" (0–20)":""));
    label.htmlFor="field-"+name;
    if(spec.allowed) {
      input=elem("select");
      spec.allowed.forEach(v=>{const option=elem("option",spec.options?.[String(v)] || (v==="yes"?"Yes":v==="no"?"No":String(v)));option.value=v;input.append(option);});
    }else{
      input=elem("input");input.type="number";input.min=spec.min;input.max=spec.max;input.step=1;input.inputMode="numeric";
    }
    input.id="field-"+name;input.name=name;input.required=true;input.value=spec.default;
    wrap.append(label,input);fieldContainer.append(wrap);
  });
  const m=config.metrics.modes[mode], d=config.metrics.dataset;
  stats("summary-stats",[["Dataset records",String(d.records),"Real mathematics course data"],["Test MAE",m.test.mae.toFixed(2)+" pts","Average absolute prediction error"],["Held-out R²",m.test.r2.toFixed(3),"79 test records"]]);
}
function clearPrediction() {
  $("empty-result").hidden=false;$("prediction-result").hidden=true;$("result-label").textContent="Ready";$("predict-error").hidden=true;lastPrediction=null;
}
function readInputs() {
  return Object.fromEntries(Object.entries(config.modes[modes.predict].fields).map(([name,spec])=>[name,spec.type==="int"?Number($("field-"+name).value):$("field-"+name).value]));
}
async function jsonFetch(url, opts) {
  const response=await fetch(url,opts);const data=await response.json();
  if(!response.ok)throw new Error(data.error||"The service could not complete your request.");return data;
}
function errorTo(id,e){$(id).textContent=e.message||"Unexpected error.";$(id).hidden=false;}
function downloadCSV(name,rows,columns){
  const escape=v=>'"'+String(v??"").replaceAll('"','""')+'"';
  const csv=[columns.map(escape).join(","),...rows.map(row=>columns.map(k=>escape(row[k])).join(","))].join("\r\n");
  const url=URL.createObjectURL(new Blob([csv],{type:"text/csv;charset=utf-8"}));
  const link=elem("a");link.href=url;link.download=name;document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function displayResult(data,inputs){
  lastPrediction={...inputs,predicted_grade:data.predicted_grade};
  $("empty-result").hidden=true;$("prediction-result").hidden=false;$("result-label").textContent="Estimated";
  $("predicted-grade").textContent=data.predicted_grade.toFixed(2);
  $("score-fill").style.width=(data.predicted_grade/20*100)+"%";
  $("score-fill").parentElement.setAttribute("aria-valuenow",data.predicted_grade);
  $("result-model").textContent=data.model;$("result-error").textContent=data.test_mae.toFixed(2)+" / 20";
}
function renderBatch(data) {
  batchResult=data; $("batch-results").hidden=false;
  $("batch-summary").textContent=data.count+" records evaluated · test MAE "+data.test_mae.toFixed(2)+" points. "+(data.mode==="early"?"Exploratory model: worse than baseline on held-out data.":"");
  const columns=[...data.columns,"predicted_grade"];const table=$("batch-table"), head=elem("thead"), tr=elem("tr");
  columns.forEach(c=>tr.append(elem("th",c==="predicted_grade"?"Estimated / 20":c)));head.append(tr);
  const body=elem("tbody");
  data.rows.forEach(row=>{const tr=elem("tr");columns.forEach(c=>tr.append(elem("td",c==="predicted_grade"?row[c].toFixed(2):String(row[c]))));body.append(tr);});
  table.replaceChildren(head,body);
}
function prepareCanvas(id) {
  const canvas=$(id), width=canvas.clientWidth, height=canvas.clientHeight;if(!width||!height)return null;
  const ratio=window.devicePixelRatio||1;canvas.width=width*ratio;canvas.height=height*ratio;
  const ctx=canvas.getContext("2d");ctx.scale(ratio,ratio);ctx.font="11px sans-serif";ctx.fillStyle="#637485";
  return {ctx,width,height};
}
function scatterChart(points){
  const c=prepareCanvas("scatter-chart");if(!c)return;const {ctx,width,height}=c;
  const l=43,r=14,t=10,b=42,pw=width-l-r,ph=height-t-b,x=v=>l+pw*v/20,y=v=>t+ph*(20-v)/20;
  ctx.strokeStyle="#e4e9ec";ctx.lineWidth=1;
  for(let i=0;i<=20;i+=5){ctx.beginPath();ctx.moveTo(x(i),t);ctx.lineTo(x(i),y(0));ctx.moveTo(l,y(i));ctx.lineTo(x(20),y(i));ctx.stroke();ctx.textAlign="center";ctx.fillText(i,x(i),y(0)+15);ctx.textAlign="right";ctx.fillText(i,l-8,y(i)+4);}
  ctx.setLineDash([5,5]);ctx.strokeStyle="#94a3a8";ctx.beginPath();ctx.moveTo(x(0),y(0));ctx.lineTo(x(20),y(20));ctx.stroke();ctx.setLineDash([]);
  points.forEach(p=>{ctx.fillStyle="rgba(0,124,113,0.53)";ctx.beginPath();ctx.arc(x(p.actual),y(p.predicted),3.6,0,Math.PI*2);ctx.fill();});
  ctx.fillStyle="#637485";ctx.textAlign="center";ctx.fillText("Actual grade / 20",l+pw/2,height-4);ctx.save();ctx.translate(12,t+ph/2);ctx.rotate(-Math.PI/2);ctx.fillText("Predicted grade / 20",0,0);ctx.restore();
}
function drawAnalytics(){
  const m=config.metrics.modes[modes.analytics];
  stats("analytics-stats",[["Test MAE",m.test.mae.toFixed(3),"Points, lower is better"],["Test RMSE",m.test.rmse.toFixed(3),"Points, penalizes large errors"],["Within 2 points",m.test.within_2.toFixed(1)+"%","Of held-out records"]]);
  const max=Math.max(...m.comparison.map(v=>v.cv_mae))*1.15;
  $("model-bars").replaceChildren(...m.comparison.map((v,i)=>{
    const row=elem("div",undefined,"bar-row"),lab=elem("div",undefined,"bar-label"),name=elem("span",v.model);if(i===0)name.append(elem("span","SELECTED","winner"));lab.append(name,elem("span",v.cv_mae.toFixed(3)+" pts"));
    const bg=elem("div",undefined,"bar-bg"),fill=elem("div",undefined,"bar-fill"+(i===0?" winner":""));fill.style.width=(v.cv_mae/max*100)+"%";bg.append(fill);row.append(lab,bg);return row;
  }));
  $("baseline-note").textContent="Median baseline test MAE: "+m.baseline.mae.toFixed(3)+" points. Selected model: "+m.test.mae.toFixed(3)+" points."+(m.test.mae>m.baseline.mae?" The selected model did not beat the baseline.":" The selected model outperformed the baseline.");
  scatterChart(m.scatter);
}
function drawDistribution(){
  const c=prepareCanvas("distribution-chart");if(!c)return;const {ctx,width,height}=c;
  const values=config.metrics.dataset.grade_distribution,l=35,r=10,t=10,b=42,pw=width-l-r,ph=height-t-b,max=Math.ceil(Math.max(...values.map(v=>v.count))/10)*10,step=pw/21;
  ctx.strokeStyle="#e5ebed";ctx.fillStyle="#637485";
  for(let i=0;i<=max;i+=10){const y=t+ph*(1-i/max);ctx.beginPath();ctx.moveTo(l,y);ctx.lineTo(width-r,y);ctx.stroke();ctx.textAlign="right";ctx.fillText(i,l-6,y+4);}
  values.forEach((v,i)=>{const h=ph*v.count/max;ctx.fillStyle=i===0?"#90b9ba":"#179f8c";ctx.fillRect(l+i*step+step*.12,t+ph-h,step*.76,h);ctx.fillStyle="#637485";ctx.textAlign="center";if(width>500||i%2===0)ctx.fillText(v.grade,l+i*step+step*.5,t+ph+15);});
  ctx.textAlign="center";ctx.fillText("Final mathematics grade / 20",l+pw/2,height-6);
}
function renderDataset(){
  const d=config.metrics.dataset;stats("data-stats",[["Records",String(d.records),"Mathematics course"],["Training",String(d.train),"80% of the dataset"],["Holdout",String(d.test),"20% never used for model selection"]]);
  const tbody=$("feature-table");
  Object.entries(config.modes.grades.fields).forEach(([key,v])=>{const tr=elem("tr");tr.append(elem("td",key),elem("td",v.label),elem("td",key==="G1"||key==="G2"?"Grade-informed mode":"Both modes"));tbody.append(tr);});
  const tr=elem("tr");tr.append(elem("td","G3"),elem("td","Final math grade (0–20)"),elem("td","Prediction target only"));tbody.append(tr);
}
async function init(){
  for(const btn of document.querySelectorAll(".nav-button"))btn.addEventListener("click",()=>{location.hash=btn.dataset.page;openPage(btn.dataset.page);});
  window.addEventListener("hashchange",()=>openPage(location.hash.slice(1)));
  openPage(location.hash.slice(1));
  $("predict-btn").disabled=true;$("batch-btn").disabled=true;
  try{
    config=await jsonFetch("/api/config");
    $("connection").textContent="ML models ready";$("predict-btn").disabled=false;$("batch-btn").disabled=false;
    Object.keys(modes).forEach(section=>{document.querySelectorAll("#"+section+"-modes button").forEach(btn=>btn.addEventListener("click",()=>selectMode(section,btn.dataset.mode)));selectMode(section,modes[section]);});
    renderDataset();openPage(location.hash.slice(1));
  }catch(e){$("connection").textContent="Model connection failed";errorTo("predict-error",e);return;}
  $("reset-btn").addEventListener("click",()=>{renderFields();clearPrediction();});
  $("predict-form").addEventListener("input",()=>{if(lastPrediction)clearPrediction();});
  $("predict-form").addEventListener("submit",async e=>{
    e.preventDefault();$("predict-error").hidden=true;$("predict-btn").disabled=true;$("predict-btn").textContent="Predicting…";
    const mode=modes.predict,inputs=readInputs();
    try{const data=await jsonFetch("/api/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({mode,inputs})});if(mode===modes.predict&&JSON.stringify(inputs)===JSON.stringify(readInputs()))displayResult(data,inputs);}
    catch(e){errorTo("predict-error",e);}finally{$("predict-btn").disabled=false;$("predict-btn").textContent="Predict final grade →";}
  });
  $("download-result").addEventListener("click",()=>{if(lastPrediction)downloadCSV("student_prediction.csv",[lastPrediction],Object.keys(lastPrediction));});
  $("batch-file").addEventListener("change",()=>{$("file-label").textContent=$("batch-file").files[0]?.name||"Choose a CSV file";$("batch-results").hidden=true;batchResult=null;});
  $("batch-form").addEventListener("submit",async e=>{
    e.preventDefault();$("batch-error").hidden=true;$("batch-btn").disabled=true;$("batch-btn").textContent="Scoring…";
    const file=$("batch-file").files[0],mode=modes.batch;
    const data=new FormData();data.append("mode",mode);data.append("file",file);
    try{const result=await jsonFetch("/api/batch",{method:"POST",body:data});if(mode===modes.batch&&file===$("batch-file").files[0])renderBatch(result);}
    catch(e){errorTo("batch-error",e);}finally{$("batch-btn").disabled=false;$("batch-btn").textContent="Run batch prediction →";}
  });
  $("download-batch").addEventListener("click",()=>{if(batchResult)downloadCSV("batch_predictions.csv",batchResult.rows,[...batchResult.columns,"predicted_grade"]);});
  let resize;window.addEventListener("resize",()=>{clearTimeout(resize);resize=setTimeout(()=>{if(!$("page-analytics").hidden)drawAnalytics();if(!$("page-data").hidden)drawDistribution();},150);});
}
init();
