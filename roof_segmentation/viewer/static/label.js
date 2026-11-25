"use strict";
const $ = id => document.getElementById(id);
const clone = value => JSON.parse(JSON.stringify(value));
const svgNS = "http://www.w3.org/2000/svg";
const token = new URLSearchParams(location.hash.slice(1)).get("token") || sessionStorage.getItem("roof-viewer-token") || "";
if (token) sessionStorage.setItem("roof-viewer-token",token);
const editor = {frame:null,polygons:[],reviewed:false,revision:null,selected:null,vertex:null,tool:"assist",draft:[],
  points:[],labels:[],candidates:[],candidate:0,history:[],dirty:false,request:0,drag:null,recipe:null,busy:false,blocking:false,proposalBusy:false,pendingProposal:false,selectedPrompt:null,proposalController:null,lastGoodTrial:null,brushDraft:null,referenceRequest:0,outputRequest:0};
async function api(path,body,options={}) {
  const response = await fetch(path,{method:body===undefined?"GET":"POST",headers:{"X-Viewer-Token":token,"Content-Type":"application/json"},body:body===undefined?undefined:JSON.stringify(body),...options});
  const result=await response.json();
  if(!response.ok) throw Error(result.error||`HTTP ${response.status}`);
  return result;
}
function notice(text,error=false) { const node=$(error?"error":"notice");node.textContent=text;node.hidden=!text; }
function updateBusy() {
  editor.busy=editor.blocking||editor.proposalBusy;
  $("busy").hidden=!editor.busy;
  $("busyText").textContent=editor.blocking?editor.busyText:"Finding roof outline… You can add or delete clicks while this runs.";
  $("save").disabled=editor.busy||!editor.frame;$("saved").disabled=editor.blocking;$("resetPrompts").disabled=editor.blocking;
  $("accept").disabled=editor.busy||!editor.candidates.length;$("restoreTrial").disabled=editor.blocking||!editor.lastGoodTrial;$("saveCompleted").disabled=editor.blocking||!editor.frame||!editor.polygons.length;$("exportCompleted").disabled=!editor.frame||!editor.polygons.length;
}
function setBusy(value,text="Working…") { editor.blocking=value;editor.busyText=text;updateBusy();if(!value&&editor.pendingProposal&&!editor.proposalBusy)setTimeout(runProposal,0); }
function dirty(value=true) { editor.dirty=value; if(value && $("outputMode").value!=="polygons") { $("outputRoof").hidden=true;$("outputIgnored").hidden=true;$("outputStatus").textContent="Annotations changed; refresh the output preview.";editor.outputRequest++; }$("saveStatus").textContent=value?"Unsaved changes":editor.frame?"Saved / no changes":"No patch open";$("saveStatus").classList.toggle("dirty",value); }
function snapshot() { editor.history.push({polygons:clone(editor.polygons),reviewed:editor.reviewed});if(editor.history.length>50)editor.history.shift();$("undo").disabled=false; }
function shapePath(polygon) { return [polygon.points,...(polygon.holes||[])].map(ring=>ring.map((p,i)=>`${i?"L":"M"}${p[0]} ${p[1]}`).join(" ")+" Z").join(" "); }
function annotationShape(polygon,selected=false) {
  if(polygon.type!=="brush")return node("path",{d:shapePath(polygon),class:`annotation ${polygon.label}${selected?" selected":""}`,"fill-rule":"evenodd","data-polygon":polygon.id});
  const path=polygon.points.map((p,i)=>`${i?"L":"M"}${p[0]} ${p[1]}`).join(" ")+(polygon.points.length===1?" l0.01 0":"");
  return node("path",{d:path,class:`brush-stroke${selected?" selected":""}`,"stroke-width":polygon.radius*2+1,"data-polygon":polygon.id||""});
}
function node(name,attrs) { const element=document.createElementNS(svgNS,name);for(const [key,value]of Object.entries(attrs))element.setAttribute(key,value);return element; }
function render() {
  const canvas=$("canvas");canvas.replaceChildren();
  const scale=editor.frame?$("scene").clientWidth/editor.frame.frame.width:1;
  for(const polygon of editor.polygons) {
    canvas.append(annotationShape(polygon,editor.selected===polygon.id));
  }
  for(const polygon of editor.candidates[editor.candidate]?.polygons||[])canvas.append(node("path",{d:shapePath(polygon),class:"proposal-shape","fill-rule":"evenodd"}));
  if(editor.brushDraft)canvas.append(annotationShape(editor.brushDraft));
  const selected=editor.polygons.find(p=>p.id===editor.selected);
  if(selected&&editor.tool==="edit") for(const [ringIndex,ring]of [selected.points,...(selected.holes||[])].entries())ring.forEach(([cx,cy],index)=>canvas.append(node("circle",{cx,cy,r:5/scale,class:`vertex${editor.vertex?.ring===ringIndex&&editor.vertex?.index===index?" active":""}`,"data-ring":ringIndex,"data-index":index})));
  if(editor.draft.length)canvas.append(node("polyline",{points:editor.draft.map(p=>p.join(",")).join(" "),class:"draft-line"}));
  editor.draft.forEach(([cx,cy])=>canvas.append(node("circle",{cx,cy,r:4/scale,class:"vertex"})));
  editor.points.forEach(([cx,cy],i)=>canvas.append(node("circle",{cx,cy,r:5/scale,class:`prompt${editor.selectedPrompt===i?" active":""}`,"data-prompt":i,fill:editor.labels[i]?"#22c55e":"#f43f5e"})));
  renderPromptList();
  renderReferencePolygons();updateBusy();
  $("polygonCount").textContent=String(editor.polygons.length);$("finish").disabled=editor.draft.length<3;$("delete").disabled=!selected;$("removeVertex").disabled=!selected||!editor.vertex;
  const list=$("polygonList");list.replaceChildren();
  editor.polygons.forEach((polygon,index)=>{const button=document.createElement("button");button.className="polygon-row"+(editor.selected===polygon.id?" active":"");const key=document.createElement("i");key.className=`key ${polygon.label}`;const text=document.createElement("span");text.textContent=`${index+1}. ${polygon.label}${polygon.type==="brush"?" brush":""}`;const detail=document.createElement("small");detail.textContent=`${polygon.points.length} vertices`;button.append(key,text,detail);button.addEventListener("click",()=>{editor.selected=polygon.id;editor.vertex=null;setTool("edit");});list.append(button);});
}
function setTool(tool) {
  editor.tool=tool;editor.draft=[];editor.brushDraft=null;editor.vertex=null;
  document.querySelectorAll("[data-tool]").forEach(button=>button.classList.toggle("active",button.dataset.tool===tool));
  const hints={brush:"Paint over small roof holes. Each stroke is reviewed roof; Undo or Delete removes it.",assist:"Click to include roof; right-click or Shift+click to exclude. Accept the proposal when correct.",edit:"Select a polygon and drag its vertices. Double-click an edge to insert a vertex.",roof:"Click roof vertices. Double-click or Enter to finish.",background:"Outline reviewed background. Unmarked areas stay ignored.",ignore:"Outline an uncertain region to exclude from supervision.",pan:"Drag to pan the image."};
  $("toolHint").textContent=hints[tool];$("scene").classList.toggle("pan",tool==="pan");render();
}
function coordinate(event) {const rect=$("canvas").getBoundingClientRect();const f=editor.frame.frame;return [Math.max(0,Math.min(f.width-1,(event.clientX-rect.left)*f.width/rect.width)),Math.max(0,Math.min(f.height-1,(event.clientY-rect.top)*f.height/rect.height))];}
const MAX_PROMPTS=64;
function clearCandidates() {
  editor.candidates=[];editor.candidate=0;$("candidate").replaceChildren();$("candidate").disabled=true;
  $("candidateCount").textContent="None";$("accept").disabled=true;$("discard").disabled=true;
}
function clearPrompts() {
  editor.request++;editor.pendingProposal=false;editor.proposalController?.abort();
  editor.points=[];editor.labels=[];editor.selectedPrompt=null;editor.lastGoodTrial=null;clearCandidates();
  $("proposalNote").textContent="Proposals are not saved until you accept them.";render();
}
function renderPromptList() {
  $("promptCount").textContent=`${editor.points.length} / ${MAX_PROMPTS}`;
  $("removePrompt").disabled=editor.selectedPrompt===null;
  $("undoPrompt").disabled=!editor.points.length;
  $("retryProposal").disabled=!editor.labels.includes(1)||editor.blocking;
  const list=$("promptList");list.replaceChildren();
  editor.points.forEach((point,index)=>{
    const button=document.createElement("button");button.className="prompt-row"+(editor.selectedPrompt===index?" selected":"");
    button.textContent=`${index+1}. ${editor.labels[index]?"Include":"Exclude"} · ${point.map(v=>v.toFixed(0)).join(", ")}`;
    button.addEventListener("click",()=>{editor.selectedPrompt=index;render();});list.append(button);
  });
}
function addPrompt(point,label) {
  const nearby=editor.points.findIndex(p=>Math.hypot(p[0]-point[0],p[1]-point[1])<1);
  if(nearby>=0) {editor.selectedPrompt=nearby;if(editor.labels[nearby]===label){render();return;}editor.labels[nearby]=label;}
  else {
    if(editor.points.length>=MAX_PROMPTS){notice("64-click limit reached. Delete a click, accept this roof, or choose New roof / clear clicks.",true);return;}
    editor.points.push(point);editor.labels.push(label);editor.selectedPrompt=editor.points.length-1;
  }
  propose();
}
function removePrompt(index=editor.selectedPrompt) {
  if(index===null||index<0||index>=editor.points.length)return;
  editor.points.splice(index,1);editor.labels.splice(index,1);editor.selectedPrompt=null;propose();
}
function propose() {
  editor.request++;clearCandidates();editor.pendingProposal=true;render();
  if(!editor.proposalBusy)runProposal();
}
async function runProposal() {
  if(editor.proposalBusy||editor.blocking||!editor.frame)return;
  editor.pendingProposal=false;
  if(!editor.labels.includes(1)){notice("Add a foreground click inside the roof first.");updateBusy();return;}
  const request=editor.request,frameId=editor.frame.frame_id;
  const controller=new AbortController();editor.proposalController=controller;editor.proposalBusy=true;updateBusy();notice("",true);
  const timeout=setTimeout(()=>controller.abort(),180000);
  try {
    const result=await api("/api/labeling/propose",{frame_id:frameId,points:clone(editor.points),labels:editor.labels.slice(),backend:$("backend").value,tolerance:Number($("tolerance").value),radius:Number($("radius").value)},{signal:controller.signal});
    if(request!==editor.request||frameId!==editor.frame?.frame_id)return;
    editor.lastGoodTrial={candidates:clone(result.candidates),points:clone(editor.points),labels:editor.labels.slice(),candidate:0,notice:result.notice};editor.candidates=result.candidates;editor.candidate=0;$("candidate").replaceChildren();
    result.candidates.forEach((candidate,index)=>{const option=document.createElement("option");option.value=index;option.textContent=`Candidate ${index+1} · ${candidate.area_pixels} pixels${candidate.score===null?"":` · model score ${candidate.score.toFixed(2)}`}${candidate.unmatched_clicks?` · ${candidate.unmatched_clicks} unmatched clicks`:""}`;$("candidate").append(option);});
    $("candidate").disabled=false;$("candidateCount").textContent=String(result.candidates.length);$("discard").disabled=false;$("proposalNote").textContent=result.notice;render();
  } catch(error) {
    if(request===editor.request&&frameId===editor.frame?.frame_id)notice(error.name==="AbortError"?"Segmentation timed out. Delete/refine clicks or use Retry segmentation.":error.message,true);
  } finally {
    clearTimeout(timeout);editor.proposalController=null;editor.proposalBusy=false;updateBusy();
    if(editor.pendingProposal&&editor.frame)setTimeout(runProposal,0);
  }
}
function accept() {
  const candidate=editor.candidates[editor.candidate];if(!candidate)return;
  snapshot();for(const polygon of candidate.polygons)editor.polygons.push({...clone(polygon),id:crypto.randomUUID(),label:"roof",origin:$("backend").value});
  editor.selected=editor.polygons[editor.polygons.length-1]?.id;clearPrompts();dirty();setTool("assist");notice("Roof kept. Start an independent click trial, or Save completed roofs to checkpoint your progress.");
}
function finish() {
  if(editor.draft.length<3)return;
  snapshot();const polygon={id:crypto.randomUUID(),label:editor.tool,points:clone(editor.draft),holes:[],origin:"manual"};editor.polygons.push(polygon);editor.selected=polygon.id;editor.draft=[];dirty();setTool("edit");
}
function finishBrush() {
  if(!editor.brushDraft)return;snapshot();
  const stroke={...clone(editor.brushDraft),id:crypto.randomUUID(),origin:"brush",holes:[]};editor.polygons.push(stroke);editor.selected=stroke.id;editor.brushDraft=null;dirty();render();
}
function undo() {const prior=editor.history.pop();if(!prior)return;editor.polygons=prior.polygons;editor.reviewed=prior.reviewed;$("reviewed").checked=prior.reviewed;editor.selected=null;editor.vertex=null;$("undo").disabled=!editor.history.length;dirty();render();}
function restoreTrial() {
  if(!editor.lastGoodTrial)return;const trial=clone(editor.lastGoodTrial);clearPrompts();editor.lastGoodTrial=trial;
  editor.points=trial.points;editor.labels=trial.labels;editor.candidates=trial.candidates;editor.candidate=trial.candidate;
  $("candidate").replaceChildren();trial.candidates.forEach((candidate,index)=>{const option=document.createElement("option");option.value=index;option.textContent=`Candidate ${index+1} · ${candidate.area_pixels} pixels`;$("candidate").append(option);});
  $("candidate").value=String(editor.candidate);$("candidate").disabled=false;$("candidateCount").textContent=String(trial.candidates.length);$("discard").disabled=false;$("proposalNote").textContent=trial.notice;notice("Restored the last successful trial. Review its outline, then Keep roof & new trial.");notice("",true);render();
}
function removeSelected() {if(!editor.selected)return;snapshot();editor.polygons=editor.polygons.filter(p=>p.id!==editor.selected);editor.selected=null;editor.vertex=null;dirty();render();}
function resize() {if(!editor.frame)return;const f=editor.frame.frame;const zoom=$("zoom").value;const factor=zoom==="fit"?Math.min(1,($("viewport").clientWidth-2)/f.width,($("viewport").clientHeight-2)/f.height):Number(zoom);$("scene").style.width=`${f.width*factor}px`;$("scene").style.height=`${f.height*factor}px`;$("referenceScene").style.width=`${f.width*factor}px`;$("referenceScene").style.height=`${f.height*factor}px`;render();}
function download(name,value) {const url=URL.createObjectURL(new Blob([JSON.stringify(value,null,2)+"\n"],{type:"application/json"}));const link=document.createElement("a");link.href=url;link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
function draft() {if(!editor.frame)throw Error("Open a labeling patch first");return {format:"roof-manual-v1",frame_id:editor.frame.frame_id,frame:editor.frame.frame,base_revision:editor.revision,polygons:clone(editor.polygons),fully_reviewed:editor.reviewed,trial:{points:clone(editor.points),labels:editor.labels.slice(),backend:$("backend").value}};}
async function save(completedOnly=false) {
  if(!editor.frame||editor.blocking||(!completedOnly&&editor.proposalBusy))return;if(!completedOnly&&editor.draft.length){notice("Finish or cancel the polygon being drawn before saving.",true);return;}
  if(!completedOnly&&(editor.candidates.length||editor.points.length)){notice("Keep or clear the current trial before saving, or use Save completed roofs.",true);return;}
  setBusy(true,"Saving manual polygons and training masks…");notice("",true);
  const submitted=draft();if(completedOnly)submitted.fully_reviewed=false;
  try {const result=await api("/api/labeling/save",submitted);editor.revision=result.annotations.revision;editor.recipe=result.recipe;
    if(JSON.stringify(editor.polygons)===JSON.stringify(submitted.polygons)&&editor.reviewed===submitted.fully_reviewed&&!editor.points.length&&!editor.draft.length)dirty(false);
    $("recipeHint").textContent=`Training catalog: ${result.catalog}. Mask preference: ${result.mask_source}.`;
    notice(`${completedOnly?"Completed roofs saved; the active trial is not committed. ":""}Saved ${result.valid_pixels.toLocaleString()} reviewed pixels. ${result.valid_pixels?"Unreviewed pixels remain ignored.":"This draft has no usable supervision yet; mark roof/background regions or review the full patch."}`);await refreshSaved();if($("outputMode").value!=="polygons")refreshOutput();
  }catch(error){notice(error.message,true);}finally{setBusy(false);}
}
async function refreshSaved() {const state=await api("/api/labeling/state");$("storagePath").textContent=`Manual annotation directory: ${state.directory}`;$("saved").replaceChildren();const blank=document.createElement("option");blank.value="";blank.textContent="Select a saved annotation…";$("saved").append(blank);for(const saved of state.saved){const option=document.createElement("option");option.value=saved.frame_id;option.textContent=`${saved.source} · ${saved.title}`;$("saved").append(option);}return state;}
async function openFrame(identifier) {
  if(editor.dirty&&!confirm("Leave this patch without saving? Export a draft first if needed."))return;
  setBusy(true,"Loading original image and saved polygons…");notice("",true);clearPrompts();editor.outputRequest++;editor.referenceRequest++;$("outputRoof").hidden=true;$("outputIgnored").hidden=true;
  try {const result=await api("/api/labeling/open",{frame_id:identifier});editor.frame=result;editor.polygons=clone(result.annotations.polygons);editor.reviewed=result.annotations.fully_reviewed;editor.revision=result.annotations.revision;editor.history=[];editor.selected=null;editor.vertex=null;editor.recipe=null;editor.draft=[];$("undo").disabled=true;$("reviewed").checked=editor.reviewed;
    $("image").src=result.image;$("canvas").setAttribute("viewBox",`0 0 ${result.frame.width} ${result.frame.height}`);$("referenceCanvas").setAttribute("viewBox",`0 0 ${result.frame.width} ${result.frame.height}`);$("labelSourceTitle").textContent=result.frame.input_source;$("scene").style.display="block";$("empty").hidden=true;$("patchTitle").textContent=result.frame.title;$("patchDetails").textContent=`${result.frame.width} × ${result.frame.height} original pixels · split ${result.frame.split} · ${result.frame.bounds?"LV95 "+result.frame.bounds.map(v=>Number(v).toFixed(1)).join(" / "):"Unlocated catalog image"}`;$("sourceBadge").textContent=result.frame.input_source;
    for(const option of $("backend").options)option.disabled=!result.segmenter[option.value];$("backend").value=result.segmenter.default==="manual"?"grabcut":result.segmenter.default;
    $("backendNote").textContent=result.segmenter.sam?"Segment Anything uses CPU and caches the current image embedding. All proposals need review.":result.segmenter.grabcut?"GrabCut is available. Add a SAM checkpoint for a learned click-segmentation assistant.":"No segmentation backend installed. Manual polygon drawing is available.";
    document.querySelector('[data-tool="assist"]').disabled=result.segmenter.default==="manual";setTool(result.segmenter.default==="manual"?"roof":"assist");dirty(false);resize();$("referenceSource").value=result.frame.input_source==="1946"?"2026":"1946";$("outputMode").value="polygons";refreshOutput();loadReference();const url=new URL(location.href);url.searchParams.set("frame",identifier);history.replaceState(null,"",url);
  }catch(error){notice(error.message,true);}finally{setBusy(false);}
}
$("canvas").addEventListener("pointerdown",event=>{
  if(!editor.frame||editor.blocking)return;
  if(editor.tool==="brush") {editor.brushDraft={type:"brush",label:"roof",points:[coordinate(event)],radius:Number($("brushSize").value)/2};$("canvas").setPointerCapture(event.pointerId);render();return;}
  if(editor.tool==="pan") {editor.drag={pan:true,x:event.clientX,y:event.clientY,left:$("viewport").scrollLeft,top:$("viewport").scrollTop};$("canvas").setPointerCapture(event.pointerId);return;}
  if(editor.tool!=="edit")return;
  const target=event.target;if(target.hasAttribute("data-ring")){snapshot();editor.vertex={ring:Number(target.dataset.ring),index:Number(target.dataset.index)};editor.drag={vertex:editor.vertex};$("canvas").setPointerCapture(event.pointerId);render();}
  else if(target.dataset.polygon){editor.selected=target.dataset.polygon;editor.vertex=null;render();}
});
$("canvas").addEventListener("pointermove",event=>{if(!editor.frame)return;const [x,y]=coordinate(event);$("coordinates").textContent=`Pixel x ${x.toFixed(1)} · y ${y.toFixed(1)}`;if(editor.brushDraft){const points=editor.brushDraft.points;if(Math.hypot(x-points[points.length-1][0],y-points[points.length-1][1])>=Math.max(.5,editor.brushDraft.radius/3)){points.push([x,y]);if(points.length>2048)editor.brushDraft.points=points.filter((p,i)=>i%2===0||i===points.length-1);render();}return;}if(!editor.drag)return;if(editor.drag.pan){$("viewport").scrollLeft=editor.drag.left-(event.clientX-editor.drag.x);$("viewport").scrollTop=editor.drag.top-(event.clientY-editor.drag.y);}else{const polygon=editor.polygons.find(p=>p.id===editor.selected);if(polygon){const rings=[polygon.points,...polygon.holes];rings[editor.drag.vertex.ring][editor.drag.vertex.index]=[x,y];dirty();render();}}});
$("canvas").addEventListener("pointerup",()=>{editor.drag=null;finishBrush();});$("canvas").addEventListener("pointercancel",()=>{editor.drag=null;editor.brushDraft=null;render();});
$("canvas").addEventListener("click",event=>{if(!editor.frame||editor.blocking)return;if(editor.tool==="assist"){if(event.target.hasAttribute("data-prompt")){const index=Number(event.target.dataset.prompt);if(event.altKey)removePrompt(index);else if(event.shiftKey)addPrompt(editor.points[index],0);else{editor.selectedPrompt=index;render();}return;}addPrompt(coordinate(event),event.shiftKey?0:1);}else if(["roof","background","ignore"].includes(editor.tool)&&event.detail===1){editor.draft.push(coordinate(event));render();}});
$("canvas").addEventListener("contextmenu",event=>{event.preventDefault();if(editor.frame&&!editor.blocking&&editor.tool==="assist"){addPrompt(coordinate(event),0);}});
$("canvas").addEventListener("dblclick",event=>{event.preventDefault();if(!editor.frame||editor.blocking)return;if(["roof","background","ignore"].includes(editor.tool)){finish();return;}if(editor.tool==="edit"&&editor.selected){const polygon=editor.polygons.find(p=>p.id===editor.selected),p=coordinate(event);let best={distance:Infinity};for(const [ringIndex,ring]of [polygon.points,...polygon.holes].entries())ring.forEach((a,index)=>{const b=ring[(index+1)%ring.length],dx=b[0]-a[0],dy=b[1]-a[1],t=Math.max(0,Math.min(1,((p[0]-a[0])*dx+(p[1]-a[1])*dy)/(dx*dx+dy*dy||1))),distance=Math.hypot(p[0]-a[0]-t*dx,p[1]-a[1]-t*dy);if(distance<best.distance)best={distance,ring:ringIndex,index:index+1};});if(best.distance<20){snapshot();[polygon.points,...polygon.holes][best.ring].splice(best.index,0,p);editor.vertex={ring:best.ring,index:best.index};dirty();render();}}});
document.querySelectorAll("[data-tool]").forEach(button=>button.addEventListener("click",()=>setTool(button.dataset.tool)));
$("finish").addEventListener("click",finish);$("accept").addEventListener("click",accept);$("discard").addEventListener("click",()=>{clearPrompts();setBusy(false);});$("resetPrompts").addEventListener("click",()=>{clearPrompts();setBusy(false);setTool("assist");});
$("candidate").addEventListener("change",()=>{editor.candidate=Number($("candidate").value);if(editor.lastGoodTrial)editor.lastGoodTrial.candidate=editor.candidate;render();});
for(const id of ["backend","tolerance","radius"])$(id).addEventListener("change",()=>{if(editor.points.length)propose();});
$("undo").addEventListener("click",undo);$("delete").addEventListener("click",removeSelected);$("save").addEventListener("click",()=>save());
$("removeVertex").addEventListener("click",()=>{const polygon=editor.polygons.find(p=>p.id===editor.selected);if(!polygon||!editor.vertex)return;const ring=[polygon.points,...polygon.holes][editor.vertex.ring];if(ring.length<=(polygon.type==="brush"?1:3)){notice("Delete the annotation to remove its last required vertices.",true);return;}snapshot();ring.splice(editor.vertex.index,1);editor.vertex=null;dirty();render();});
$("reviewed").addEventListener("change",()=>{snapshot();editor.reviewed=$("reviewed").checked;dirty();});
$("zoom").addEventListener("change",resize);window.addEventListener("resize",resize);$("showFill").addEventListener("change",()=>["scene","referenceScene"].forEach(id=>$(id).classList.toggle("no-fill",!$("showFill").checked)));
$("saved").addEventListener("change",()=>{if($("saved").value)openFrame($("saved").value);});
$("exportDraft").addEventListener("click",()=>{try{download("roof-annotation-draft.json",draft());}catch(error){notice(error.message,true);}});
$("exportCatalog").addEventListener("click",async()=>{try{if(editor.dirty)throw Error("Save your changes first, or export a draft.");download("manual-roof-catalog.json",await api("/api/labeling/catalog"));}catch(error){notice(error.message,true);}});
$("exportRecipe").addEventListener("click",()=>{if(!editor.frame||!editor.revision){notice("Save an annotation first.",true);return;}download("manual-roof-recipe.json",editor.recipe||{catalog:$("storagePath").textContent.replace("Manual annotation directory: ","")+"/catalog.json",task:"segmentation",input_source:editor.frame.frame.input_source,mask_sources:["manual_"+editor.frame.frame.input_source],pairing:"paired",size:256,encoding:"binary"});});
$("importDraft").addEventListener("change",async event=>{try{const file=event.target.files[0];if(!file)return;if(file.size>256*1024)throw Error("Draft must fit in 256 KiB");const value=JSON.parse(await file.text());if(value.format!=="roof-manual-v1"||value.frame_id!==editor.frame?.frame_id||!Array.isArray(value.polygons))throw Error("Open the same image frame before importing this draft");snapshot();editor.polygons=clone(value.polygons);editor.reviewed=!!value.fully_reviewed;$("reviewed").checked=editor.reviewed;editor.selected=null;clearPrompts();if(value.trial&&Array.isArray(value.trial.points)&&Array.isArray(value.trial.labels)&&value.trial.points.length===value.trial.labels.length&&value.trial.points.length<=MAX_PROMPTS){editor.points=clone(value.trial.points);editor.labels=value.trial.labels.slice();}dirty();render();notice("Draft imported; review it before saving.");}catch(error){notice(error.message,true);}event.target.value="";});
window.addEventListener("beforeunload",event=>{if(editor.dirty||editor.draft.length||editor.candidates.length||editor.points.length){event.preventDefault();event.returnValue="";}});
document.addEventListener("keydown",event=>{if(editor.blocking)return;if(["INPUT","SELECT","TEXTAREA"].includes(document.activeElement?.tagName))return;if((event.ctrlKey||event.metaKey)&&event.key.toLowerCase()==="s"){event.preventDefault();save();}else if((event.ctrlKey||event.metaKey)&&event.key.toLowerCase()==="z"){event.preventDefault();if(editor.tool==="assist"&&editor.points.length)removePrompt(editor.points.length-1);else undo();}else if(event.key==="Enter")finish();else if(event.key==="Escape"){editor.brushDraft=null;editor.draft=[];clearPrompts();setBusy(false);}else if(["Delete","Backspace"].includes(event.key)){event.preventDefault();if(editor.tool==="assist"&&editor.selectedPrompt!==null)removePrompt();else removeSelected();}});
function renderReferencePolygons() {
  const canvas=$("referenceCanvas");canvas.replaceChildren();canvas.hidden=$("outputMode").value!=="polygons";
  if(canvas.hidden)return;
  for(const polygon of editor.polygons)canvas.append(annotationShape(polygon));
  if(editor.brushDraft)canvas.append(annotationShape(editor.brushDraft));
  for(const polygon of editor.candidates[editor.candidate]?.polygons||[])canvas.append(node("path",{d:shapePath(polygon),class:"proposal-shape","fill-rule":"evenodd"}));
}
async function loadReference() {
  if(!editor.frame)return;
  const request=++editor.referenceRequest,frameId=editor.frame.frame_id,source=$("referenceSource").value;
  $("referenceImage").removeAttribute("src");$("referenceScene").style.display="none";$("referenceEmpty").hidden=false;$("referenceEmpty").textContent="Loading same-place reference…";$("referenceTitle").textContent=source;
  try {
    const result=await api("/api/labeling/reference",{frame_id:frameId,source});
    if(request!==editor.referenceRequest||frameId!==editor.frame?.frame_id)return;
    $("referenceImage").src=result.image;$("referenceScene").style.display="block";$("referenceEmpty").hidden=true;
    $("referenceStatus").textContent=`${result.detail} Image coverage ${(result.coverage_fraction*100).toFixed(1)}%. ${result.notice}`;resize();
  }catch(error){if(request===editor.referenceRequest){$("referenceEmpty").textContent=error.message;$("referenceStatus").textContent="Reference unavailable. Your annotation image and edits remain available.";}}
}
async function refreshOutput() {
  const mode=$("outputMode").value;
  editor.outputRequest++;const request=editor.outputRequest;
  $("outputRoof").hidden=true;$("outputIgnored").hidden=true;renderReferencePolygons();
  if(mode==="polygons"){$("outputStatus").textContent="Live annotation outlines are shown on the reference. They do not create labels for the other year.";return;}
  if(!editor.frame)return;
  try {
    const result=await api("/api/labeling/output",{frame_id:editor.frame.frame_id,mode,polygons:clone(editor.polygons),fully_reviewed:editor.reviewed});
    if(request!==editor.outputRequest)return;
    $("outputRoof").src=result.roof_overlay;$("outputIgnored").src=result.ignored_overlay;$("outputRoof").hidden=false;$("outputIgnored").hidden=!$("showIgnored").checked;
    $("outputStatus").textContent=`${mode==="saved"?"Saved raster mask":"Current draft raster mask"}: ${result.roof_pixels.toLocaleString()} roof pixels, ${result.valid_pixels.toLocaleString()} valid pixels. ${result.notice}`;
  }catch(error){if(request===editor.outputRequest)$("outputStatus").textContent=error.message;}
}
$("restoreTrial").addEventListener("click",restoreTrial);$("saveCompleted").addEventListener("click",()=>save(true));$("exportCompleted").addEventListener("click",()=>{const value=draft();value.fully_reviewed=false;delete value.trial;download("completed-roofs.json",value);});
$("brushSize").addEventListener("input",()=>{$("brushSizeLabel").textContent=`${$("brushSize").value} px`;});
$("removePrompt").addEventListener("click",()=>removePrompt());$("undoPrompt").addEventListener("click",()=>removePrompt(editor.points.length-1));$("retryProposal").addEventListener("click",propose);
$("referenceSource").addEventListener("change",loadReference);$("outputMode").addEventListener("change",refreshOutput);$("refreshOutput").addEventListener("click",()=>{loadReference();refreshOutput();});
$("showIgnored").addEventListener("change",()=>{$("outputIgnored").hidden=!$("showIgnored").checked||$("outputRoof").hidden;});
for(const [from,to]of [["viewport","referenceViewport"],["referenceViewport","viewport"]])$(from).addEventListener("scroll",()=>{if($(to).scrollTop!==$(from).scrollTop)$(to).scrollTop=$(from).scrollTop;if($(to).scrollLeft!==$(from).scrollLeft)$(to).scrollLeft=$(from).scrollLeft;});
(async()=>{try{await refreshSaved();const identifier=new URLSearchParams(location.search).get("frame");if(identifier)await openFrame(identifier);}catch(error){notice(error.message,true);}})();
