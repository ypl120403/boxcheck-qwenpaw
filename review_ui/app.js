"use strict";
const $=id=>document.getElementById(id), val=id=>$(id).value, form=$("form"), frame=$("report");
let version=0, dataset=null, picture=null, flipped=false, activeUrl=null, demoMode=false;
function modeUI(){
 const mode=val("format"); document.querySelectorAll("[data-mode]").forEach(n=>n.hidden=n.dataset.mode!==mode);
 $("aliases").hidden=mode==="case";
}
let explicit=new Set(), draftSource=null, shared=false, revocation=Promise.resolve();
function clearPhoto(){picture=null;$("photo").value="";if(val("kind")==="synthetic")$("kind").value="unverified";$("photo").disabled=true;$("kind").disabled=true;}
function navigation(){const s=$("image-id");$("prev-image").disabled=!dataset||s.selectedIndex<=0;$("next-image").disabled=!dataset||s.selectedIndex<0||s.selectedIndex>=s.length-1;}
function clearDraft(){draftSource=null;$("draft").value="";$("wizard-confirm").checked=false;$("wizard-confirm").disabled=true;}
function catalogClear(){dataset=null;clearPhoto();navigation();flipped=false;for(const id of ["image-id","before","after"])$(id).replaceChildren();$("catalog").textContent="";}
function stale(){if(shared&&dataset){const key=dataset.dataset;shared=false;revocation=revocation.then(()=>fetch("invalidate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({dataset:key})})).then(r=>{if(!r.ok)throw Error("旧对话凭据撤销失败，请关闭工作台");});}if(activeUrl)$("stale").hidden=false;$("swap").disabled=true;}
function invalidate(e){
 ++version;stale();$("error").textContent="";$("progress").textContent="";$("open").disabled=false;
 const id=e.target.id;if(["rule","iou","conf"].includes(id))explicit.add(id);
 if(["format","case-file","coco-gt","coco-before","coco-after","manifest","yolo-gt","yolo-before","yolo-after","alias-a","alias-b","wizard-images","classes","draft","wizard-confirm"].includes(id)){
   demoMode=false;catalogClear();if(["wizard-images","classes"].includes(id))clearDraft();if(id==="draft")$("wizard-confirm").checked=false;
   if(["format","case-file","manifest","coco-gt","wizard-images"].includes(id))$("photo").value="";
 }else if(id==="photo"||id==="image-id"){
   picture=null;if(val("kind")==="synthetic")$("kind").value="unverified";if(id==="image-id"){$("photo").value="";navigation();}
 }
 modeUI();
}
form.addEventListener("input",invalidate);form.addEventListener("change",invalidate);
function check(rev){if(rev!==version)throw Error("本次操作已被新的输入替换");}
function status(rev,s){check(rev);$("progress").textContent=s;}
function getFile(id){const f=$(id).files[0];if(!f)throw Error("还没有选择："+$(id).parentElement.textContent.trim());if(f.size>16*1024*1024)throw Error("文件超过 16 MiB");return f;}
async function content(f){return new TextDecoder("utf-8",{fatal:true}).decode(await f.arrayBuffer());}
function paths(id){const found=new Map();for(const f of $(id).files){const name=f.webkitRelativePath.split("/").slice(1).join("/");if(!name.toLowerCase().endsWith(".txt"))continue;
 if(f.size>16*1024*1024||found.size>=2000||found.has(name))throw Error("标签文件超过上限或重名："+name);found.set(name,f);}return found;}
async function labelData(items,rev){const out=[];for(const [name,f] of items){check(rev);out.push([name,await content(f)]);}return out;}
async function readPhoto(f){if(!f.size||f.size>5*1024*1024)throw Error("图片为空或超过 5 MiB");return new Promise((ok,no)=>{let rd=new FileReader();rd.onerror=()=>no(Error("图片读取失败"));rd.onload=()=>ok(String(rd.result).split(",")[1]);rd.readAsDataURL(f);});}
async function post(route,data,rev,html=false){
 await revocation;check(rev);const response=await fetch(route,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data)});
 const body=await response.text();check(rev);if(!response.ok)throw Error(body||"本机服务未完成此次操作");return html?body:JSON.parse(body);
}
$("wizard-build").onclick=()=>action(async rev=>{
 const pics=Array.from($("wizard-images").files), classes=val("classes").split(/\r?\n/).map(x=>x.trim());
 if(!pics.length||pics.length>200||classes.some(x=>!x)||new Set(classes).size!==classes.length)throw Error("请提供 1–200 张图片，以及明确、有序、无空行或重名的类别表");
 const images=[];for(const f of pics){status(rev,"读取实际尺寸 "+(images.length+1)+"/"+pics.length+"："+f.name);
 const dims=await post("metadata",{photo:await readPhoto(f)},rev),id=f.name.replace(/\.[^.]+$/,"");
 images.push({id,width:dims.width,height:dims.height,label_file:id+".txt"});}
 draftSource={classes,images};$("wizard-confirm").disabled=false;$("draft").value=JSON.stringify({classes,images},null,2);$("wizard-confirm").checked=false;catalogClear();$("progress").textContent="草案已生成，请核对、编辑并勾选确认。";
});
async function inputData(rev){
 const mode=val("format");if(demoMode)return {mode:"demo",source_names:["demo.json"]};if(mode==="case")return {mode,payload:await content(getFile("case-file")),source_names:[getFile("case-file").name]};
 const a=val("alias-a").trim(),b=val("alias-b").trim();if(!a||!b||a===b)throw Error("请给两份预测分别填写不同别名；不根据文件顺序推测模型");
 const q={mode,before:a,after:b};
 if(mode==="coco")return Object.assign(q,{gt:await content(getFile("coco-gt")),a:await content(getFile("coco-before")),b:await content(getFile("coco-after")),source_names:[getFile("coco-gt").name,getFile("coco-before").name,getFile("coco-after").name]});
 const uploaded=$("manifest").files.length, draft=val("draft").trim();
 if(uploaded&&$("wizard-confirm").checked)throw Error("请选择一种清单来源：文件或已核对的草案");
 if(!uploaded&&(!draftSource||!draft||!$("wizard-confirm").checked))throw Error("需要清单文件或已核对的草案，不猜测尺寸、类别与缺失标注");
 q.manifest=uploaded?await content(getFile("manifest")):draft; q.source_names=[uploaded?getFile("manifest").name:"已确认清单草稿"];
 let manifest;try{manifest=JSON.parse(q.manifest);}catch{throw Error("图像清单不是合法 JSON");}
 if(!uploaded && (JSON.stringify(manifest?.classes)!==JSON.stringify(draftSource.classes)||!Array.isArray(manifest?.images)||manifest.images.length!==draftSource.images.length||
 manifest.images.some((im,n)=>!im||im.width!==draftSource.images[n].width||im.height!==draftSource.images[n].height)))throw Error("草案中的尺寸、行顺序或类别与已核原图不一致；请重新生成，只修改 ID 和标签路径");
 const dirs=[paths("yolo-gt"),paths("yolo-before"),paths("yolo-after")],roles=["人工标注 ground truth",a,b],missing=[];
 if(Array.isArray(manifest?.images))for(const im of manifest.images){if(!im||typeof im.id!=="string")continue;const path=im.label_file??(im.id+".txt");dirs.forEach((d,n)=>{if(!d.has(path))missing.push(roles[n]+" → "+path);});}
 if(missing.length)throw Error("清单缺少 "+missing.length+" 项（缺文件不等于零目标）。请核对路径；仅已确认无框时提供对应的空 TXT。\n"+missing.slice(0,50).join("\n")+(missing.length>50?"\n其余 "+(missing.length-50)+" 项":""));
 [q.gt,q.a,q.b]=await Promise.all(dirs.map(d=>labelData(d,rev)));return q;
}
function options(id,rows){const select=$(id);select.replaceChildren();for(const [value,label] of rows){const opt=document.createElement("option");opt.value=value;opt.textContent=label;select.add(opt);}}
async function bind(rev){
 const releasedPhoto=$("photo").files.length>0;catalogClear();
 status(rev,"正在读取并核对本机输入…");let info=await post("import",await inputData(rev),rev);
 applyBound(info,releasedPhoto);
}
function applyBound(info,releasedPhoto=false){
 dataset=info;picture=null;flipped=false;
 options("image-id",info.images.map(i=>[i.id,i.id+" · "+i.width+"×"+i.height]));let names=info.runs.map(s=>[s,s]);options("before",names);options("after",names);$("after").selectedIndex=1;
 if(!explicit.has("iou"))$("iou").value=info.iou;
 if(!explicit.has("conf"))$("conf").value=info.conf;
 if(!explicit.has("rule"))$("rule").value="class_first";
 $("photo").disabled=false;$("kind").disabled=false;navigation();
 $("catalog").textContent="已读取 "+info.images.length+" 张图、"+info.runs.length+" 条预测路。下方可更换图号与方向。"+(releasedPhoto?" 已解除旧底图绑定，请为当前图号重新选择。":"");
}
function action(work){
 const rev=++version;stale();$("error").textContent="";$("open").disabled=true;
 return (async()=>{try{await work(rev);}catch(e){if(rev===version){$("error").textContent=e.message;$("progress").textContent="本次未成功，没有生成新的报告。";}}
 finally{if(rev===version)$("open").disabled=false;}})();
}
async function show(rev,reverse){
 if(!dataset)await bind(rev);
 const q={dataset:dataset.dataset,id:val("image-id"),before:val("before"),after:val("after"),kind:val("kind"),reverse,share:$("share-evidence").checked,rule:val("rule"),iou:$("iou").valueAsNumber,conf:$("conf").valueAsNumber};
 if(!q.before||!q.after||q.before===q.after)throw Error("请从已读入的名称中选择两条不同的预测路");
 if(!Number.isFinite(q.iou)||!Number.isFinite(q.conf))throw Error("请填写有效的 IoU 和置信度阈值");
 const f=$("photo").files[0];if(f){if(!picture){status(rev,"正在核对底图尺寸和朝向…");picture=await post("picture",{dataset:q.dataset,id:q.id,photo:await readPhoto(f)},rev);}q.photo_id=picture.photo_id;}else if(picture&&picture.synthetic){q.photo_id=picture.photo_id;q.kind="synthetic";}
 status(rev,"正在计算并排报告…");const result=await post("view",q,rev,true);
 const old=activeUrl;activeUrl=URL.createObjectURL(new Blob([result],{type:"text/html;charset=utf-8"}));frame.src=activeUrl;frame.hidden=false;if(old)URL.revokeObjectURL(old);
 flipped=reverse;shared=q.share;$("stale").hidden=true;$("swap").disabled=false;
 $("direction").textContent=(reverse?q.after:q.before)+" → "+(reverse?q.before:q.after);
 $("progress").textContent="当前报告：图 "+q.id+" · "+$("rule").selectedOptions[0].text+" · IoU "+q.iou+" · 置信度 "+q.conf+(f?" · 已校验底图":picture&&picture.synthetic?" · 内置合成图":" · 坐标示意");
}
function loadExample(name){return action(async r=>{
 // A deliberately failing tutorial must not display a previous case's
 // advice, even with a stale banner. Manual user imports keep that banner.
 if(activeUrl){URL.revokeObjectURL(activeUrl);activeUrl=null;}
 frame.hidden=true;frame.removeAttribute("src");$("stale").hidden=true;$("direction").textContent="";
 catalogClear();form.reset();explicit.clear();clearDraft();demoMode=false;modeUI();
 status(r,"正在加载内置原创合成案例 "+name+"…");
 const info=await post("example",{name},r);
 applyBound(info);picture={photo_id:info.photo_id,synthetic:true};$("kind").value="synthetic";
 await show(r,false);
});}
document.querySelectorAll("[data-example]").forEach(b=>b.onclick=()=>loadExample(b.dataset.example));
$("demo").onclick=()=>action(async r=>{catalogClear();form.reset();explicit.clear();clearDraft();demoMode=true;modeUI();await bind(r);await show(r,false);});
$("own").onclick=()=>{form.reset();explicit.clear();clearDraft();invalidate({target:{id:"format"}});$("format").focus();$("progress").textContent="请选择输入格式与文件";};
$("inspect").onclick=()=>action(async r=>{await bind(r);$("progress").textContent="已核对输入，请选择图像并打开报告";});
for(const [id,step] of [["prev-image",-1],["next-image",1]])$(id).onclick=()=>{const s=$("image-id");if(!dataset||s.selectedIndex+step<0||s.selectedIndex+step>=s.length)return;s.selectedIndex+=step;invalidate({target:s});action(r=>show(r,false));};
$("defaults").onclick=()=>{if(!dataset){$("error").textContent="请先读取案例，才能恢复其中记录的阈值";return;}explicit.clear();$("iou").value=dataset.iou;$("conf").value=dataset.conf;$("rule").value="class_first";invalidate({target:$("defaults")});};
form.addEventListener("submit",e=>{e.preventDefault();action(r=>show(r,false));});$("swap").onclick=()=>action(r=>show(r,!flipped));
modeUI();
function loadFromHash(){if(typeof location!=="undefined" && /^#example=0[123]$/.test(location.hash))loadExample(location.hash.slice(9));}
if(typeof window!=="undefined" && window.addEventListener)window.addEventListener("hashchange",loadFromHash);
loadFromHash();
