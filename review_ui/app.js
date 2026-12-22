"use strict";
const el=id=>document.getElementById(id), form=el("form"), frame=el("report");
let flipped=false, revision=0, activeUrl=null;
function hide(){frame.hidden=true;frame.removeAttribute("src");if(activeUrl){URL.revokeObjectURL(activeUrl);activeUrl=null;}
el("direction").textContent="";el("swap").disabled=true;}
function invalidate(){++revision;flipped=false;hide();el("error").textContent="";el("open").disabled=false;
document.querySelectorAll("[data-mode]").forEach(x=>x.hidden=x.dataset.mode!==el("format").value);}
form.addEventListener("input",invalidate);form.addEventListener("change",invalidate);
function one(id){const f=el(id).files[0];if(!f)throw Error("缺少必需文件："+el(id).parentElement.textContent.trim());if(f.size>16*1024*1024)throw Error("文件过大");return f;}
async function content(f){return new TextDecoder("utf-8",{fatal:true}).decode(await f.arrayBuffer());}
async function dir(id){const list=Array.from(el(id).files);if(!list.length)throw Error("缺少必需目录："+el(id).parentElement.textContent.trim());const rows=[];
for(const f of list){const rel=f.webkitRelativePath.split("/").slice(1).join("/");if(!rel.toLowerCase().endsWith(".txt"))continue;
if(f.size>16*1024*1024)throw Error("标签文件过大");rows.push([rel,await content(f)]);}return rows;}
function photo(f){if(f.size>5*1024*1024)throw Error("图片超过 5 MiB");return new Promise((ok,no)=>{let rd=new FileReader();rd.onerror=()=>no(Error("照片读取失败"));rd.onload=()=>ok(String(rd.result).split(",")[1]);rd.readAsDataURL(f);});}
async function review(reverse){const id=++revision;hide();el("error").textContent="";el("open").disabled=true;
try{const mode=el("format").value,q={mode,id:el("image-id").value,before:el("before").value,after:el("after").value,kind:el("kind").value,reverse,photo:await photo(one("photo"))};
if(mode==="case")q.payload=await content(one("case-file"));
else if(mode==="coco"){q.gt=await content(one("coco-gt"));q.a=await content(one("coco-before"));q.b=await content(one("coco-after"));}
else{q.manifest=await content(one("manifest"));q.gt=await dir("yolo-gt");q.a=await dir("yolo-before");q.b=await dir("yolo-after");}
const resp=await fetch("review",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(q)}), result=await resp.text();if(id!==revision)return;
if(!resp.ok)throw Error(result);activeUrl=URL.createObjectURL(new Blob([result],{type:"text/html;charset=utf-8"}));frame.src=activeUrl;frame.hidden=false;flipped=reverse;
el("direction").textContent=(reverse?q.after:q.before)+" → "+(reverse?q.before:q.after);el("swap").disabled=false;}
catch(e){if(id===revision){hide();el("error").textContent=e.message;}}
finally{if(id===revision)el("open").disabled=false;}}
form.addEventListener("submit",e=>{e.preventDefault();review(false);});el("swap").addEventListener("click",()=>review(!flipped));invalidate();