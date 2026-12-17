"use strict";
const $ = id => document.getElementById(id);
const show = (id, yes) => { $(id).hidden = !yes; };
function label(tag, text) {
  const element = document.createElement(tag);
  element.textContent = text;
  return element;
}
function button(text, click, primary = false) {
  const element = label("button", text);
  element.onclick = click;
  if (primary) element.className = "primary";
  return element;
}
const secret = location.hash.slice(1);
history.replaceState(null, "", "/");
const dark = matchMedia("(prefers-color-scheme: dark)");
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
document.body.dataset.mode = dark.matches ? "dark" : "light";
$("theme").onclick = () => {
  document.body.dataset.mode = document.body.dataset.mode === "dark" ? "light" : "dark";
  draw(performance.now());
};
const bytes = n => (n / 1e9).toLocaleString(undefined, {maximumFractionDigits: 2}) + " GB";
const menu = window.webkit?.messageHandlers?.network;
let copy, socket, state, settings, working, failed, timer, pending, answer, frame, lastList;
let messages = [];
const t = (key, vars = {}) => copy[key].replace(/\{(\w+)\}/g, (_, field) => vars[field]);
function modal(title, detail, actions, digits = "") {
  show("scan", false);
  $("heading").textContent = title;
  $("detail").textContent = detail;
  $("digits").textContent = digits;
  $("actions").replaceChildren(...actions);
  if (!$("panel").open) $("panel").showModal();
}
function error(text) {
  failed = true;
  $("panel").close();
  $("error").textContent = text;
  show("error", true);
}
function send(data) { socket.send(JSON.stringify(data)); }
function readiness() {
  const talking = working === "chat";
  const ready = state?.chat?.includes($("model").value);
  $("submit").disabled = !ready || talking;
  $("message").disabled = !ready;
  $("model").disabled = talking || messages.length > 0 || !ready;
  $("new").disabled = talking;
  $("invite").disabled = talking;
  $("phone").disabled = talking;
  $("preview").disabled = talking;
  $("requests").inert = talking;
  show("submit", !talking);
  show("stop", talking);
  $("recommend").textContent = messages.length ? t("newModel") : ready ? t("recommend") : "";
}
function run(action, fields = {}) {
  if (working === "chat" && action === "share") { send({action,...fields}); return; }
  if (working && working !== "refresh") return;
  if (working === "refresh") { pending = () => run(action,fields); return; }
  clearTimeout(timer);
  failed = false;
  if (action !== "refresh") { show("error", false); $("panel").close(); }
  working = action;
  if (action === "phone") {
    modal(t("phoneLoading"), "", [button(t("cancel"),cancel)]);
  } else if (["join","admit","invite"].includes(action)) {
    modal(t("wait"), t(action === "join" ? "join" : "inviting"), [button(t("cancel"),cancel)]);
  } else if (["create","install","preview","add"].includes(action)) {
    modal(t(action === "preview" ? "preview" : action === "add" ? "working" : "setup"), "", []);
  }
  readiness();
  send({action,...fields});
}
function cancel() { send({action:"cancel"}); failed = true; $("panel").close(); }
function decide(value) {
  send({action:"answer", value});
  modal(t("wait"), "", []);
}
$("panel").oncancel = event => {
  if (working && working !== "refresh") {
    event.preventDefault();
    if (["invite","admit","join","phone"].includes(working) && !$("digits").textContent) cancel();
  }
};
function invite(name) {
  const server = state.role === "server";
  const open = guest => run(name ? "admit" : "invite", {name,guest});
  const actions = [button(t("cancel"), () => $("panel").close())];
  if (!server) actions.push(button(t("admin"), () => open(false)));
  actions.push(button(t(server ? "member" : "guest"), () => open(!server),true));
  modal(name ? t("admit",{name}) : t("invite"),t(server ? "server" : "access"),actions);
}
let phoneLinks;
function phoneGuide(seconds) {
  const opening = seconds !== undefined;
  const key = opening ? "app" : "setup";
  const actions = [button(t("cancel"),cancel)];
  if (!opening) actions.push(button(t("phoneLaunch"),()=>{
    send({action:"answer",value:true});
    modal(t("phoneOpening"),"",[button(t("cancel"),cancel)]);
  },true));
  modal(opening ? t("phoneWaiting",{minutes:seconds/60}) : t("phoneTitle"),
    t(opening ? "phoneHelp" : "phoneTrust"),actions);
  $("phase").textContent = t(opening ? "phoneApp" : "phoneSetup");
  $("scanHelp").textContent = t(opening ? "phoneScan" : "phoneStart");
  const select = $("interface");
  if (!opening) select.replaceChildren(...phoneLinks.map(link=>new Option(link.address)));
  select.hidden = phoneLinks.length === 1;
  select.disabled = opening;
  select.onchange = () => {
    const link = phoneLinks[select.selectedIndex];
    const rows = link.codes[key], qr = $("qr");
    qr.width = qr.height = rows.length;
    const ctx = qr.getContext("2d");
    ctx.fillStyle = "white";
    ctx.fillRect(0,0,qr.width,qr.height);
    ctx.fillStyle = "black";
    rows.forEach((row,y)=>row.forEach((dark,x)=>{ if (dark) ctx.fillRect(x,y,1,1); }));
    $("address").textContent = link[key];
    qr.setAttribute("aria-label",t("phoneQR",{url:link[key]}));
  };
  select.onchange();
  show("scan",true);
}
function draw(time) {
  cancelAnimationFrame(frame);
  if (state?.screen !== "dashboard") return;
  const canvas = $("map"), ctx = canvas.getContext("2d");
  const w = canvas.clientWidth, h = canvas.clientHeight, ratio = devicePixelRatio;
  canvas.width = w * ratio; canvas.height = h * ratio;
  ctx.scale(ratio, ratio);
  ctx.translate(w/2,h/2);
  const colour = getComputedStyle(document.body).getPropertyValue("--accent");
  const count = state.devices.length;
  const phase = reduced.matches ? 0 : time / 9500;
  ctx.strokeStyle = colour;
  for (let i=0; i<3; i++) {
    ctx.beginPath(); ctx.globalAlpha = .23;
    ctx.ellipse(0,0,w*.39,h*.25,(i-1)*.39,0,Math.PI*2); ctx.stroke();
  }
  state.devices.forEach((device,i) => {
    const a = phase + 2*Math.PI*(i-1)/Math.max(count-1,1);
    const x = i ? Math.cos(a)*w*.39 : 0, y = i ? Math.sin(a)*h*.25 : 0;
    ctx.globalAlpha = .55;
    ctx.beginPath(); ctx.moveTo(0,0); ctx.lineTo(x,y); ctx.stroke();
    ctx.fillStyle = colour;
    if (device.active) {
      const flow = reduced.matches ? .5 : (time/1600)%1;
      ctx.beginPath(); ctx.arc(flow*x,flow*y,3,0,Math.PI*2); ctx.fill();
    }
    const radius = i ? 8+Math.sin(a)*3 : 17;
    const glow = ctx.createRadialGradient(x-radius/3,y-radius/3,0,x,y,radius);
    glow.addColorStop(0,"#eefffe"); glow.addColorStop(.4,"#5bdacc"); glow.addColorStop(1,"#4256b3");
    ctx.globalAlpha = i && !device.lending ? .55 : 1;
    ctx.fillStyle = glow;
    ctx.beginPath(); ctx.arc(x,y,radius,0,Math.PI*2); ctx.fill();
    if (device.active) {
      ctx.beginPath(); ctx.arc(x,y,radius+4+Math.sin(phase*22)*2,0,Math.PI*2); ctx.stroke();
    }
  });
  if (!reduced.matches && (count>1 || state.devices[0].active)) frame = requestAnimationFrame(draw);
}
function render(view) {
  state = view;
  $("status").textContent = "";
  for (const id of ["welcome","service","dashboard"]) show(id,view.screen === id);
  if (view.screen !== "dashboard") {
    menu?.postMessage({summary:view.screen, enabled:false, action:""});
    if (view.screen === "service") {
      $("serviceName").textContent = view.network;
      $("reason").textContent = view.version ? t("version",view) : t("offline");
    }
    return;
  }
  const own = view.devices[0];
  const count = (key,n) => t(key + (n === 1 ? "One" : "Many"),{n});
  const summary = [count("computer",view.devices.length),count("model",view.chat.length),
    count("request",view.devices.reduce((n,d)=> n+d.active,0))].join(" · ");
  $("title").textContent = view.network;
  $("counts").textContent = summary;
  $("pause").textContent = t(!own.lends ? "noShare" : view.paused ? "resume" : "pause");
  $("pause").disabled = !own.lends;
  menu?.postMessage({summary,enabled:own.lends,action:$("pause").textContent});
  show("invite",view.invites);
  show("phone",view.invites);
  show("starter",view.invites && !Object.keys(view.models).length);
  const list = JSON.stringify([view.devices,view.knocking,view.paused]);
  if (lastList !== list) {
    lastList = list;
    $("requests").replaceChildren(...view.knocking.map(name=>button(t("admit",{name}),()=>invite(name),true)));
    $("devices").replaceChildren(...view.devices.map((d,i)=>{
      const card = document.createElement("section");
      const status = !d.lends ? "noShare" : !i && view.paused ? "paused" : d.lending ? "sharing" : "busy";
      card.append(label("b", d.name + (i ? "" : " · "+t("local"))),
        label("p",[t(status),d.accelerator.toUpperCase(),bytes(d.memory)].join(" · ")));
      for (const name of d.ready) card.append(label("span",name));
      for (const [name,n] of Object.entries(d.fetching)) {
        card.append(label("p",t("download")+" · "+name+" · "+bytes(n)));
        if (view.models[name]) {
          const bar = document.createElement("progress");
          bar.max = view.models[name]; bar.value = n; bar.setAttribute("aria-label",name); card.append(bar);
        }
      }
      if (d.stalled.length) card.append(label("p",t("stalled")+" · "+d.stalled.join(", ")));
      return card;
    }));
    draw(performance.now());
  }
  $("issues").textContent = ["away","homeless"].filter(k=>view[k].length)
    .map(k=>t(k)+" · "+view[k].join(", ")).join("\n");
  const model = $("model"), chosen = model.value;
  const names = [...view.chat];
  if (messages.length && chosen && !names.includes(chosen)) names.unshift(chosen);
  if (JSON.stringify(names) !== model.dataset.names) {
    model.dataset.names = JSON.stringify(names);
    model.replaceChildren(...names.map(name=>new Option(name,name)));
    if (!names.length) model.add(new Option(t("empty"),""));
    if (names.includes(chosen)) model.value = chosen;
  }
  $("empty").textContent = t(view.chat.length ? "start" : "pending");
  show("empty",!messages.length);
  readiness();
}
function bubble(who, text, mine) {
  const box = document.createElement("section");
  box.className = mine ? "mine" : "response";
  box.append(label("small",who),label("p",text));
  $("thread").append(box); box.scrollIntoView({block:"nearest"});
  return box;
}
function receive(event) {
  if (event.computer) {
    settings = event.settings;
    const pc = event.computer;
    $("hardware").textContent = t("hardware",{...pc,memory:bytes(pc.memory),disk:bytes(pc.disk)});
    $("release").textContent = pc.version;
    $("starterName").textContent = settings.starter.file;
    run("refresh");
  }
  if (event.state) {
    if (working === "refresh" && pending && event.state.screen !== state?.screen) pending = null;
    render(event.state);
  }
  if (event.noPhoneAddress) error(t("phoneUnavailable"));
  if (event.phoneSetup) {
    phoneLinks = event.phoneSetup;
    $("fingerprint").textContent = event.fingerprint;
    phoneGuide();
  }
  if (event.phoneReady) phoneGuide(event.phoneReady);
  if (event.error) error(event.error);
  if (event.notice) { $("error").textContent=event.notice; show("error",true); }
  if (event.installing) modal(t("setup"),"",[]);
  if (event.digits) modal(t("compare"),t("wait"),[button(t("cancel"),cancel)],event.digits);
  if (event.confirm) {
    const check = event.confirm;
    modal(t("compare"),t("check",check)+(check.knocker ? "\n"+t("expected",{name:check.knocker}) : ""),
      [button(t("deny"),()=>decide(false)),button(t("confirm"),()=>decide(true),true)],check.digits);
  }
  if (event.choose) modal(t("choose"),"",[button(t("cancel"),cancel),...event.choose.map((name,i)=>
    button(name || t("unknown"),()=>decide(i)))]);
  if (event.plan) {
    const plan = event.plan;
    const actions = [button(t("cancel"),()=>$("panel").close())];
    if (plan.hosts.length) actions.push(button(t("add"),()=>run("add",{sha256:plan.sha256}),true));
    modal(plan.name,plan.hosts.length ? t("plan",{size:bytes(plan.size),memory:bytes(plan.memory),
      hosts:plan.hosts.join(", ")}) : t("nofit"),actions);
  }
  if (event.source) {
    const device = state.devices.find(d=>d.device === event.source);
    answer.firstChild.textContent = t("source",{name:device ? device.name : event.source});
  }
  if (event.token) {
    const thread = $("thread");
    const following = thread.scrollHeight - thread.scrollTop <= thread.clientHeight + answer.firstChild.offsetHeight;
    answer.lastChild.append(document.createTextNode(event.token));
    if (following) thread.scrollTop = thread.scrollHeight;
  }
  if (event.done) {
    const action = event.done;
    working = null;
    if (action === "chat") {
      if (failed) {
        answer.firstChild.textContent = t("incomplete");
        messages.pop();
      } else messages.push({role:"assistant",content:answer.lastChild.textContent});
      answer = null;
    }
    if (!["refresh","preview"].includes(action)) $("panel").close();
    if (!failed && ["invite","admit","add","phone"].includes(action)) {
      modal(t(action === "add" ? "added" : "paired"),"",[button(t("dismiss"),()=>$("panel").close(),true)]);
    }
    readiness();
    if (failed && action === "refresh") {
      pending = null;
      $("error").append(button(t("retry"),()=>{show("error",false);run("refresh");}));
      return;
    }
    if (pending) { const next = pending; pending = null; next(); }
    else if (action === "refresh") timer = setTimeout(()=>run("refresh"),settings.refresh_ms);
    else if (failed) timer = setTimeout(()=>run("refresh"),settings.refresh_ms);
    else run("refresh");
  }
}
$("create").onsubmit = e => { e.preventDefault(); run("create",{name:$("name").value}); };
$("join").onclick = ()=>run("join");
$("phone").onclick = ()=>run("phone");
$("invite").onclick = ()=>invite();
$("install").onclick = ()=>run("install");
$("preview").onclick = ()=>run("preview");
$("pause").onclick = ()=>run("share",{pause:!state.paused});
$("quit").onclick = ()=>send({action:"quit"});
$("stop").onclick = cancel;
$("new").onclick = () => {
  messages = []; $("thread").replaceChildren($("empty")); render(state); $("message").focus();
};
$("message").onkeydown = event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault(); $("send").requestSubmit();
  }
};
$("send").onsubmit = event => {
  event.preventDefault();
  const content = $("message").value.trim();
  if (!content || $("submit").disabled || pending || (working && working !== "refresh")) return;
  $("message").value = "";
  show("empty",false);
  messages.push({role:"user",content});
  bubble(t("you"),content,true);
  answer = bubble(t("thinking"),"",false);
  run("chat",{model:$("model").value,messages});
};
window.addEventListener("resize",()=>draw(performance.now()));
async function start() {
  const response = await fetch("/en.json");
  if (!response.ok) throw new Error(response.statusText);
  copy = await response.json();
  socket = new WebSocket("ws://"+location.host+"/session",secret);
  socket.onmessage = event => receive(JSON.parse(event.data));
  socket.onclose = event => {
    clearTimeout(timer); cancelAnimationFrame(frame); $("panel").close();
    $("status").textContent = t(event.wasClean ? "close" : "disconnected");
    for (const id of ["welcome","service","dashboard","quit"]) show(id,false);
    menu?.postMessage({summary:$("status").textContent,enabled:false,action:""});
  };
}
start().catch(e=>error(e.message));
