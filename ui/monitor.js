"use strict";

const $=id => document.getElementById(id);
const D = window.PMDU_DEMO, C = {};
D.cols.forEach((c, i) => C[c] = i);

const GL = ["BATT", "PACK I", "ESC A", "ESC B", "ESC BAL", "FC RAIL", "TELEM", "CAM", "BOARD"];
const CH = [
  {k: "i_esc_a", n: "ESC A", s: "motor branch", g: 2, crit: 1, max: 40, lim: 40},
  {k: "i_esc_b", n: "ESC B", s: "motor branch", g: 3, crit: 1, max: 40, lim: 40},
  {k: "i_fc", n: "Flight ctrl", s: "5.2 V rail", g: 5, crit: 1, max: 3, lim: 2.5},
  {k: "i_tel", n: "Telemetry", s: "5.2 V rail · P0", g: 6, crit: 1, max: 1.6, lim: 1.2},
  {k: "i_cam", n: "Camera", s: "", g: 7, crit: 0, max: 1.6, lim: 1.0}];

const P = [
  {id: "cCells", n: "BATT_CELLS", t: "sel", o: ["3", "4", "5", "6"], v: "6", r: "3–6", d: "Series cells in the pack"},
  {id: "cCap", n: "BATT_CAPACITY", t: "num", min: 1, max: 30, st: .1, v: 16, r: "1–30 Ah", d: "Used by the charge estimate; learned after flights"},
  {id: "cCam", n: "CAM_VOUT", t: "sel", o: ["6.5", "9", "11.5"], v: "9", r: "6.5 / 9 / 11.5 V", d: "Buck-boost camera rail set-point"},
  {id: "cCamI", n: "CAM_ILIM", t: "num", min: .2, max: 1.5, st: .05, v: 1.0, r: "0.2–1.5 A", d: "Camera current limit"},
  {id: "cTelI", n: "TELEM_ILIM", t: "num", min: .2, max: 1.5, st: .05, v: 1.2, r: "0.2–1.5 A", d: "Telemetry current limit"},
  {id: "cShed", n: "SHED_ORDER", t: "sel", o: ["cam"], v: "cam", r: "list", d: "Outputs that may be shed on low energy. ESCs, FC and telemetry are P0 and never shed"},
  {id: "cRes", n: "BATT_RESERVE", t: "num", min: 5, max: 40, st: 1, v: 10, r: "5–40 %", d: "Reserve state of charge for return"}];

const FMT = [
  ["t", "seconds since power-up"],
  ["v_pack", "pack voltage, V"],
  ["v_cell_min", "minimum pack voltage in the window / cell count, V"],
  ["i_pack", "pack current, A"],
  ["i_esc_a, i_esc_b", "ESC branch currents, A"],
  ["i_fc, v_fc", "FC rail current A, voltage V"],
  ["i_tel, i_cam", "telemetry and camera currents, A"],
  ["t_board", "board temperature, °C"],
  ["r_pack_mohm", "estimated pack resistance, mΩ"],
  ["soc, t_rem_s", "state of charge %, seconds to reserve"],
  ["rules, ae, hybrid", "scores divided by their thresholds (1 = alarm level)"],
  ["alarm", "1 after 3 windows above threshold"],
  ["top_group, top_rule", "source index (−1 if uncertain), rule index (−1 for AI, −2 for retained source)"],
  ["armed", "1 while armed (replay: derived from motor commands; on the board it must come from the flight controller)"],
  ["latched", "1 while the alarm episode is held: alarm flag plus 10 s after it drops; the flag sent to the flight controller"],
  ["g0 … g8", "per-subsystem share of autoencoder error, % of the largest"]
];
$("fmt").innerHTML = FMT.map(r => `<tr><td class="m" style="padding:5px 10px 5px 0;border-bottom:1px solid var(--ln);color:var(--cy)">${r[0]}</td><td style="padding:5px 0;border-bottom:1px solid var(--ln)">${r[1]}</td></tr>`).join("");
$("pbody").innerHTML=P.map(p=>`<tr><td class="m">${p.n}</td><td>${p.t==="sel"?`<select id="${p.id}" aria-label="${p.n}">${p.o.map(o=>`<option${o===p.v?" selected":""}>${o}</option>`).join("")}</select>`:`<input id="${p.id}" class="m" type="number" min="${p.min}" max="${p.max}" step="${p.st}" value="${p.v}" aria-label="${p.n}">`}</td><td class="m note">${p.r}</td><td class="note">${p.d}</td></tr>`).join("");
$("flight").innerHTML = D.flights.map((f, i) => `<option value="${i}">${f.title}</option>`).join("");
$("ann").innerHTML = GL.map((g, i) => `<div class="an" id="an${i}">${g}<i id="ab${i}"></i></div>`).join("");
const icon = d => '<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.55" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+d+'"/></svg>';
const motor = "M12 9a3 3 0 1 0 .01 0M10 9L4 3Q0 8 9 12M14 15l6 6q4-5-5-9M15 10l6-6q-5-4-9 5M9 14l-6 6q5 4 9-5";
const pics = [motor, motor, "M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3", "M7 20l5-9 5 9M9 17h6M8.5 7a5 5 0 0 0 0 7m7-7a5 5 0 0 1 0 7M6 4a9 9 0 0 0 0 13m12-13a9 9 0 0 1 0 13", "M3 7h5l2-3h4l2 3h5v13H3zM16 13a4 4 0 1 1-8 0 4 4 0 1 1 8 0"];
$("strips").innerHTML = CH.map((c, i) => `<div class="ch">${icon(pics[i])}<span class="sourceFlag" aria-hidden="true"></span><div class="nm">${c.n}<small id="sub${i}">${c.s}</small></div><div class="gb"><svg id="sp${i}" preserveAspectRatio="none"></svg></div><div class="v m"><span id="v${i}">–</span><small id="lim${i}" class="lim"></small></div><span class="pill m" id="t${i}">ON</span></div>`).join("");
let deferMessages = false, events = [], acc = 0, lastSource = null, syncPending = false, lastDraw = -Infinity;

let fl = null, idx = 0, playing = true, live = false, rows = [], msgs = [], lastAlarm = 0, lastArmed = -1, lastCaution = 0, holdG = -1, holdR = -1;
const fmtT = s => {
  s = Math.max(0, Math.floor(s));
  return String(Math.floor(s/60)).padStart(2, "0")+":"+String(s%60).padStart(2, "0");
};

function msg(t, sv, text) {
  msgs.unshift([t, sv, text]);
  if (deferMessages) return;
  paintLog();
}

function paintLog() {
  const [t, sv, text] = msgs[0];
  $("latest").textContent = fmtT(t)+" · "+text;
  $("nMsg").textContent = msgs.length;
  $("log").innerHTML = msgs.map(() => `<li><time class="m"></time><span class="sv m"></span><span></span></li>`).join("");
  [...$("log").children].forEach((li, i) => {
    const m = msgs[i];
    li.children[0].textContent = fmtT(m[0])+"."+Math.floor(m[0]*10+1e-6)%10;
    li.children[1].textContent = ["INFO", "CAUTION", "WARNING"][m[1]];
    li.children[1].className = "sv m "+"icw"[m[1]];
    li.children[2].textContent = m[2];
  });
}

function loadFlight(i) {
  $("probe").hidden = true;
  fl = D.flights[i];
  rows = fl.rec;
  idx = 0;
  msgs = [];
  holdG = holdR = -1;
  $("log").innerHTML = "";
  $("nMsg").textContent = "0";
  lastAlarm = 0;
  lastArmed = -1;
  lastCaution = 0;
  events = rows.flatMap((r, i) => r[C.alarm] && (!i || !rows[i-1][C.alarm] || r[C.top_group] !== rows[i-1][C.top_group])?[i]:[]);
  acc = 0;
  lastSource = null;
  $("scrub").max = rows.at(-1)[C.t];
  $("flight").value = String(i);
  $("sub4").textContent = fl.cam_sp+" V rail";
  $("cCam").value = String(fl.cam_sp);
  $("cCap").value = fl.cap_ah;
  msg(0, 0, `Replay loaded: ${fl.title} · ${fl.cap_ah} Ah pack · ${fl.mass} kg`);
  $("cmd").textContent = cfgLine();
  draw();
  render();
}

function gauge(h, a) {
  const v = Math.max(0, Math.min(2, h)), s = $("gauge"), ink = "#20211e", orange = "#ae3021";
  if (s.firstElementChild) {
    $("needle").setAttribute("transform", "rotate("+(v*117-117)+" 187 173)");
    $("reading").textContent = h>=10?h.toFixed(1):h.toFixed(2);
    return;
  }
  const pt = (x, r) => {
    const t = (-207+x*117)*Math.PI/180;
    return [187+r*Math.cos(t), 173+r*Math.sin(t)]};
  const arc = (i, j, r, w, c) => `<path fill="none" stroke="${c}" stroke-width="${w}" d="M${pt(i,r)}A${r} ${r} 0 0 1 ${pt(j,r)}"/>`;
  let z = arc(0, .592, 134, 4, "#21805a")+arc(.608, .992, 134, 4, "#e8a31a")+arc(1.008, 2, 134, 4, "#cf392c");
  for (let i = 0; i<=100; i++) {
    const p = i/50, major = i%10 === 0, middle = i%5 === 0, color = i>=50?orange: i>=30?"#885909":ink;
    z += `<path stroke="${color}" stroke-width="${major?2.6:middle?1.6:1}" d="M${pt(p,132)} L${pt(p,major?108:middle?116:123)}"/>`;
    if (major) {
      let [x, y] = pt(p, 154);
      z += `<text x="${x}" y="${y+5}" font-size="16" font-weight="600" fill="${color}">${p.toFixed(1)}</text>`;
    }
  }
  z += `<g id="needle" transform="rotate(${v*117-117} 187 173)"><path fill="#a28d7c" opacity=".26" d="M189 38l4 160h-7z"/><path d="M186.2 35h1.6l3.8 162h-9.2z" fill="#fc5210"/></g>
 <circle cx="187" cy="175" r="14" fill="#000" opacity=".19"/><circle cx="187" cy="173" r="13" fill="#22221f"/><circle cx="187" cy="173" r="10.4" fill="#333431" stroke="#595954"/><circle cx="187" cy="173" r="3" fill="#181916"/>
 <text id="reading" x="187" y="242" font-size="52" font-weight="600" letter-spacing="-2" fill="#1c1c19">${h>=10?h.toFixed(1):h.toFixed(2)}</text>
 <text x="187" y="263" font-size="12" letter-spacing="1.1" font-weight="500" fill="#595b55">× ALARM LEVEL</text>`;
  s.innerHTML = '<g text-anchor="middle" font-family="Arial,sans-serif">'+z+'</g>';
}

function chState(c, r, a) {
  if (live && syncPending) return ["empty", "HELD"];
  const g = a?holdG: r[C.top_group], low = r[C.armed] && r[C.soc]<+$("cRes").value+5;
  if (a && c.g === g) return c.crit?["c", "ADVISE LAND"]:["w", "ISOLATE REQ"];
  if (low && !c.crit && $("cShed").value.split(",").includes("cam") && c.k === "i_cam") return ["w", "SHED REQ"];
  if (r[C[c.k]]>c.lim) return c.crit?["c", "OVER LIMIT"]:["w", "LIMIT REQ"];
  return ["", "ON"];
}

function spark(i, c) {
  const s = $("sp"+i), t = rows[idx][C.t];
  let lo = idx;
  while (lo>0 && t-rows[lo-1][C.t]<=60)lo--;
  let low = Infinity, high = -Infinity;
  for (let j = lo; j<=idx; j++) {
    let v = rows[j][C[c.k]];
    low = Math.min(low, v);
    high = Math.max(high, v)
  }
  const top = Math.max(1.12*c.lim, high*1.08), mid = (low+high)/2, span = Math.max(c.max*.09, high-low);
  const y = v => absolute?30-Math.max(0, v)/top*28: 16-(v-mid)/span*25;
  if (!s.firstElementChild) {
    s.setAttribute("viewBox", "0 0 160 32");
    s.innerHTML = '<line x1="0" x2="160" stroke="#be4e25" stroke-dasharray="4 4" vector-effect="non-scaling-stroke"/><polyline fill="none" stroke-width="1.55" stroke-linejoin="round" vector-effect="non-scaling-stroke"/>';
  }
  const limit = s.firstElementChild, trace = s.lastElementChild;
  limit.style.display = absolute?'':'none';
  if (absolute) {
    limit.setAttribute('y1', y(c.lim));
    limit.setAttribute('y2', y(c.lim))
  }
  let points = '';
  for (let j = lo; j<=idx; j++)points += ((1+(rows[j][C.t]-t)/60)*160).toFixed(2)+','+y(rows[j][C[c.k]]).toFixed(2)+' ';
  trace.setAttribute('points', points);
  trace.setAttribute('stroke', s.closest('.ch').classList.contains('hot')?'#c93908':'#30342e');
  s.setAttribute('aria-label', c.n+' · last 60 s · limit '+c.lim+' A');
}

function sampleState(r) {
  const armed = !!r[C.armed];
  // The board owns the latch. Only raw alarms carry a current source and action.
  // A serial connection can start mid-episode with no known source.
  if (r[C.alarm]) {
    holdG = r[C.top_group];
    holdR = r[C.top_rule];
  } else if (!r[C.latched]) {
    holdG = holdR = -1;
  }
  const h = r[C.hybrid], a = r[C.latched], g = a?holdG: r[C.top_group],
  gn = D.groups[g]??"Source uncertain", caution = !a && h>0.6;
  const src = holdR === -2?"recent evidence":holdR>=0?`rule: ${D.rules[holdR]}`:"autoencoder";
  const sourceText = g<0?"Source uncertain · checking recent readings":`${gn} anomaly · ${src}`;
  const crit = ["ESC A", "ESC B", "FC rail", "ESC balance"].includes(gn);
  /* what the alarm asks for depends on the sub-system: only the camera is a sheddable output */
  const ACT = {"camera rail":"Isolation of the camera output requested.",
    "battery":"Pack anomaly. Advise landing.",
    "pack current":"Check the current sensor. The energy estimate may be wrong.",
    "telemetry rail":"Telemetry stays powered. Check the radio.",
    "board":"Check board temperature."};
  const act = crit?"Landing advised. Keep this channel powered.":ACT[gn];
  const detail = g<0?sourceText: `${sourceText}. ${act||""}`;
  if (r[C.armed] !== lastArmed && lastArmed !== -1)msg(r[C.t], 0, armed?"Vehicle armed · parameters locked":"Vehicle disarmed · parameters unlocked");
  if (r[C.alarm] && (!lastAlarm || g !== lastSource))msg(r[C.t], 2, detail);
  lastSource = r[C.alarm]?g: null;
  if (!a && lastAlarm)msg(r[C.t], 0, "Alarm cleared");
  if (caution && !lastCaution && !a)msg(r[C.t], 1, `Rising score · ${gn}`);
  lastAlarm = a;
  lastArmed = r[C.armed];
  lastCaution = caution;
  return {h, a, g, gn, caution, act, src, sourceText};
}

function render() {
  const r = rows[idx];
  if (!r) return;
  $("clock").textContent = fmtT(r[C.t])+"."+Math.floor(r[C.t]*10+1e-6)%10;
  $("scrub").value = r[C.t];
  if (!live) {
    const next = events.find(i => i>idx);
    $("nextEvent").disabled = next==null;
    $("nextEvent").textContent = next==null?"No more alerts":next && rows[next-1][C.alarm]?"Next change":"Next alert";
  }
  const cells = +$("cCells").value, soc = r[C.soc], res = +$("cRes").value;
  $("tSoc").textContent = soc.toFixed(0)+" %";
  $("pack").textContent = cells+"S · "+(r[C.v_pack]/cells).toFixed(2)+" V/cell";
  $("kV").innerHTML = r[C.v_pack].toFixed(2)+"<small> V</small>";
  $("kI").innerHTML = r[C.i_pack].toFixed(1)+"<small> A</small>";
  $("kP").innerHTML = (r[C.v_pack]*r[C.i_pack]/1000).toFixed(2)+"<small> kW</small>";
  $("kC").innerHTML = r[C.v_cell_min].toFixed(2)+"<small> V</small>";
  $("kR").innerHTML = r[C.r_pack_mohm].toFixed(0)+"<small> mΩ</small>";
  $("kT").innerHTML = r[C.armed] && r[C.t_rem_s]!=null?fmtT(r[C.t_rem_s]):"–";
  $("kB").innerHTML = r[C.t_board].toFixed(1)+"<small> °C</small>";
  $("kQ").innerHTML = (+$("cCap").value).toFixed(1)+"<small> Ah</small>";
  $("fill").style.width = `calc(${Math.max(0,Math.min(100,soc))}%)`;
  $("fill").style.background = soc<res+5?"var(--rd)":soc<30?"var(--am)":"var(--gr)";
  $("resv").style.left = res+"%";
  $("socT").textContent = soc.toFixed(1)+"%";
  const {h, a, g, gn, caution, act, src, sourceText}=sampleState(r);
  gauge(h, a);
  $("vR").textContent = r[C.rules].toFixed(2);
  $("vA").textContent = r[C.ae].toFixed(2);
  $("vH").textContent = h.toFixed(2);
  const st = $("stTxt");
  st.textContent = a?"WARNING":caution?"CAUTION":"NOMINAL";
  st.style.color = a?"var(--rd)":caution?"var(--am)":"var(--gr)";
  $("tHealth").textContent = st.textContent;
  $("tHealth").style.color = st.style.color;
  $("stSub").textContent = a?(r[C.alarm]?(g<0?sourceText: (holdR>=0?src+". ":holdR === -2?"Based on recent evidence. ":"")+(act || "")):`Last warning · ${g<0?"Source uncertain":gn}`):caution?`Score at ${(h*100).toFixed(0)} % of alarm level · most unusual: ${gn}.`:"No active fault detected.";
  const ge = r[C.group_err_pct];
  GL.forEach((_, i) => {
    const el = $("an"+i);
    el.className = "an"+(a && i === g?" w":caution && i === g?" c":"");
    $("ab"+i).style.width = (ge?ge[i]:0)+"%";
  });
  CH.forEach((c, i) => {
    const v = r[C[c.k]], [cl, tx] = chState(c, r, r[C.alarm]);
    $("v"+i).textContent = v.toFixed(2)+" A";
    const t = $("t"+i);
    const ch = t.parentNode;
    const focus = !(live && syncPending) && c.g === g?(r[C.alarm]?"alarm":caution?"watch":""):"";
    ch.classList.toggle("hot", focus === "alarm");
    if (focus) {
      ch.dataset.focus = focus;
      ch.title = (focus === "alarm"?"Estimated alarm source":"Elevated score · most unusual channel")+" · "+c.n;
      ch.setAttribute("role", "group");
      ch.setAttribute("aria-label", ch.title);
    } else if (ch.hasAttribute("data-focus")) {
      ch.removeAttribute("data-focus");
      ch.removeAttribute("title");
      ch.removeAttribute("aria-label");
      ch.removeAttribute("role");
    }
    t.className = "pill m "+cl;
    t.textContent = tx;
    spark(i, c);
  });
  const armed = !!r[C.armed];
  $("arm").textContent = armed?"ARMED":"DISARMED";
  $("arm").className = "m"+(armed?" on":"");
  const locked = armed || (live && syncPending);
  $("pbody").querySelectorAll("input,select").forEach(e => e.disabled = locked);
  $("apply").disabled = locked;
  $("lock").textContent = armed?"LOCKED · ARMED":"UNLOCKED · DISARMED";
  $("lock").className = "m "+(armed?"l":"u");
  if (live && syncPending) {
    $("lock").textContent = "LOCKED · DATA HELD";
    $("lock").className = "m l";
    $("link").textContent = writer?"DATA HELD":"NO DATA";
    if (a)$("stSub").textContent = "Last warning · telemetry held.";
    if (!a) {
      $("stTxt").textContent = $("tHealth").textContent = "WAITING";
      $("stTxt").style.color = $("tHealth").style.color = "var(--am)";
      $("stSub").textContent = "Last reading held. Waiting for valid telemetry.";
    }
  }
  playhead();
  extras();
}

function draw() {
  const s = $("chart"), w = s.clientWidth || 700, h = s.clientHeight || 170, pl = 36, pb = 22, n = rows.length;
  if (n<2) {
    s.innerHTML = "";
    return;
  }
  const from = rows[0][C.t], until = rows[n-1][C.t], span = Math.max(.1, until-from);
  const timeX = t => pl+((t-from)/span)*(w-pl-10), X = k => timeX(rows[k][C.t]), cap = 3, Y = v => 10+(1-Math.min(v, cap)/cap)*(h-10-pb);
  let al = "", st = null;
  rows.forEach((r, k) => {
    if (r[C.alarm] && st === null)st = k;
    if ((!r[C.alarm] || k === n-1) && st !== null) {
      al += `<rect x="${X(st)}" y="10" width="${Math.max(1,X(k)-X(st))}" height="${h-10-pb}" fill="#ff7b41" opacity=".18"/>`;
      st = null;
    }});
  const line = (col, clr) => `<polyline fill="none" stroke="${clr}" stroke-width="1.8" stroke-linejoin="round" points="${rows.map((r,k)=>X(k).toFixed(1)+","+Y(r[C[col]]).toFixed(1)).join(" ")}"/>`;
  let ax = "";
  [0, 1, 2, 3].forEach(v => {
    ax += `<line x1="${pl}" x2="${w-10}" y1="${Y(v)}" y2="${Y(v)}" stroke="#39413a"/><text x="${pl-8}" y="${Y(v)+4}" text-anchor="end" font-size="11" font-family="Consolas,monospace" fill="#adb9ac" font-family="B612 Mono, ui-monospace, monospace">${v}${v===3?"+":""}</text>`;
  });
  const step = span>300?(w<460?120: 60):(w<460?60: 30);
  for (let t = Math.ceil(from/step)*step; t<until; t += step)ax += `<text x="${timeX(t)}" y="${h-5}" text-anchor="middle" font-size="11" font-family="Consolas,monospace" fill="#adb9ac" font-family="B612 Mono, ui-monospace, monospace">${fmtT(t)}</text>`;
  const on = fl && fl.onset!=null && fl.onset<=until?`<line x1="${timeX(fl.onset)}" x2="${timeX(fl.onset)}" y1="10" y2="${h-pb}" stroke="#adb9ac" stroke-dasharray="2 3"/><text x="${timeX(fl.onset)-5}" text-anchor="end" y="24" font-size="11" font-family="Consolas,monospace" fill="#adb9ac">Fault onset</text>`:"";
  s.setAttribute("viewBox", `0 0 ${w} ${h}`);
  let mesh = "";
  for (let i = pl; i<w-10; i += 10)mesh += '<path d="M'+i+' 10V'+(h-pb)+'" stroke="#849282" stroke-width=".8" stroke-opacity=".44" stroke-dasharray="1 8"/>';
  s.innerHTML = mesh+ax+al+`<line x1="${pl}" x2="${w-10}" y1="${Y(1)}" y2="${Y(1)}" stroke="#bdc8d0" stroke-dasharray="3 5" stroke-opacity=".7"/>`+on+line("rules", "var(--cy)")+line("ae", "var(--am)")+line("hybrid", "var(--comp)")+`<line id="ph" y1="10" y2="${h-pb}" stroke="#ff702f" stroke-width="2"/>`;
  playhead();
}

function playhead() {
  const p = document.getElementById("ph"), w = $("chart").clientWidth || 700, n = rows.length;
  if (p && n>1) {
    const x = 36+(rows[idx][C.t]-rows[0][C.t])/Math.max(.1, rows[n-1][C.t]-rows[0][C.t])*(w-46);
    p.setAttribute("x1", x);
    p.setAttribute("x2", x);
  }}

function seek(t) {
  if (live || !rows.length) return;
  t = Math.min(Math.max(0, t), rows.at(-1)[C.t]);
  idx = 0;
  holdG = holdR = -1;
  lastArmed = -1;
  lastAlarm = 0;
  lastCaution = 0;
  lastSource = null;
  deferMessages = true;
  msgs = [];
  msg(0, 0, `Replay loaded: ${fl.title} · ${fl.cap_ah} Ah pack · ${fl.mass} kg`);
  while (idx+1<rows.length && rows[idx+1][C.t]<=t) {
    sampleState(rows[idx]);
    idx++}
  acc = t-rows[idx][C.t];
  render();
  deferMessages = false;
  paintLog();
}
$("chart").addEventListener("click", e => {
  if (live || rows.length<2) return;
  const b = $("chart").getBoundingClientRect();
  seek(Math.max(0, Math.min(1, (e.clientX-b.left-36)/(b.width-46)))*rows.at(-1)[C.t]);
});
const ro = new ResizeObserver(() => {
  draw();
  if (rows.length)render();
});
ro.observe($("chart"));
let prev = performance.now();

function tick(now) {
  const dt = Math.max(0, Math.min((now-prev)/1000, .25));
  prev = now;
  if (!live && playing && fl) {
    acc += dt*(+$("speed").value);
    while (idx+1<rows.length && acc>=rows[idx+1][C.t]-rows[idx][C.t]) {
      acc -= rows[idx+1][C.t]-rows[idx][C.t];
      idx++;
      if (idx+1<rows.length && acc>=rows[idx+1][C.t]-rows[idx][C.t])sampleState(rows[idx]);
      else render();
    }
    if (idx === rows.length-1) {
      playing = false;
      $("play").textContent = "▶";
    }
  }
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);
$("flight").onchange = e => {
  loadFlight(+e.target.value);
  playing = true;
  $("play").textContent = "❚❚";
};
$("play").onclick = () => {
  if (idx>=rows.length-1)seek(0);
  playing = !playing;
  $("play").textContent = playing?"❚❚":"▶";
};
$("scrub").oninput = e => seek(+e.target.value);
$("nextEvent").onclick = () => {
  const next = events.find(i => i>idx);
  if (next==null) return;
  playing = false;
  $("play").textContent = "▶";
  seek(rows[next][C.t]);
};
["cShed", "cRes", "cCells", "cCap"].forEach(id => $(id).addEventListener("change", render));

function cfgLine() {
  const v = id => $(id).value;
  return `C,${v("cCells")},${v("cCap")},${v("cCam")},${v("cCamI")},${v("cTelI")},${v("cShed").replace(",","|")},${v("cRes")}`;
}

function clampAll() {
  const bad = [];
  P.filter(p => p.t === "num").forEach(p => {
    const i = $(p.id), x = +i.value;
    if (!(x>=p.min && x<=p.max)) {
      bad.push(p.n);
      i.value = Math.min(p.max, Math.max(p.min, isFinite(x)?x: p.min));
    }});
  return bad;
}
$("pbody").addEventListener("input", () => {
  $("cmd").textContent = cfgLine();
});
$("apply").onclick = async() => {
  // Recheck freshness in case a background tab delayed the timeout callback.
  if (live && (!writer || syncPending || !rows[idx] || rows[idx][C.armed])) return;
  if (live && performance.now() - lastReadingAt >= TELEMETRY_TIMEOUT_MS) {
    onTelemetryTimeout();
    return;
  }
  const bad = clampAll();
  $("cmd").textContent = cfgLine();
  if (bad.length) {
    $("cfgMsg").textContent = "Out of range, brought back: "+bad.join(", ")+". Check and write again.";
    return;
  }
  if (live && writer) {
    await writer.write(new TextEncoder().encode(cfgLine()+"\n"));
    $("cfgMsg").textContent = "Sent. Waiting for the board to acknowledge.";
    msg(rows.length?rows[idx][C.t]:0, 0, "Parameters sent");
  }
  else{
    $("cfgMsg").textContent = "Replay mode: this is the line that would be sent.";
  }};
let port = null, writer = null;
// Ten missed 100 ms windows. Use browser time, independent of the board clock.
const TELEMETRY_TIMEOUT_MS = 1000;
let telemetryTimer = null, lastReadingAt = -Infinity;

function stopTelemetryTimer() {
  clearTimeout(telemetryTimer);
  telemetryTimer = null;
  lastReadingAt = -Infinity;
}

function holdTelemetry(message) {
  stopTelemetryTimer();
  syncPending = true;
  $("liveMsg").textContent = message;
  $("apply").disabled = true;
  if (rows.length) {
    render();
  } else {
    $("link").textContent = "NO DATA";
    $("stSub").textContent = message;
  }
}

function onTelemetryTimeout() {
  if (!live || !writer) return;
  holdTelemetry(rows.length ? "Telemetry timeout · last reading held." : "Telemetry timeout · no reading received.");
}

function waitForTelemetry() {
  clearTimeout(telemetryTimer);
  telemetryTimer = setTimeout(onTelemetryTimeout, TELEMETRY_TIMEOUT_MS);
}

function setMode(l) {
  if (l === live) return;
  stopTelemetryTimer();
  live = l;
  syncPending = l;
  lastDraw = -Infinity;
  $("mDemo").setAttribute("aria-pressed", !l);
  $("mLive").setAttribute("aria-pressed", l);
  $("bar").style.display = l?"none":"flex";
  $("live").style.display = l?"flex":"none";
  $("link").textContent = l?"SERIAL":"REPLAY";
  if (l) {
    $("cfgMsg").textContent = "";
    rows = [];
    idx = 0;
    msgs = [];
    holdG = holdR = -1;
    lastSource = null;
    lastAlarm = lastCaution = 0;
    lastArmed = -1;
    $("nMsg").textContent = "0";
    $("stTxt").textContent = $("tHealth").textContent = "WAITING";
    $("stSub").textContent = "Waiting for data from the board.";
    $("gauge").innerHTML = "";
    $("apply").disabled = true;
    $("lock").textContent = "LOCKED · NO DATA";
    $("lock").className = "m l";
    $("pbody").querySelectorAll("input,select").forEach(e => e.disabled = true);
    $("stTxt").style.color = $("tHealth").style.color = "var(--mut)";
    $("arm").className = "m";
    $("arm").textContent = "–";
    $("fill").style.width = "0";
    ["clock", "tSoc", "pack", "kV", "kI", "kP", "kC", "kR", "kT", "kB", "kQ", "socT", "vR", "vA", "vH"].forEach(id => $(id).textContent = "–");
    CH.forEach((_, i) => {
      $("v"+i).removeAttribute("title");
      $("t"+i).removeAttribute("title");
      $("v"+i).textContent = "–";
      $("sp"+i).innerHTML = "";
    });
    GL.forEach((_, i) => {
      $("an"+i).removeAttribute("title");
      $("an"+i).className = "an";
      $("ab"+i).style.width = "0%";
    });
    CH.forEach((_, i) => {
      $("t"+i).className = "pill m";
      const ch = $("t"+i).parentNode;
      ch.classList.remove("hot");
      ch.removeAttribute("data-focus");
      ch.removeAttribute("title");
      ch.removeAttribute("aria-label");
      ch.removeAttribute("role");
      $("t"+i).textContent = "–";
    });
    $("log").innerHTML = "";
    fl = {onset: null};
    if (writer) {
      $("liveMsg").textContent = "Waiting for telemetry.";
      waitForTelemetry();
    }
    draw();
  } else{
    $("cfgMsg").textContent = "";
    loadFlight(+$("flight").value)
  }
  extras();
}
$("mDemo").onclick = () => setMode(false);
$("mLive").onclick = () => setMode(true);
$("connect").onclick = async() => {
  if (!("serial" in navigator)) {
    $("liveMsg").textContent = "No Web Serial in this browser or frame. Open this file in Chrome or Edge.";
    return;
  }
  let rd;
  $("connect").disabled = true;
  try{
    port = await navigator.serial.requestPort();
    await port.open({baudRate: +$("baud").value});
    writer = port.writable.getWriter();
    holdG = holdR = -1;
    lastSource = null;
    if (live) {
      $("liveMsg").textContent = "Waiting for telemetry.";
      waitForTelemetry();
    }
    rd = port.readable.pipeThrough(new TextDecoderStream()).getReader();
    let buf = "";
    for (;;) {
      const{value, done}=await rd.read();
      if (done) break;
      buf += value;
      let k;
      while ((k = buf.indexOf("\n"))>=0) {
        const ln = buf.slice(0, k).trim();
        buf = buf.slice(k+1);
        if (ln.startsWith("A,")) {
          $("cfgMsg").textContent = ln === "A,ok"?"Board accepted the parameters.":"Board refused: "+ln.slice(5);
          continue;
        }
        if (!live) continue;
        if (["T,waiting", "T,missing", "T,invalid"].includes(ln)) {
          holdTelemetry(ln === "T,waiting" ? "Waiting for matching motor commands." : "Command data unavailable.");
          continue;
        }
        const fields = ln.split(","), q = fields.map(Number), ng = D.groups.length;
        if (q.length !== D.cols.length-1+ng || fields.some(x => !x.trim()) || !q.every(Number.isFinite)) continue;
        if (![0, 1].includes(q[C.alarm]) || ![0, 1].includes(q[C.armed]) || ![0, 1].includes(q[C.latched]) || (q[C.alarm] && !q[C.latched]) || !Number.isInteger(q[C.top_group]) || q[C.top_group]<-1 || q[C.top_group]>=ng || !Number.isInteger(q[C.top_rule]) || q[C.top_rule]<-2 || q[C.top_rule]>=D.rules.length) continue;
        // Only a validated numeric sample can restore the link or extend its deadline.
        lastReadingAt = performance.now();
        waitForTelemetry();
        syncPending = false;
        $("link").textContent = "SERIAL ●";
        $("liveMsg").textContent = "Connected.";
        if (rows.length && q[C.t]<rows.at(-1)[C.t]) {
          rows = [];
          lastDraw = -Infinity;
          lastSource = null;
          lastAlarm = lastCaution = 0;
          lastArmed = -1;
          holdG = holdR = -1;
        }
        const p = q.slice(0, q.length-ng);
        p.push(q.slice(q.length-ng));
        rows.push(p);
        if (rows.length>3600)rows.shift();
        idx = rows.length-1;
        if (p[C.t]-lastDraw>=1) {
          draw();
          lastDraw = p[C.t];
        }
        render();
      }}
    $("liveMsg").textContent = "Connection closed.";
  } catch (e) {
    $("liveMsg").textContent = "Serial connection: "+e.message;
  }
  finally{
    if (live) {
      holdTelemetry($("liveMsg").textContent);
      $("link").textContent = "NO DATA";
      $("foot").textContent = "Connection closed";
    }
    rd?.releaseLock();
    writer?.releaseLock();
    writer = null;
    if (port)await port.close().catch (() => {
    });
    port = null;
    $("connect").disabled = false;
  }
};

const mint = '#dbdfd6', blue = '#8eb7ff', coral = '#ff925b', light = '#eef2f5', dim = '#a6b1bc', line = '#495048', mono = 'Consolas,monospace';
const names = ['Battery pack', 'Pack current', 'ESC A', 'ESC B', 'ESC balance', 'Flight controller', 'Telemetry', 'Camera', 'PMDU board'];
const branches = CH.map(c => [c.g, C[c.k]]);
const label = (x, y, t, size = 13, c = dim, anchor = 'start', font = mono, w = 400) => `<text x="${x}" y="${y}" font-family="${font}" font-size="${size}" text-anchor="${anchor}" fill="${c}" font-weight="${w}">${t}</text>`;
const path = (d, c, w = 1, more = '') => `<path d="${d}" fill="none" stroke="${c}" stroke-width="${w}" ${more}/>`;
const box = (x, y, w, h, r, fill, stroke = 'none') => `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${fill}" stroke="${stroke}"/>`;
const dot = (x, y, c, r = 3) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${c}"/>`;
const rep = (n, fn) => Array.from({length: n}, (_, i) => fn(i)).join('');
const time = (t, tenth = true) => {
  let k = Math.round(t*10);
  return String(Math.floor(k/600)).padStart(2, '0')+':'+String(Math.floor(k/10)%60).padStart(2, '0')+(tenth?'.'+k%10: '')
};

function map(r, g) {
  let bat = g === 0 || g === 1?coral: mint, hub = g === 8?coral: mint;
  let s = label(28, 35, '01   INPUT', 12)+label(294, 35, '02   UNIT', 12)+label(484, 35, '03   OUTPUTS', 12)+label(767, 35, 'LAST 30 S', 12, dim, 'end');
  s += path('M191 152H282', bat, 1.6)+dot(191, 152, bat)+dot(282, 152, bat)+path('M229 147l5 5-5 5', bat, 1.6);
  s += box(28, 71, 162, 162, 8, '#292e29', g === 0 || g === 1?coral: line)+label(44, 97, $('cCells').value+'S  /  '+(+$('cCap').value).toFixed(1)+' Ah', 13);
  s += label(44, 140, r[C.soc].toFixed(1)+'%', 33, bat, 'start', mono, 500)+rep(18, i => box(45+7.3*i, 155, 5.3, 13, 1, i<Math.round(r[C.soc]*.18)?bat: '#35424b'));
  s += label(44, 193, 'Voltage', 14, dim, 'start', 'Segoe UI,Arial')+label(175, 193, r[C.v_pack].toFixed(2)+' V', 15, light, 'end')+label(44, 216, 'Current', 14, dim, 'start', 'Segoe UI,Arial')+label(175, 216, r[C.i_pack].toFixed(1)+' A', 15, light, 'end');
  s += label(109, 258, 'BATTERY PACK', 12, dim, 'middle');
  s += rep(14, i => box(287+6*i, 92, 3, 10, 1, '#53646b')+box(287+6*i, 202, 3, 10, 1, '#53646b'))+rep(15, i => box(269, 108+6*i, 11, 3, 1, '#53646b')+box(376, 108+6*i, 11, 3, 1, '#53646b'));
  s += box(277, 101, 102, 102, 7, '#202a2f', hub)+box(283, 107, 90, 90, 4, '#192228', '#3d4f56')+dot(292, 116, hub, 2)+label(328, 151, 'PMDU', 19, light, 'middle', 'Arial', 700)+label(328, 172, r[C.t_board].toFixed(1)+' °C', 13, dim, 'middle');
  let lo = idx;
  while (lo>0 && rows[lo-1][C.t]>=r[C.t]-30)lo--;
  branches.forEach(([group, col], i) => {
    let y = 67+i*45, start = 116+i*18, hot = g === group || (g === 4 && i<2), c = hot?coral: '#8c9a91', x = 403+10*Math.min(i, 4-i);
    s += path('M380 '+start+'H'+x+'L'+(x+Math.abs(y-start))+' '+y+'H482', c, hot?2.5: 1.4)+dot(384, start, c, 2.4)+dot(482, y, c, 3.2);
    s += box(493, y-18, 285, 36, 5, hot?'#332621':'#292e29', hot?coral: line);
    const v = r[col].toFixed(2)+' A';
    s += label(506, y+5, names[group], 14, hot?coral: light, 'start', 'Segoe UI,Arial', 600)+label(686, y+5, v, 15, hot?coral: light, 'end');
    let seg = rows.slice(lo, idx+1), vs = seg.map(a => a[col]), mn = Math.min(...vs), mx = Math.max(...vs), amp = Math.max(.2, mx-mn);
    s += path(seg.map((a, j) => (j?'L':'M')+(766-(r[C.t]-a[0])*2.18).toFixed(1)+' '+(y+8-16*(a[col]-mn)/amp).toFixed(1)).join(' '), hot?coral: mint, 1.35);
  });
  $('map').innerHTML = s;
}
const stateNames = ["Battery", "Pack current", "ESC A", "ESC B", "ESC balance", "FC rail", "Telemetry", "Camera", "Board"];
let absolute = false;

function detail() {
  const r = rows[idx], active = !!r && $("stTxt").textContent === "WARNING";
  $("wiring").hidden = !r;
  if (!r) {
    $("facts").textContent = "No telemetry received.";
    $("breakdown").replaceChildren();
    return}
  const flightInfo = live?"Serial · "+$("link").textContent: "Flight "+String(+$("flight").value+1).padStart(2, "0")+"/07 · Seed "+fl.seed+" · "+fl.mass+" kg";
  const alarm = live && syncPending?"Last sample · data held":active?(r[C.alarm]?"Active alarm":"Last warning · held by board"):"No active alarm";
  $("facts").textContent = flightInfo+" · "+$("clock").textContent+" · "+alarm;
  map(r, active?holdG: -1);
  $("explain").textContent = (active?(holdG>=0?"Estimated source · "+stateNames[holdG]:"Source uncertain"):"Subsystem evidence")+"   /   "+$("basis").textContent;
  const ge = r[C.group_err_pct];
  $("breakdown").innerHTML = stateNames.map((n, i) => '<div class="'+(active && i === holdG?'selected':'')+'"><b>'+ge[i]+'%</b>'+n+'<i style="width:'+Math.min(100, Math.max(0, ge[i]))+'%"></i></div>').join("");
}

function notes() {
  $("limits").setAttribute("aria-pressed", absolute);
  $("channelNote").textContent = absolute?"Dashed line = limit · ON = requested state":"Auto scale · ON = requested state";
}
$("limits").onclick = () => {
  absolute = !absolute;
  notes();
  if (live && syncPending)$("channelNote").textContent = rows.length?"Data held · last received readings":"Awaiting serial data";
  if (rows[idx])CH.forEach((c, i) => spark(i, c))
};
notes();

function moreInfo(r) {
  if (live && syncPending)$("channelNote").textContent = r?"Data held · last received readings":"Awaiting serial data";
  else notes();
  $("elapsed").textContent = $("clock").textContent;
  $("tSoc").textContent = r?r[C.soc].toFixed(1)+"%":"–";
  $("reserve").textContent = $("cRes").value+"%";
  $("seed").textContent = live?"":"· Seed "+fl.seed;
  document.body.dataset.held = String(live && syncPending);
  $("ann").title = "Relative autoencoder error. Orange identifies the estimated source. No highlight means no active estimate.";
  $("chart").style.cursor = live?"default":"crosshair";
  document.querySelector(".chartKey span").textContent = live?"Serial feed":"Click to seek";
  if (!r) {
    $("explain").textContent = "Waiting for telemetry.";
    $("probe").hidden = true;
    $("pack").removeAttribute("title");
    $("pack").removeAttribute("aria-label");
    CH.forEach((c, i) => {
      $("t"+i).classList.add("empty");
      $("lim"+i).textContent = "";
    });
    $("sub4").textContent = $("cCam").value+" V rail";
  } else{
    CH.forEach((c, i) => {
      $("lim"+i).textContent = "Max "+c.lim+" A";
      $("v"+i).title = "Measured "+r[C[c.k]].toFixed(2)+" A · Display limit "+c.lim+" A";
      $("t"+i).title = live && syncPending?"Last sample held":"Advisory output request, not confirmed switch position";
    });
    GL.forEach((g, i) => {
      $("an"+i).title = stateNames[i]+"  ·  "+r[C.group_err_pct][i]+"% relative AI error";
    });
  }
  if ($("evidence").open)detail()
}

function extras() {
  const r = rows[idx];
  $("modeNote").title = live?"Serial readings":"Replay of a simulated S1000 flight";
  $("selector").hidden = live;
  if (live)$("probe").hidden = true;
  const first = live || fl?.onset==null?null: events.find(k => rows[k][C.t]>=fl.onset);
  $("stamp").textContent = first==null?"":"First alert · +"+(rows[first][C.t]-fl.onset).toFixed(1)+" s";
  $("modeNote").textContent = live?"Web Serial":"Simulated flight · S1000";
  $("foot").textContent = live?(r?"Telemetry · "+$("clock").textContent: "Awaiting telemetry"):"INT8 C reference";
  $("meta").textContent = live?"":String(+$("flight").value+1).padStart(2, "0");
  $("latest").textContent = msgs.length?fmtT(msgs[0][0])+"."+Math.floor(msgs[0][0]*10+1e-6)%10+"   ·   "+msgs[0][2]:"No messages";
  const status = $("stTxt").textContent;
  document.body.dataset.health = status;
  const mode = status === "WARNING"?(live && syncPending?"held":r?.[C.alarm]?"active":"retained"):"normal";
  document.body.dataset.alert = mode;
  const message = mode === "held"?"Telemetry held. Last warning.":mode === "retained"?"Last warning. Alarm has cleared.":status === "WAITING"?"Waiting for telemetry.":status;
  $("stTxt").setAttribute("aria-label", message);
  $("stTxt").title = message;
  const hot = status === "WARNING", name = hot?(D.groups[holdG] || "Uncertain"):status === "CAUTION"?"Elevated":status === "WAITING"?"Waiting":"Nominal";
  $("group").textContent = name.charAt(0).toUpperCase()+name.slice(1);
  $("explain").textContent = (hot?"Last estimate: "+name+". ":"")+"Bars show the current sample.";
  if (!r) {
    moreInfo(null);
    $("group").textContent = "No data";
    $("basis").textContent = "Waiting";
    $("fill").style.width = "0";
    $("resv").hidden = true;
    $("tape").removeAttribute("aria-valuenow");
    return}
  $("resv").hidden = false;
  $("pack").title = "Minimum pack voltage / cells: "+$("kC").textContent;
  $("pack").setAttribute("aria-label", $("pack").textContent+" · "+$("pack").title);
  $("socT").style.color = $("fill").style.background;
  $("tape").setAttribute("aria-valuenow", r[C.soc]);
  $("tape").title = "Reserve at "+$("cRes").value+"%";
  $("basis").textContent = live && syncPending?"Data held":r[C.alarm]?(r[C.top_group]<0?"Uncertain":r[C.top_rule] === -1?"Autoencoder":r[C.top_rule] === -2?"Recent evidence":"Physics rules"):$("stTxt").textContent === "WARNING"?"Last alert":"Hybrid";
  if (!(live && syncPending) && r[C.alarm] && holdR>=0)$("basis").textContent = "Physics rules";
  if (!live)$("total").textContent = fmtT(rows.at(-1)[C.t])+"."+Math.round(rows.at(-1)[C.t]*10)%10;
  moreInfo(r);
}
$("chart").addEventListener("pointermove", e => {
  if (live || !rows.length) return;
  const b = $("chart").getBoundingClientRect(), probe = $("probe"), x = e.clientX-b.left;
  if (x<36 || x>b.width-10) {
    probe.hidden = true;
    return}
  let t = (x-36)/(b.width-46)*rows.at(-1)[C.t];
  let r = rows.reduce((a, n) => Math.abs(n[C.t]-t)<Math.abs(a[C.t]-t)?n: a);
  probe.hidden = false;
  probe.style.left = 36+r[C.t]/rows.at(-1)[C.t]*(b.width-46)+"px";
  probe.firstChild.style.left = x>b.width/2?"-142px":"8px";
  probe.firstChild.textContent = fmtT(r[C.t])+"."+Math.round(r[C.t]*10)%10+"\nRules    "+r[C.rules].toFixed(2)+"\nAE       "+r[C.ae].toFixed(2)+"\nHybrid   "+r[C.hybrid].toFixed(2);
});
$("chart").addEventListener("pointerleave", () => $("probe").hidden = true);
$("more").onclick = () => {
  detail();
  $("evidence").showModal()
};
$("closeE").onclick = () => $("evidence").close();
$("back").onclick = () => {
  const k = events.findLast(j => j<idx);
  playing = false;
  $("play").textContent = "▶";
  seek(k==null?0: rows[k][C.t]);
};
$("settings").onclick = () => $("params").showModal();
$("close").onclick = () => $("params").close();
$("params").addEventListener("click", e => {
  if (e.target === $("params") && !e.target.matches(':hover'))e.target.close()
});
const updatePlay = () => {
  $("play").classList.toggle("running", playing);
  $("play").setAttribute("aria-label", playing?"Pause":"Play")
};
new MutationObserver(updatePlay).observe($("play"), {childList: true});
$("scrub").addEventListener('input', () => {
  playing = false;
  $("play").textContent = "▶"});
$("scrub").addEventListener('pointerdown', () => {
  playing = false;
  $("play").textContent = "▶"});
$("chart").addEventListener("click", () => {
  if (!live) {
    playing = false;
    $("play").textContent = "▶"}});
// Open paused at the first warning in the ESC example.
loadFlight(1);
playing = false;
$("play").textContent = "▶";
if (events.length)seek(rows[events[0]][C.t]);
updatePlay();
