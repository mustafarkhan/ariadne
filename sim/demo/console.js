// Operator console. makeConsole(root) draws one state record at a time (see Demo.tick in demo_nodes.py).
// The live page feeds it from the robot; the replay page feeds it from a recorded run.
function makeConsole(root) {
  const STEPS = [["NOMINAL", "Operator driving"], ["STOPPING", "Stopping"], ["HOLDING", "Waiting for link"],
    ["RETURNING", "Driving home"], ["HOLD_SAFE", "Holding safe"]];
  const LAYERS = [["walls", "Laser map", "#d5dde3"], ["cost", "Nav2 costmap", "#a8508f"], ["plan", "Nav2 plan", "#7ddba3"],
    ["est", "Ariadne's position", "#7cc4ff"], ["true", "True path (simulator)", "#ffffff"]];
  root.classList.add("con");
  root.innerHTML = `
    <div class="box cam"><div class="view"></div><div class="cams"></div><span class="sim">Gazebo simulation</span></div>
    <div class="box map"><canvas role="img" aria-label="Map built from the laser scanner, with the robot's estimated and true path"></canvas>
      <div class="key">${LAYERS.map(l => `<label><input type="checkbox" data-l="${l[0]}" checked><i style="background:${l[2]}"></i>${l[1]}</label>`).join("")}</div></div>
    <div class="box wide steps">${STEPS.map(s => `<div data-m="${s[0]}">${s[1]}<small></small></div>`).join("")}</div>
    <div class="box wide nums">
      <div><span>Radio link</span><b data-n="link"></b></div><div><span>Fake GNSS refused (1 Hz)</span><b data-n="rej"></b></div>
      <div><span>Own uncertainty (1σ)</span><b data-n="std"></b><div class="bar"><i></i></div></div>
      <div><span>Real position error</span><b data-n="err"></b></div><div><span>Distance to entry</span><b data-n="home"></b></div>
      <div><span>Speed</span><b data-n="v"></b></div></div>
    <div class="box wide ctl" style="background:none"></div>
    <div class="box log" tabindex="0"><h3>Events</h3><div></div></div>
    <div class="box ros" tabindex="0"><table><thead><tr><th>ROS 2 topic</th><th>messages/s</th></tr></thead><tbody></tbody></table></div>`;
  const $ = s => root.querySelector(s), cv = $("canvas"), show = {};
  let S;
  const reset = () => { S = {walls: new Map(), est: [], tru: [], fakes: [], r: null, t0: null, plan: [], route: [], cost: null, scan: null};
    $(".log div").textContent = ""; };
  reset();
  root.querySelectorAll("[data-l]").forEach(c => { show[c.dataset.l] = true; c.onchange = () => { show[c.dataset.l] = c.checked; draw(); }; });
  const set = (k, v, cls) => { const e = $(`[data-n=${k}]`); if (e.textContent !== v) e.textContent = v; e.className = cls || ""; };
  const clock = t => { const s = Math.max(0, Math.round(t - S.t0)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; };

  function apply(r) {  // take in one record; does not draw
    if (S.t0 === null) S.t0 = r.t;
    const last = S.r; S.r = r;
    S.est.push(r.est); S.tru.push(r.true);
    if (r.scan) {
      S.scan = r.scan;
      if (!last || Math.abs(r.est[2] - last.est[2]) < 0.04) {  // walls smear while turning fast
        const [x, y, a] = r.est, n = r.scan.length;
        for (let i = 0; i < n; i++) {
          const d = r.scan[i] / 100; if (!d || d > 9) continue;
          const b = a - Math.PI + i * 2 * (2 * Math.PI / 359);
          const px = x + .12 * Math.cos(a) + d * Math.cos(b), py = y + .12 * Math.sin(a) + d * Math.sin(b);
          const k = Math.round(px * 10) + "," + Math.round(py * 10), w = S.walls.get(k);
          w ? w[2]++ : S.walls.set(k, [px, py, 1]);
        }
      }
    }
    for (const k of ["plan", "route", "cost"]) if (r[k]) S[k] = r[k];
    if (r.mode !== "RETURNING") { S.plan = []; }
    if (r.fake && (!last || !last.fake || last.fake[1] !== r.fake[1])) S.fakes.push(r.fake);
    for (const [t, kind, text] of r.ev || []) {
      const p = document.createElement("p"), a = document.createElement("time");
      a.textContent = clock(t); p.append(a, sentence(kind, text)); $(".log div").prepend(p);
    }
  }
  const SAY = {NOMINAL: "Operator in control", STOPPING: "Link lost, stopping", HOLDING: "Stopped, waiting for the link",
    RETURNING: "Nobody answered: driving home along its own trail", HOLD_SAFE: "Holding safe"};
  function sentence(kind, text) {
    if (kind !== "mode") return text;
    const i = text.indexOf(": "), m = text.slice(0, i), why = text.slice(i + 2);
    return m === "HOLD_SAFE" ? `Holding safe: ${why}` : SAY[m] || text;
  }

  function draw() {
    const r = S.r; if (!r) return;
    root.querySelectorAll("[data-m]").forEach(e => { const on = e.dataset.m === r.mode; e.className = on ? "on" : "";
      e.lastElementChild.textContent = on && r.mode === "HOLD_SAFE" ? r.why : ""; });
    set("link", r.link ? "Up" : "Lost", r.link ? "good" : "bad"); set("rej", r.sent ? `${r.rej} of ${r.sent}` : "none sent");
    set("std", r.std.toFixed(2) + " m"); $(".nums .bar i").style.width = Math.min(100, 100 * r.std / r.limit) + "%";
    $(".nums .bar").title = `Return allowed up to ${r.limit} m`;
    set("err", Math.hypot(r.est[0] - r.true[0], r.est[1] - r.true[1]).toFixed(2) + " m");
    set("home", Math.hypot(r.true[0], r.true[1]).toFixed(1) + " m"); set("v", Math.abs(r.v).toFixed(1) + " m/s");
    const rows = Object.entries(r.hz || {}); const tb = $(".ros tbody");
    if (rows.length && tb.dataset.t !== JSON.stringify(rows)) { tb.dataset.t = JSON.stringify(rows); tb.textContent = "";
      for (const [k, v] of rows) { const tr = tb.insertRow(); tr.insertCell().textContent = k; tr.insertCell().textContent = v.toFixed(v < 10 ? 1 : 0); } }
    map(r);
  }

  function map(r) {
    const W = cv.clientWidth, H = cv.clientHeight, q = devicePixelRatio || 1; if (!W) return;
    if (cv.width !== Math.round(W * q)) cv.width = Math.round(W * q); if (cv.height !== Math.round(H * q)) cv.height = Math.round(H * q);
    const g = cv.getContext("2d"); g.setTransform(q, 0, 0, q, 0, 0); g.clearRect(0, 0, W, H);
    let x0 = -3, x1 = 8, y0 = -4, y1 = 4;
    for (const p of S.est) { x0 = Math.min(x0, p[0] - 4); x1 = Math.max(x1, p[0] + 5); y0 = Math.min(y0, p[1] - 4); y1 = Math.max(y1, p[1] + 4); }
    const foot = 64, k = Math.min(W / (x1 - x0), (H - foot - 8) / (y1 - y0)), cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    const X = x => W / 2 + (x - cx) * k, Y = y => (H - foot + 8) / 2 - (y - cy) * k;
    const line = (ps, col, w, dash) => { g.strokeStyle = col; g.lineWidth = w; g.setLineDash(dash || []); g.beginPath();
      ps.forEach((p, i) => i ? g.lineTo(X(p[0]), Y(p[1])) : g.moveTo(X(p[0]), Y(p[1]))); g.stroke(); g.setLineDash([]); };
    if (show.cost && S.cost && r.mode === "RETURNING") {
      const c = S.cost, s = c.res * k + .6; g.save(); g.translate(X(c.x), Y(c.y)); g.rotate(-c.a);
      for (let i = 0; i < c.d.length; i++) { const v = +c.d[i]; if (!v) continue; g.fillStyle = ["", "#6c4a8455", "#a8508f88", "#e0709dcc"][v];
        g.fillRect((i % c.n) * c.res * k, -(Math.floor(i / c.n) + 1) * c.res * k, s, s); } g.restore(); }
    if (show.walls) { g.fillStyle = "#d5dde3"; const s = Math.max(1.4, .1 * k); for (const [x, y, n] of S.walls.values()) { g.globalAlpha = Math.min(1, .25 + n * .12); g.fillRect(X(x) - s / 2, Y(y) - s / 2, s, s); } g.globalAlpha = 1; }
    if (show.true) line(S.tru, "#ffffff", 1.5);
    if (show.est) line(S.est, "#7cc4ff", 2.5, [6, 4]);
    if (show.plan && S.plan.length) line(S.plan, "#7ddba3", 4);
    g.font = "600 13px Manrope,system-ui,sans-serif"; g.textBaseline = "middle";
    if (r.spoof && r.fake) { const x = Math.min(W - 12, Math.max(12, X(r.fake[0]))), y = Math.min(H - foot - 12, Math.max(14, Y(r.fake[1])));
      g.strokeStyle = g.fillStyle = "#ff7a6b"; g.lineWidth = 3; g.beginPath(); g.moveTo(x - 7, y - 7); g.lineTo(x + 7, y + 7); g.moveTo(x + 7, y - 7); g.lineTo(x - 7, y + 7); g.stroke();
      g.textAlign = x > W - 150 ? "right" : "left"; g.fillText("Fake GNSS says here", x + (x > W - 150 ? -13 : 13), y); g.textAlign = "left"; }
    g.fillStyle = "#ffd84a"; g.beginPath(); g.arc(X(0), Y(0), 6, 0, 7); g.fill(); g.fillText("Entry", X(0) - 14, Y(0) + 18);
    const [ex, ey, ea] = r.est, [a, b, d] = r.cov, m = (a + d) / 2, z = Math.hypot((a - d) / 2, b);  // 2-sigma ellipse
    g.fillStyle = "#7cc4ff44"; g.strokeStyle = "#7cc4ff"; g.lineWidth = 1.5; g.beginPath();
    g.ellipse(X(ex), Y(ey), Math.max(2, 2 * Math.sqrt(m + z) * k), Math.max(2, 2 * Math.sqrt(Math.max(0, m - z)) * k), -.5 * Math.atan2(2 * b, a - d), 0, 7); g.fill(); g.stroke();
    g.save(); g.translate(X(ex), Y(ey)); g.rotate(-ea); g.fillStyle = "#ffd84a"; g.beginPath(); g.moveTo(10, 0); g.lineTo(-7, 6); g.lineTo(-7, -6); g.fill(); g.restore();
    const u = k > 25 ? 2 : k > 9 ? 5 : 10; g.fillStyle = "#a9b4bd"; g.fillRect(W - 14 - u * k, 14, u * k, 2); g.textAlign = "right"; g.fillText(u + " m", W - 14, 27); g.textAlign = "left";
  }
  const ro = new ResizeObserver(draw); ro.observe(cv);
  return {apply, draw, reset, clock, el: $, get state() { return S; }};
}
