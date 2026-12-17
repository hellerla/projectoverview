/* Interactive 3D map for the event-camera project. Ported from the project's own results page
   (docs/results.js, main branch): Gaussian-splat backdrop, SfM points, map cameras, ground-truth path and
   localized queries. Data: map3d-data.js (window.MAP3D) and splat.js (window.SPLAT). */
(function () {
  "use strict";
  const R = window.MAP3D;
  const box = document.getElementById("ev-map3d-box");
  if (!R || !box) return;
  const $ = id => document.getElementById(id);
  /* ───────── Gaussian-splat backdrop of the 3D view (WebGL2, display only) ─────────
     window.SPLAT (docs/results/splat.js, from scripts/train_splat.py) holds 32 bytes per splat:
     position (3 float32), scale (3 float32), RGBA (4 uint8), quaternion wxyz (4 uint8).
     Each splat is drawn as a quad covering its projected 2-sigma ellipse, blended front to back. */
  function makeSplat(canvas, S) {
    let gl;
    try { gl = canvas.getContext("webgl2", { antialias: false, alpha: true, premultipliedAlpha: true }); } catch (e) { gl = null; }
    if (!gl || !S || !S.count) return null;
    const raw = atob(S.data), bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
    const n = Math.min(S.count, Math.floor(bytes.length / 32)), f32 = new Float32Array(bytes.buffer, 0, n * 8);
    const TW = 2048, TH = Math.ceil(n * 3 / TW), tex = new Float32Array(TW * TH * 4), pos = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      const px = f32[8 * i], py = f32[8 * i + 1], pz = f32[8 * i + 2];
      const sx = f32[8 * i + 3], sy = f32[8 * i + 4], sz = f32[8 * i + 5];
      const c = 32 * i + 24;
      let qw = (bytes[c + 4] - 128) / 128, qx = (bytes[c + 5] - 128) / 128, qy = (bytes[c + 6] - 128) / 128, qz = (bytes[c + 7] - 128) / 128;
      const qn = Math.hypot(qw, qx, qy, qz) || 1; qw /= qn; qx /= qn; qy /= qn; qz /= qn;
      // M = R * diag(s); covariance = M M^T
      const m = [
        (1 - 2 * (qy * qy + qz * qz)) * sx, (2 * (qx * qy - qw * qz)) * sy, (2 * (qx * qz + qw * qy)) * sz,
        (2 * (qx * qy + qw * qz)) * sx, (1 - 2 * (qx * qx + qz * qz)) * sy, (2 * (qy * qz - qw * qx)) * sz,
        (2 * (qx * qz - qw * qy)) * sx, (2 * (qy * qz + qw * qx)) * sy, (1 - 2 * (qx * qx + qy * qy)) * sz];
      const o = 12 * i;
      tex[o] = px; tex[o + 1] = py; tex[o + 2] = pz;
      tex[o + 3] = bytes[c] + 256 * bytes[c + 1] + 65536 * bytes[c + 2];
      tex[o + 4] = m[0] * m[0] + m[1] * m[1] + m[2] * m[2];
      tex[o + 5] = m[0] * m[3] + m[1] * m[4] + m[2] * m[5];
      tex[o + 6] = m[0] * m[6] + m[1] * m[7] + m[2] * m[8];
      tex[o + 7] = bytes[c + 3] / 255;
      tex[o + 8] = m[3] * m[3] + m[4] * m[4] + m[5] * m[5];
      tex[o + 9] = m[3] * m[6] + m[4] * m[7] + m[5] * m[8];
      tex[o + 10] = m[6] * m[6] + m[7] * m[7] + m[8] * m[8];
      pos[3 * i] = px; pos[3 * i + 1] = py; pos[3 * i + 2] = pz;
    }
    const vs = `#version 300 es
      precision highp float; precision highp int; precision highp sampler2D;
      uniform sampler2D u_tex; uniform mat3 u_rot; uniform vec3 u_centre; uniform float u_dist;
      uniform float u_focal; uniform vec2 u_pp; uniform vec2 u_viewport; uniform float u_cut;
      in vec2 a_corner; in int a_index;
      out vec4 v_color; out vec2 v_pos;
      void main() {
        int i = a_index * 3;
        vec4 A = texelFetch(u_tex, ivec2(i % ${TW}, i / ${TW}), 0);
        vec4 B = texelFetch(u_tex, ivec2((i + 1) % ${TW}, (i + 1) / ${TW}), 0);
        vec4 C = texelFetch(u_tex, ivec2((i + 2) % ${TW}, (i + 2) / ${TW}), 0);
        vec3 v = u_rot * (A.xyz - u_centre); v.z += u_dist;
        // cutaway: the room was filmed from inside, so from out here the near wall and the ceiling would
        // hide everything. Splats more than u_cut in front of the orbit centre fade out.
        float fade = smoothstep(u_dist - u_cut - 0.5, u_dist - u_cut, v.z);
        if (v.z < 0.25 || fade <= 0.0) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; }
        mat3 V = mat3(B.x, B.y, B.z, B.y, C.x, C.y, B.z, C.y, C.z);
        mat3 J = mat3(u_focal / v.z, 0.0, 0.0, 0.0, u_focal / v.z, 0.0, -u_focal * v.x / (v.z * v.z), -u_focal * v.y / (v.z * v.z), 0.0);
        mat3 T = J * u_rot;
        mat3 cov = T * V * transpose(T);
        float a = cov[0][0] + 0.3, b = cov[0][1], c = cov[1][1] + 0.3;
        float mid = 0.5 * (a + c), rad = length(vec2(0.5 * (a - c), b));
        float l1 = mid + rad, l2 = max(mid - rad, 0.1);
        vec2 d = normalize(vec2(b, l1 - a) + vec2(1e-6, 0.0));
        vec2 major = min(sqrt(2.0 * l1), 1024.0) * d, minor = min(sqrt(2.0 * l2), 1024.0) * vec2(d.y, -d.x);
        float pc = A.w;
        v_color = vec4(mod(pc, 256.0), mod(floor(pc / 256.0), 256.0), floor(pc / 65536.0), 255.0 * B.w * fade) / 255.0;
        v_pos = a_corner;
        vec2 off = a_corner.x * major + a_corner.y * minor;                 // pixels, y up
        vec2 p = vec2(u_pp.x + u_focal * v.x / v.z + off.x, u_pp.y - u_focal * v.y / v.z - off.y);
        gl_Position = vec4(p.x / u_viewport.x * 2.0 - 1.0, 1.0 - p.y / u_viewport.y * 2.0, 0.0, 1.0);
      }`;
    const fs = `#version 300 es
      precision highp float;
      in vec4 v_color; in vec2 v_pos; out vec4 o;
      void main() {
        float A = -dot(v_pos, v_pos);
        if (A < -4.0) discard;
        float B = exp(A) * v_color.a;
        o = vec4(B * pow(v_color.rgb, vec3(0.72)), B);                       // the recording is dim: lift it a little
      }`;
    function shader(type, src) {
      const sh = gl.createShader(type); gl.shaderSource(sh, src); gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
      return sh;
    }
    let prog;
    try {
      prog = gl.createProgram();
      gl.attachShader(prog, shader(gl.VERTEX_SHADER, vs)); gl.attachShader(prog, shader(gl.FRAGMENT_SHADER, fs));
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    } catch (e) { console.warn("splat backdrop disabled:", e.message); return null; }
    gl.useProgram(prog);
    const U = name => gl.getUniformLocation(prog, name);
    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, TW, TH, 0, gl.RGBA, gl.FLOAT, tex);
    const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
    const quad = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, quad);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-2, -2, 2, -2, 2, 2, -2, 2]), gl.STATIC_DRAW);
    const aCorner = gl.getAttribLocation(prog, "a_corner");
    gl.enableVertexAttribArray(aCorner); gl.vertexAttribPointer(aCorner, 2, gl.FLOAT, false, 0, 0);
    const indexBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, indexBuf);
    const aIndex = gl.getAttribLocation(prog, "a_index");
    gl.enableVertexAttribArray(aIndex); gl.vertexAttribIPointer(aIndex, 1, gl.INT, 0, 0); gl.vertexAttribDivisor(aIndex, 1);
    const order = new Int32Array(n), keys = new Uint16Array(n), counts = new Uint32Array(65536);
    gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.ONE_MINUS_DST_ALPHA, gl.ONE, gl.ONE_MINUS_DST_ALPHA, gl.ONE);     // front to back
    gl.clearColor(0, 0, 0, 0);
    return {
      count: n,
      clear() { gl.viewport(0, 0, canvas.width, canvas.height); gl.clear(gl.COLOR_BUFFER_BIT); },
      render(cam) {
        if (canvas.width !== cam.pw || canvas.height !== cam.ph) { canvas.width = cam.pw; canvas.height = cam.ph; }
        // sort near to far along the viewing direction (16-bit counting sort)
        const f = cam.fwd; let lo = Infinity, hi = -Infinity;
        const dep = this._dep || (this._dep = new Float32Array(n));
        for (let i = 0; i < n; i++) { const d = f[0] * pos[3 * i] + f[1] * pos[3 * i + 1] + f[2] * pos[3 * i + 2]; dep[i] = d; if (d < lo) lo = d; if (d > hi) hi = d; }
        const k = 65535 / Math.max(1e-6, hi - lo);
        counts.fill(0);
        for (let i = 0; i < n; i++) { const q = ((dep[i] - lo) * k) | 0; keys[i] = q; counts[q]++; }
        let run = 0; for (let b = 0; b < 65536; b++) { const c = counts[b]; counts[b] = run; run += c; }
        for (let i = 0; i < n; i++) order[counts[keys[i]]++] = i;
        gl.viewport(0, 0, canvas.width, canvas.height);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.useProgram(prog); gl.bindVertexArray(vao);
        gl.bindBuffer(gl.ARRAY_BUFFER, indexBuf); gl.bufferData(gl.ARRAY_BUFFER, order, gl.DYNAMIC_DRAW);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, texture); gl.uniform1i(U("u_tex"), 0);
        const r = cam.right, u = cam.up;
        gl.uniformMatrix3fv(U("u_rot"), false, [r[0], u[0], f[0], r[1], u[1], f[1], r[2], u[2], f[2]]);   // column-major
        gl.uniform3fv(U("u_centre"), cam.centre); gl.uniform1f(U("u_dist"), cam.dist); gl.uniform1f(U("u_cut"), cam.cut);
        gl.uniform1f(U("u_focal"), cam.focal); gl.uniform2fv(U("u_pp"), cam.pp); gl.uniform2f(U("u_viewport"), canvas.width, canvas.height);
        gl.drawArraysInstanced(gl.TRIANGLE_FAN, 0, 4, n);
      },
    };
  }

  /* ───────── 3D map view (canvas, no library) ───────── */
  (function viewer() {
    const canvas = $("res-map3d");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const M = R.map;
    const n = M.points_cm.length / 3;
    const P = new Float32Array(n * 3);
    for (let i = 0; i < n * 3; i++) P[i] = M.points_cm[i] / 100;
    const col = new Array(n);
    for (let i = 0; i < n; i++) {                        // the scene is dim: lift the colours for display
      const c = [0, 2, 4].map(k => parseInt(M.colors.substr(i * 6 + k, 2), 16) / 255).map(v => Math.round(255 * Math.min(1, 0.12 + Math.pow(v, 0.6))));
      col[i] = `rgb(${c[0]},${c[1]},${c[2]})`;
    }
    const cams = M.cameras.map(c => ({ p: [c[1] / 100, c[2] / 100, c[3] / 100], d: [c[4] / 100, c[5] / 100, c[6] / 100] }));
    const gt = []; for (let i = 0; i < M.gt_cm.length; i += 3) gt.push([M.gt_cm[i] / 100, M.gt_cm[i + 1] / 100, M.gt_cm[i + 2] / 100]);
    const est = m => R.queries.filter(q => q[m] && q[m].p).map(q => q[m].p.map(v => v / 100));
    const estF = est("F"), estA = R.summary.A ? est("A") : [], estB = R.summary.B ? est("B") : [];
    const centre = [0, 1, 2].map(k => cams.reduce((a, c) => a + c.p[k], 0) / cams.length);

    const HOME = { yaw: -0.6, elev: 0.42, dist: 6.2 };
    const CUT = 2.4;                                      // metres in front of the orbit centre where the splat backdrop is cut away
    const view = Object.assign({}, HOME);
    const splat = $("res-splat") ? makeSplat($("res-splat"), window.SPLAT) : null;
    const layers = { splat: !!splat, points: true, cams: true, gt: true, F: true, A: true, B: false };
    function camera() {                                   // the same projection as project() below, for the splat shader
      const cy = Math.cos(view.yaw), sy = Math.sin(view.yaw), ce = Math.cos(view.elev), se = Math.sin(view.elev);
      return { right: [cy, sy, 0], up: [-sy * se, cy * se, ce], fwd: [-sy * ce, cy * ce, -se], centre, dist: view.dist, cut: CUT,
               focal: 0.95 * Math.min(W, H * 1.5) * dpr, pp: [W / 2 * dpr, H * 0.52 * dpr], pw: Math.round(W * dpr), ph: Math.round(H * dpr) };
    }
    let spinning = !window.matchMedia("(prefers-reduced-motion: reduce)").matches, dirty = true, W = 0, H = 0, dpr = 1;
    const order = new Uint32Array(n), depth = new Float32Array(n), sx = new Float32Array(n), sy = new Float32Array(n), sc = new Float32Array(n);
    for (let i = 0; i < n; i++) order[i] = i;

    function project(p) {
      const dx = p[0] - centre[0], dy = p[1] - centre[1], dz = p[2] - centre[2];
      const cy = Math.cos(view.yaw), syw = Math.sin(view.yaw), ce = Math.cos(view.elev), se = Math.sin(view.elev);
      const x1 = cy * dx + syw * dy, y1 = -syw * dx + cy * dy;
      const up = dz * ce + y1 * se, dep = y1 * ce - dz * se;
      const k = (0.95 * Math.min(W, H * 1.5)) / (view.dist + dep);
      return [W / 2 + x1 * k, H * 0.52 - up * k, dep, k];
    }
    function resize() {
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      W = canvas.clientWidth; H = canvas.clientHeight;
      canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
      dirty = true;
    }
    function polyline(pts, color, width) {
      ctx.beginPath();
      let pen = false;
      for (const p of pts) {
        const q = project(p);
        if (q[2] + view.dist < 0.3) { pen = false; continue; }
        if (pen) ctx.lineTo(q[0], q[1]); else ctx.moveTo(q[0], q[1]);
        pen = true;
      }
      ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineJoin = "round"; ctx.stroke();
    }
    function dots(pts, color, radius) {
      ctx.fillStyle = color; ctx.strokeStyle = "#14161a"; ctx.lineWidth = 1;
      for (const p of pts) {
        const q = project(p);
        if (q[2] + view.dist < 0.3) continue;
        ctx.beginPath(); ctx.arc(q[0], q[1], radius, 0, 6.2832); ctx.fill(); ctx.stroke();
      }
    }
    function draw() {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      if (splat && layers.splat) { ctx.clearRect(0, 0, W, H); splat.render(camera()); }
      else { if (splat) splat.clear(); ctx.fillStyle = "#14161a"; ctx.fillRect(0, 0, W, H); }
      if (layers.points) {
        for (let i = 0; i < n; i++) {
          const q = project([P[3 * i], P[3 * i + 1], P[3 * i + 2]]);
          sx[i] = q[0]; sy[i] = q[1]; depth[i] = q[2]; sc[i] = q[3];
        }
        order.sort((a, b) => depth[b] - depth[a]);
        for (let j = 0; j < n; j++) {
          const i = order[j];
          if (depth[i] + view.dist < 0.3) continue;
          const size = Math.max(1.7, Math.min(4.5, sc[i] * 0.02));
          ctx.fillStyle = col[i];
          ctx.fillRect(sx[i] - size / 2, sy[i] - size / 2, size, size);
        }
      }
      if (layers.gt) polyline(gt, "rgba(190,196,204,0.75)", 1.4);
      if (layers.cams) {
        ctx.strokeStyle = "rgba(240,242,245,0.9)"; ctx.lineWidth = 1;
        for (const c of cams) {
          const a = project(c.p), b = project([c.p[0] + 0.16 * c.d[0], c.p[1] + 0.16 * c.d[1], c.p[2] + 0.16 * c.d[2]]);
          if (a[2] + view.dist < 0.3) continue;
          ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
          ctx.fillStyle = "#f0f2f5"; ctx.fillRect(a[0] - 1.6, a[1] - 1.6, 3.2, 3.2);
        }
      }
      if (layers.F) dots(estF, "#35a67c", 4.4);          // the two estimates coincide to millimetres:
      if (layers.A) dots(estA, "#dd6f37", 2.3);          // a small dot inside a larger one keeps both visible
      if (layers.B) dots(estB, "#6d8df0", 1.6);
      dirty = false;
    }
    function tick() {
      if (spinning) { view.yaw += 0.0022; dirty = true; }
      if (dirty) draw();
      requestAnimationFrame(tick);
    }
    let drag = null;
    canvas.addEventListener("pointerdown", e => { drag = { x: e.clientX, y: e.clientY }; spinning = false; canvas.setPointerCapture(e.pointerId); syncSpin(); });
    canvas.addEventListener("pointermove", e => {
      if (!drag) return;
      view.yaw -= (e.clientX - drag.x) * 0.006;
      view.elev = Math.max(0, Math.min(Math.PI / 2, view.elev + (e.clientY - drag.y) * 0.005));
      drag = { x: e.clientX, y: e.clientY }; dirty = true;
    });
    const end = () => { drag = null; };
    canvas.addEventListener("pointerup", end); canvas.addEventListener("pointercancel", end);
    canvas.addEventListener("wheel", e => {                 // zoom only with ctrl / pinch, so the page still scrolls
      if (!e.ctrlKey && !e.metaKey) return;
      e.preventDefault(); zoom(e.deltaY > 0 ? 1.1 : 0.9);
    }, { passive: false });
    canvas.addEventListener("keydown", e => {
      const k = { ArrowLeft: () => (view.yaw += 0.1), ArrowRight: () => (view.yaw -= 0.1), ArrowUp: () => (view.elev = Math.min(Math.PI / 2, view.elev + 0.08)),
                  ArrowDown: () => (view.elev = Math.max(0, view.elev - 0.08)), "+": () => zoom(0.88), "=": () => zoom(0.88), "-": () => zoom(1.14) }[e.key];
      if (k) { k(); spinning = false; syncSpin(); dirty = true; e.preventDefault(); }
    });
    function zoom(f) { view.dist = Math.max(2.5, Math.min(30, view.dist * f)); dirty = true; }
    const spinBtn = $("res-map3d-spin");
    function syncSpin() { if (spinBtn) { spinBtn.setAttribute("aria-pressed", String(spinning)); spinBtn.textContent = spinning ? "Stop rotation" : "Rotate"; } }
    const actions = {
      top: () => Object.assign(view, { yaw: 0, elev: Math.PI / 2, dist: 7.5 }),
      side: () => Object.assign(view, { yaw: 0, elev: 0.02, dist: 7.5 }),
      reset: () => Object.assign(view, HOME),
      in: () => zoom(0.82), out: () => zoom(1.22),
      spin: () => { spinning = !spinning; },
    };
    box.querySelectorAll("[data-map3d]").forEach(b => b.addEventListener("click", () => {
      const a = b.dataset.map3d;
      if (a !== "spin" && a !== "in" && a !== "out") spinning = false;
      actions[a](); syncSpin(); dirty = true;
    }));
    box.querySelectorAll("[data-map3d-layer]").forEach(c => {
      if (c.dataset.map3dLayer === "A" && !R.summary.A) { c.closest("label").hidden = true; return; }
      if (c.dataset.map3dLayer === "B" && !R.summary.B) { c.closest("label").hidden = true; return; }
      if (c.dataset.map3dLayer in layers) c.checked = layers[c.dataset.map3dLayer];
      if (c.dataset.map3dLayer === "splat" && !splat) { c.closest("label").hidden = true; return; }
      c.addEventListener("change", () => { layers[c.dataset.map3dLayer] = c.checked; dirty = true; });
    });
    new ResizeObserver(resize).observe(canvas);
    resize(); syncSpin(); requestAnimationFrame(tick);
  })();

})();
