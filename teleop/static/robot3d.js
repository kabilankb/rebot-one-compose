// 3D view of the reBot B601 for the dashboard: plain WebGL2, no libraries.
// Model: static/robot3d/b601.bin (scripts/build_robot3d_asset.py), simplified from Seeed Studio's MIT-licensed URDF.
// Poses are URDF joint values: joint1..joint6 in radians (= follower motor angles), joint_left/right in metres.
"use strict";
(() => {
const I4 = () => [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1];
function mul(a, b) { const o = new Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++)
    o[c*4+r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
  return o; }
function origin(xyz, rpy) { // URDF: R = Rz(yaw) Ry(pitch) Rx(roll)
  const [r, p, y] = rpy, cr = Math.cos(r), sr = Math.sin(r), cp = Math.cos(p), sp = Math.sin(p), cy = Math.cos(y), sy = Math.sin(y);
  return [cy*cp, sy*cp, -sp, 0,  cy*sp*sr - sy*cr, sy*sp*sr + cy*cr, cp*sr, 0,  cy*sp*cr + sy*sr, sy*sp*cr - cy*sr, cp*cr, 0,  xyz[0], xyz[1], xyz[2], 1]; }
function rot(ax, a) { const [x, y, z] = ax, c = Math.cos(a), s = Math.sin(a), t = 1 - c;
  return [t*x*x + c, t*x*y + s*z, t*x*z - s*y, 0,  t*x*y - s*z, t*y*y + c, t*y*z + s*x, 0,  t*x*z + s*y, t*y*z - s*x, t*z*z + c, 0,  0, 0, 0, 1]; }
function trans(x, y, z) { const m = I4(); m[12] = x; m[13] = y; m[14] = z; return m; }
function persp(fovy, asp, n, f) { const t = 1/Math.tan(fovy/2); return [t/asp,0,0,0, 0,t,0,0, 0,0,(f+n)/(n-f),-1, 0,0,2*f*n/(n-f),0]; }
function lookAt(e, c, up) { const sub = (a, b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]], nrm = v => { const l = Math.hypot(...v) || 1; return v.map(x => x/l); },
  cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]], dot = (a, b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
  const f = nrm(sub(c, e)), s = nrm(cross(f, up)), u = cross(s, f);
  return [s[0],u[0],-f[0],0, s[1],u[1],-f[1],0, s[2],u[2],-f[2],0, -dot(s,e),-dot(u,e),dot(f,e),1]; }

const VS = `#version 300 es
in vec3 p; uniform mat4 uMVP, uMV; out vec3 vp;
void main(){ vp = (uMV*vec4(p,1.)).xyz; gl_Position = uMVP*vec4(p,1.); gl_PointSize = 7.; }`;
const FS = `#version 300 es
precision highp float; in vec3 vp; uniform vec4 uColor; uniform float uLit; out vec4 o;
void main(){ float k = 1.;
  if (uLit > .5) { vec3 n = normalize(cross(dFdx(vp), dFdy(vp))); if (n.z < 0.) n = -n;
    k = .34 + .66*max(dot(n, normalize(vec3(.35,.45,1.))), 0.) + .25*pow(max(n.z,0.), 24.); }
  o = vec4(uColor.rgb*k, uColor.a); }`;

const GRIP_FULL_DEG = 270, GRIP_TRAVEL_M = 0.045; // gripper motor degrees -> finger travel (approximate)

class Robot3D {
  constructor(canvas) {
    this.c = canvas; this.gl = canvas.getContext("webgl2", {antialias: true, alpha: true, premultipliedAlpha: false});
    this.ok = !!this.gl; this.model = null; this.pose = {}; this.ghost = null; this.frames = null; this.trail = null;
    this.cam = {yaw: -0.95, pitch: 0.42, dist: 0.95, target: [0.16, 0, 0.2]}; this.dirty = true;
    if (!this.ok) return;
    const gl = this.gl, sh = (t, s) => { const x = gl.createShader(t); gl.shaderSource(x, s); gl.compileShader(x);
      if (!gl.getShaderParameter(x, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(x)); return x; };
    const pr = this.prog = gl.createProgram(); gl.attachShader(pr, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, FS));
    gl.bindAttribLocation(pr, 0, "p"); gl.linkProgram(pr);
    this.u = Object.fromEntries(["uMVP", "uMV", "uColor", "uLit"].map(n => [n, gl.getUniformLocation(pr, n)]));
    this.lines = gl.createVertexArray(); this.lineBuf = gl.createBuffer();
    gl.bindVertexArray(this.lines); gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuf); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    const g = []; for (let i = -5; i <= 8; i++) g.push(i/10, -0.6, 0, i/10, 0.6, 0); for (let i = -6; i <= 6; i++) g.push(-0.5, i/10, 0, 0.8, i/10, 0);
    this.grid = new Float32Array(g);
    this._events(); new ResizeObserver(() => { this.dirty = true; }).observe(canvas);
    const loop = t => { this._tick(t); requestAnimationFrame(loop); }; requestAnimationFrame(loop);
  }
  async load(url) {
    if (!this.ok) throw new Error("WebGL2 is not available in this browser");
    const buf = await (await fetch(url)).arrayBuffer(), dv = new DataView(buf);
    if (String.fromCharCode(...new Uint8Array(buf, 0, 4)) !== "RB3D") throw new Error("not a robot3d model");
    const n = dv.getUint32(4, true), m = this.model = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, n)));
    let vn = 0, inn = 0; for (const parts of Object.values(m.links)) for (const p of parts) { vn = Math.max(vn, p.v0 + p.vn); inn = Math.max(inn, p.i0 + p.in); }
    const gl = this.gl; this.vao = gl.createVertexArray(); gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(buf, 8 + n, vn*3), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(buf, 8 + n + vn*12, inn), gl.STATIC_DRAW);
    gl.bindVertexArray(null); this.dirty = true; return this;
  }
  // 7 follower values in motor degrees (6 joints + gripper) -> URDF joint values
  static fromMotorDeg(v) { const q = {}; for (let i = 0; i < 6; i++) q["joint" + (i+1)] = (v[i] || 0) * Math.PI/180;
    const g = Math.max(0, Math.min(1, (v[6] || 0) / GRIP_FULL_DEG)) * GRIP_TRAVEL_M; q.joint_left = g; q.joint_right = g; return q; }
  // leader-frame degrees (what the dashboard shows and commands) -> URDF joint values
  static fromLeaderDeg(v, dirs) { return Robot3D.fromMotorDeg(v.map((x, i) => (x || 0) * (dirs[i] ?? 1))); }
  setPose(q) { this.pose = q || {}; this.dirty = true; }
  setGhost(q) { this.frames = null; this.ghost = q; this.dirty = true; }
  // animate the ghost through a list of poses (a predicted chunk) and draw the gripper path
  play(frames, fps = 30) { this.frames = frames && frames.length ? frames : null; this.fps = fps; this.t0 = performance.now();
    this.trail = this.frames ? new Float32Array(this.frames.flatMap(q => { const m = this._fk(q).gripper_end; return [m[12], m[13], m[14]]; })) : null;
    if (!this.frames) this.ghost = null; this.dirty = true; }
  _fk(q) { const m = this.model, T = {[m.root]: I4()};
    for (const j of m.joints) { let M = mul(T[j.parent] || I4(), origin(j.xyz, j.rpy)); const v = q[j.name] || 0;
      if (j.type === "revolute" || j.type === "continuous") M = mul(M, rot(j.axis, v));
      else if (j.type === "prismatic") M = mul(M, trans(j.axis[0]*v, j.axis[1]*v, j.axis[2]*v));
      T[j.child] = M; }
    return T; }
  _events() { const c = this.c, cam = this.cam; let drag = null;
    c.addEventListener("pointerdown", e => { drag = {x: e.clientX, y: e.clientY, pan: e.shiftKey || e.button === 2}; c.setPointerCapture(e.pointerId); });
    c.addEventListener("pointermove", e => { if (!drag) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY;
      if (drag.pan) { const s = cam.dist/c.clientHeight; cam.target[0] += (Math.sin(cam.yaw)*dx)*s; cam.target[1] += (-Math.cos(cam.yaw)*dx)*s; cam.target[2] += dy*s; }
      else { cam.yaw -= dx*0.008; cam.pitch = Math.max(-1.45, Math.min(1.45, cam.pitch + dy*0.008)); }
      this.dirty = true; });
    c.addEventListener("pointerup", () => { drag = null; }); c.addEventListener("contextmenu", e => e.preventDefault());
    c.addEventListener("wheel", e => { e.preventDefault(); cam.dist = Math.max(0.3, Math.min(4, cam.dist*Math.exp(e.deltaY*0.0012))); this.dirty = true; }, {passive: false});
    c.addEventListener("dblclick", () => { Object.assign(cam, {yaw: -0.95, pitch: 0.42, dist: 0.95, target: [0.16, 0, 0.2]}); this.dirty = true; }); }
  _tick(now) { if (!this.model || !this.c.clientWidth) return;
    if (this.frames) { const n = this.frames.length, k = Math.floor((now - this.t0)/1000*this.fps) % (n + Math.round(this.fps*0.5)); // hold the last pose 0.5 s, then loop
      const g = this.frames[Math.min(n - 1, k)]; if (g !== this.ghost) { this.ghost = g; this.dirty = true; } }
    if (this.dirty) { this.dirty = false; this._draw(); } }
  _robot(T, VP, V, tint) { const gl = this.gl;
    for (const [link, parts] of Object.entries(this.model.links)) { const M = T[link]; if (!M) continue;
      gl.uniformMatrix4fv(this.u.uMVP, false, mul(VP, M)); gl.uniformMatrix4fv(this.u.uMV, false, mul(V, M));
      for (const p of parts) { const c = p.color;
        if (tint) gl.uniform4f(this.u.uColor, c[0]*0.25 + tint[0]*0.75, c[1]*0.25 + tint[1]*0.75, c[2]*0.25 + tint[2]*0.75, tint[3]); else gl.uniform4f(this.u.uColor, c[0], c[1], c[2], 1);
        gl.drawElements(gl.TRIANGLES, p.in, gl.UNSIGNED_INT, p.i0*4); } } }
  _draw() { const gl = this.gl, c = this.c, dpr = Math.min(2, window.devicePixelRatio || 1), w = Math.round(c.clientWidth*dpr), h = Math.round(c.clientHeight*dpr);
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    const dark = matchMedia("(prefers-color-scheme:dark)").matches, cam = this.cam, t = cam.target;
    const eye = [t[0] + cam.dist*Math.cos(cam.pitch)*Math.cos(cam.yaw), t[1] + cam.dist*Math.cos(cam.pitch)*Math.sin(cam.yaw), t[2] + cam.dist*Math.sin(cam.pitch)];
    const V = lookAt(eye, t, [0, 0, 1]), VP = mul(persp(0.7, w/h, 0.03, 12), V);
    gl.viewport(0, 0, w, h); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST); gl.disable(gl.BLEND); gl.useProgram(this.prog);
    gl.bindVertexArray(this.lines); gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuf);
    gl.uniformMatrix4fv(this.u.uMVP, false, VP); gl.uniformMatrix4fv(this.u.uMV, false, V); gl.uniform1f(this.u.uLit, 0);
    gl.bufferData(gl.ARRAY_BUFFER, this.grid, gl.DYNAMIC_DRAW); gl.uniform4f(this.u.uColor, ...(dark ? [0.22, 0.22, 0.22] : [0.86, 0.86, 0.86]), 1); gl.drawArrays(gl.LINES, 0, this.grid.length/3);
    gl.bindVertexArray(this.vao); gl.uniform1f(this.u.uLit, 1);
    this._robot(this._fk(this.pose), VP, V, null);
    if (this.ghost) { gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); this._robot(this._fk(this.ghost), VP, V, [0.15, 0.49, 0.88, 0.5]); gl.disable(gl.BLEND); }
    if (this.trail && this.frames) { gl.bindVertexArray(this.lines); gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuf); gl.bufferData(gl.ARRAY_BUFFER, this.trail, gl.DYNAMIC_DRAW);
      gl.disable(gl.DEPTH_TEST); gl.uniformMatrix4fv(this.u.uMVP, false, VP); gl.uniformMatrix4fv(this.u.uMV, false, V); gl.uniform1f(this.u.uLit, 0);
      gl.uniform4f(this.u.uColor, 0.15, 0.49, 0.88, 1); gl.drawArrays(gl.LINE_STRIP, 0, this.trail.length/3); gl.drawArrays(gl.POINTS, this.trail.length/3 - 1, 1); }
    gl.bindVertexArray(null); }
}
window.Robot3D = Robot3D;
})();
