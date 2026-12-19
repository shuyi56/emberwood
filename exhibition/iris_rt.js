/* The iris as the eye ray tracer (eye_rt, PR 152) draws it, on the GPU. Each pixel of the iris disc casts the camera's
   ray into the eye's own frame, meets the cornea (a conicoid: R 7.568 mm, Q -0.25, Nishino and Nayar 2006, fitted to
   the build), refracts into it (n 1.376) and again into the aqueous (back sphere R 6.5 mm, 0.55 mm thick, n 1.336,
   Escudero-Sanz and Navarro 1999), and lands on the iris plane 3.6 mm behind the apex. There it reads the Warden's
   green-hazel iris (eye_rt's own albedo and relief, pupil 2.90 mm at 100 cd/m2, Watson and Yellott 2012). Each light is
   refracted through the cornea above the point it lands on, lights the relief, and the radiance is divided by n^2
   (Veach 1997) with Fresnel's share. Rays that cross the chamber's rim land on the angle's wall instead.
   Exports irisRT(T, apexZ): returns {mesh, update(camera, lights, lens)}. lens 1 = cornea in place, 0 = taken off. */
window.irisRT = function (T, apexZ) {
  const L = new T.TextureLoader(), alb = L.load('img/iris-rt-albedo.jpg'), hgt = L.load('img/iris-rt-height.png');
  [alb, hgt].forEach(t => { t.anisotropy = 8; t.minFilter = T.LinearMipmapLinearFilter; });
  const ZA = apexZ, ZB = ZA - 0.55, ZI = ZA - 3.6, HALF = 6.2;
  const u = {uAlb: {value: alb}, uHgt: {value: hgt}, uInv: {value: new T.Matrix4()}, uCam: {value: new T.Vector3()},
    uL: {value: [new T.Vector3(), new T.Vector3(), new T.Vector3()]}, uLc: {value: [new T.Color(), new T.Color(), new T.Color()]},
    uAmb: {value: new T.Color(0.9, 0.86, 0.84)}, uLens: {value: 1}, uOp: {value: 1}};
  const mat = new T.ShaderMaterial({uniforms: u, transparent: true, side: T.DoubleSide,
    vertexShader: `varying vec3 vL; void main(){ vL = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
    fragmentShader: `
      uniform sampler2D uAlb, uHgt; uniform vec3 uCam; uniform vec3 uL[3]; uniform vec3 uLc[3]; uniform vec3 uAmb; uniform float uLens, uOp;
      varying vec3 vL;
      const float ZA = ${ZA.toFixed(4)}, ZB = ${ZB.toFixed(4)}, ZI = ${ZI.toFixed(4)}, RC = 7.568, Q = -0.25, RB = 6.5, LIMB = 5.85, HALF = ${HALF.toFixed(2)};
      const float NC = 1.376, NA = 1.336, PI = 3.14159265;
      float fres(float c, float n1, float n2){ float r = (n1 - n2) / (n1 + n2); r *= r; return r + (1.0 - r) * pow(1.0 - clamp(c, 0.0, 1.0), 5.0); }
      // the front cornea x^2+y^2+(1+Q)w^2-2Rw=0, w=ZA-z (eye_rt's hit_conic)
      float hitConic(vec3 o, vec3 d){ float w0 = ZA - o.z, a = dot(d.xy, d.xy) + (1.0 + Q) * d.z * d.z,
        b = 2.0 * dot(o.xy, d.xy) - 2.0 * (1.0 + Q) * w0 * d.z + 2.0 * RC * d.z, c = dot(o.xy, o.xy) + (1.0 + Q) * w0 * w0 - 2.0 * RC * w0;
        float disc = b * b - 4.0 * a * c; if (disc < 0.0) return -1.0; float s = sqrt(disc), t = (-b - s) / (2.0 * a);
        if (t < 0.0) t = (-b + s) / (2.0 * a); return t; }
      vec3 nConic(vec3 p){ return normalize(vec3(p.xy, RC - (1.0 + Q) * (ZA - p.z))); }
      float hitBack(vec3 o, vec3 d){ vec3 oc = o - vec3(0, 0, ZB - RB); float b = dot(oc, d), c = dot(oc, oc) - RB * RB, disc = b * b - c; return disc < 0.0 ? -1.0 : -b + sqrt(disc); }
      vec2 uvOf(vec2 p){ return p / (2.0 * HALF) + 0.5; }
      vec3 relief(vec2 p){ vec2 e = vec2(2.0 * HALF / 1024.0, 0.0), uv = uvOf(p); float k = 0.95 * 0.25 / (2.0 * e.x);
        float hx = (texture2D(uHgt, uv + e.xy / (2.0 * HALF)).r - texture2D(uHgt, uv - e.xy / (2.0 * HALF)).r) * k;
        float hy = (texture2D(uHgt, uv + e.yx / (2.0 * HALF)).r - texture2D(uHgt, uv - e.yx / (2.0 * HALF)).r) * k; return normalize(vec3(-hx, -hy, 1.0)); }
      // a light into the aqueous: refracted at the cornea above the point it lands on (two passes to find that point)
      vec3 lightIn(vec3 Ld, vec2 p, out float tr){ vec2 q = p; vec3 d2 = -Ld; tr = 0.0;
        for (int i = 0; i < 2; i++){ float r2 = dot(q, q); if (r2 > LIMB * LIMB) q *= LIMB / sqrt(r2);
          float w = dot(q, q) / RC / (1.0 + sqrt(max(0.0, 1.0 - (1.0 + Q) * dot(q, q) / (RC * RC)))); vec3 P = vec3(q, ZA - w), n = nConic(P);
          float ci = dot(Ld, n); if (ci <= 0.0) { tr = 0.0; return vec3(0, 0, 1); }
          d2 = refract(-Ld, n, 1.0 / NA); tr = 1.0 - fres(ci, 1.0, NA); q = P.xy + d2.xy * (ZI - P.z) / d2.z; }
        // the white laps over the cornea's edge: light entering past the limbus is cut off softly
        float rin = length(q); tr *= 1.0 - smoothstep(LIMB - 0.5, LIMB + 0.3, rin); return -d2; }
      #include <common>
      void main(){
        vec3 o = uCam, d = normalize(vL - uCam), col; float tr = 1.0; vec2 p = vL.xy;
        if (uLens > 0.001) {
          float t = hitConic(o, d); if (t < 0.0) discard; vec3 P = o + t * d; if (length(P.xy) > LIMB + 0.4) discard;
          vec3 n = nConic(P); float c1 = -dot(d, n); vec3 d1 = refract(d, n, 1.0 / NC); float t1 = 1.0 - fres(c1, 1.0, NA);
          float tb = hitBack(P, d1); vec3 P2 = P + tb * d1, n2 = -normalize(P2 - vec3(0, 0, ZB - RB));
          vec3 d2 = refract(d1, n2, NC / NA); float t2 = 1.0 - fres(-dot(d1, n2), NC, NA);
          vec2 q = P2.xy + d2.xy * (ZI - P2.z) / d2.z; p = mix(vL.xy, q, uLens); tr = mix(1.0, t1 * t2 / (NA * NA), uLens); }
        vec3 a = pow(texture2D(uAlb, uvOf(p)).rgb, vec3(2.2)), nr = relief(p), E = uAmb;
        for (int i = 0; i < 3; i++){ float tl; vec3 Li = uLens > 0.5 ? lightIn(uL[i], p, tl) : uL[i]; if (uLens <= 0.5) tl = 1.0;
          E += uLc[i] * tl * clamp(max(dot(nr, Li), 0.0) / max(Li.z, 0.2), 0.0, 3.0) * max(Li.z, 0.0); }
        col = a * E / PI * tr;   // diffuse radiance albedo E / pi, as three draws its physically correct lights
        // past the chamber's rim (the angle) the wall is dark: eye_rt's rim colour
        col = mix(col, vec3(0.30, 0.22, 0.20) * 0.08, smoothstep(5.45, 5.6, length(p)));
        gl_FragColor = vec4(col, uOp);
        #include <tonemapping_fragment>
        #include <encodings_fragment>
      }`});
  const mesh = new T.Mesh(new T.CircleGeometry(7.0, 128), mat); mesh.position.z = ZI; mesh.userData.rt = true;
  const inv = new T.Matrix4(), v = new T.Vector3();
  function update(camera, lights, lens) {
    mesh.updateMatrixWorld(); inv.copy(mesh.matrixWorld).invert();
    // the eye's own frame: the disc's local frame shifted back to the eye's centre
    u.uCam.value.copy(camera.position).applyMatrix4(inv).add(v.set(0, 0, ZI));
    lights.forEach((l, i) => { u.uL.value[i].copy(l.position).sub(l.target.position).transformDirection(inv).normalize(); u.uLc.value[i].copy(l.color).multiplyScalar(l.intensity); });
    u.uLens.value = lens; u.uOp.value = mat.opacity;
  }
  return {mesh, update, material: mat};
};
