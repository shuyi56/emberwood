  // ---- the Warden's nose as a loft (apply-sculpt-study.py, step 9): every part a front height over the plain face, joined
  // by soft maxima, cut underneath by the base line and with the nostrils carved up from below. In mm: X across (|x|),
  // u up from the subnasale, f forward of it. ----
  if (P.sculpt && TIPP && LOFT) (function () {
    var Lp = LOFT, iM = 1 / mm, H = (zN - zSn) * iM, R = TIPP.R * iM, cf = TIPP.cf * iM, cu = TIPP.cu * iM, tA = TIPP.a;
    var fBk = TIPP.fBk * iM, uBk = TIPP.uBk * iM, Tu = TIPP.Tu * iM, tipF = cf + R, aH = alarHalf * iM;
    function smax(a, b, k) { var h = Math.max(k - Math.abs(a - b), 0) / k; return Math.max(a, b) + h * h * k * 0.25; }
    function Fc(X, u) { var y = faceY(X * mm, zSn + u * mm); return y === null ? null : (ySn - y) * iM; }
    var F0n = Fc(0, H), fRad = F0n + Lp.radix;
    // the dorsum: from the radix, tangent to the dome set back by the supratip break
    var ccf = cf - Lp.supratip, dx = ccf - fRad, du = cu - H, dd = Math.sqrt(dx * dx + du * du);
    var ang = Math.atan2(du, dx) + Math.asin(Math.min(1, R / dd)), tLen = Math.sqrt(Math.max(0, dd * dd - R * R));
    var tgF = fRad + tLen * Math.cos(ang), tgU = H + tLen * Math.sin(ang);      // (the tangent point, below and in front of the radix)
    function dorsum(u) { var t = (u - H) / (tgU - H); return fRad + t * (tgF - fRad) - Lp.scoop * Math.sin(Math.PI * clamp(t, 0, 1)); }
    function dome(u) { var d = u - cu; return Math.abs(d) < R ? cf + Math.sqrt(R * R - d * d) : -1e9; }
    function colL(u) { return fBk * (u - 1) / Math.max(1e-6, uBk - 1); }
    function lobL(u) { return fBk + (u - uBk) / Math.tan(tA); }
    // the midline profile: columella, lobule, dome, dorsum
    function Pf(u) {
      if (u < 0) return -1e9;
      var lo = -smax(-colL(u), -lobL(u), Lp.kbreak);      // (the columella's break rounded)
      if (u < Tu) return lo;
      if (u < cu) return dome(u);
      return smax(dome(u), dorsum(u), Lp.ksupra);
    }
    // the bridge's section: a flat-topped bell, its half-widths at 1 and 3 mm down from the crest measured on the sculpt
    function bell(D, u) {
      var r = clamp((u - cu) / (H - cu), 0, 1), w1 = lerp(Lp.w1[0], Lp.w1[1], sm(0.75, 1, r)), w3 = lerp(Lp.w3[0], Lp.w3[1], sm(0.75, 1, r));
      var De = Math.max(D, 3.6), r1 = -Math.log(1 - 1 / De), r3 = -Math.log(1 - 3 / De), p = clamp(Math.log(r3 / r1) / Math.log(w3 / w1), 1.6, 4);
      return { p: p, w: w1 / Math.pow(r1, 1 / p) };
    }
    // the base: one plane under the nose, parallel to the columella's lower edge (from the subnasale to the break), raised by the
    // columella's show over the nostrils and coming down to the face at the wing's foot; the nostrils open in it
    var colW = Lp.colw, Xa = aH - Lp.ala[0], tcb = (uBk - 1) / Math.max(1e-6, fBk);
    function bh(X) { return 1 + Lp.show * sm(colW, colW + 1.5, X) * (1 - sm(Xa, aH, X)) + Lp.foot * sm(Xa, aH, X); }
    function fcut(X, u) { return X <= colW ? 1e9 : (u - bh(X)) / tcb; }
    var rimTop = 1 + Lp.show;
    // the base seen from below: the tip's round end, then straight sides back to the wings' base
    var Wt = Lp.tipw || R, fAb = Lp.fab;
    function recess(X) {
      var X1 = 0.75 * Wt, d1 = Wt - Math.sqrt(Wt * Wt - X1 * X1), m = (tipF - fAb - d1) / Math.max(1, aH - X1);
      return X <= X1 ? Wt - Math.sqrt(Wt * Wt - X * X) : d1 + (X - X1) * m;
    }
    var aU = Lp.ala[2], aUc = Lp.alau;
    function front(X, u, F) {
      var P0 = Pf(u), low = -1e9, gb = 0;
      // the lower nose: the lobule's front carried down over the nostrils' sills (under the overhang), the columella in the middle
      if (u >= 0 && u < cu + 0.6 * R) {
        var Pl = lerp(P0, Pf(Math.max(u, uBk)), sm(colW, colW + 1.5, X));
        low = Pl - recess(X) - Lp.sidefall * Math.pow(Math.max(0, X - Xa), 2);      // (the lower nose ends inside the wing, which makes its side)
        low -= (low - F) * sm(cu - 0.2 * R, cu + 0.6 * R, u) * sm(0.6 * Wt, Wt, X);      // (and above the tip its sides go into the bridge)
      }
      // the wing: an ellipsoid on the face, its outer edge at the alar width, cut under at its foot
      var ex = (X - Xa) / Lp.ala[0], eu = (u - aUc) / aU, e2 = ex * ex + eu * eu;
      if (e2 < 1) {
        var Fa = Fc(Xa, aUc), aF = Lp.alaf * tipF - (Fa === null ? F : Fa);
        low = smax(low, F + aF * Math.sqrt(1 - e2), Lp.kala);
      }
      low = -smax(-low, -fcut(X, u), Lp.kbase);      // (cut underneath by the base)
      // the bridge: a bell over the face, its crest on the profile, fading out under the dome
      var F0 = Fc(0, u);
      if (F0 !== null && u > cu - R) {
        var Dm = P0 - F0; if (u > H) Dm = (fRad - F0n) * Math.exp(-Math.pow((u - H) / Lp.radfade, 2));
        var b = bell(Dm, u); gb = Math.max(0, Dm * Math.exp(-Math.pow(X / b.w, b.p))) * sm(cu - R, cu - 0.3 * R, u);
      }
      // onto the face: the parts' heights over it joined by a soft maximum that fades out where both are near nothing, so the
      // face beside the nose is not lifted
      var gl = Math.max(0, low - F), k = Lp.kparts * sm(0, 1.5, Math.max(gb, gl));
      return F + (k > 1e-3 ? smax(gb, gl, k) : Math.max(gb, gl));
    }
    // the nostril: an ellipsoid lying in the base plane between the columella and the wing, its long axis turned in toward the tip
    var Xb0 = colW + Lp.colgap, Xb1 = Xa - Lp.wall, Xn = 0.5 * (Xb0 + Xb1);
    var nHalfW = Math.min(Lp.nwid / 2, Math.max(1.2, 0.5 * (Xb1 - Xb0))), nf0 = Lp.nback, nf1 = tipF - recess(Xn) - Lp.nwall;
    var nL = Math.min(Lp.nlen / 2, 0.5 * (nf1 - nf0)), nFc = nf0 + nL, nH = Lp.nup, nrm = Math.sqrt(1 + tcb * tcb);
    var cR = Math.cos(Lp.naxis * Math.PI / 180), sR = Math.sin(Lp.naxis * Math.PI / 180);
    function nostril(X, u, f) {
      var a = X - Xn, b = f - nFc, al = a * cR + b * sR, bl = -a * sR + b * cR, h = (u - bh(Xn) - f * tcb) / nrm + 0.6;
      var e = Math.sqrt(Math.pow(al / nHalfW, 2) + Math.pow(bl / nL, 2) + Math.pow(Math.max(0, h) / nH, 2));
      return (e - 1) * Math.min(nHalfW, nL, nH) * 0.8;
    }
    var kn = 1.2;
    function DL(x, y, z) {
      var fy = faceY(x, z), dF = fy === null ? 1 : fy - y;
      if (fy === null || Math.abs(x) > 26 * mm || z < zSn - 12 * mm || z > zN + 14 * mm) return dF;
      var X = Math.abs(x) * iM, u = (z - zSn) * iM, f = (ySn - y) * iM, F = (ySn - fy) * iM;
      var d = (f - front(X, u, F)) * mm * Lp.hfk;
      return -nSmin(-d, nostril(X, u, f) * mm, kn * mm);
    }
    function PL(x, y, z, o) {
      var fy = faceY(x, z); if (fy === null) { o[0] = o[1] = o[2] = 1; o[3] = 0; return o; }
      var X = Math.abs(x) * iM, u = (z - zSn) * iM, f = (ySn - y) * iM, F = (ySn - fy) * iM, fr = front(X, u, F);
      o[0] = fr - F > 0.05 ? (f - fr) * mm * Lp.hfk : 1; o[1] = 1; o[2] = nostril(X, u, f) * mm; o[3] = ((u - bh(Xn) - f * tcb) / nrm) * mm;
      return o;
    }
    D = DL; partsS = PL; nR = [nHalfW * mm, nL * mm, nH * mm];
    S.loft = { H: H, tipF: tipF, hP: cu, R: R, fBk: fBk, uBk: uBk, rimTop: rimTop, aH: aH, nostril: [2 * nHalfW, 2 * nL, nH] };
  })();
