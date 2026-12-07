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
    var colW = Lp.colw, Xa = aH - Lp.ala[0] + (Lp.alaout || 0), tcb = (uBk - 1) / Math.max(1e-6, fBk);
    function bh(X) { return 1 + Lp.show * sm(colW, colW + 1.5, X) * (1 - sm(Xa, aH, X)) + Lp.foot * sm(Xa, aH, X); }
    function fcut(X, u) { return X <= colW ? 1e9 : (u - bh(X)) / tcb; }
    var rimTop = 1 + Lp.show;
    // the base seen from below: the tip's round end, then straight sides back to the wings' base
    var Wt = Lp.tipw || R, fAb = Lp.fab, FaB = Lp.fabface ? (Fc(aH, 2) || 0) : 0;      // (fabface: the wings' base meets the face, fab ahead of it, wherever the face is)
    function recess(X) {
      var X1 = 0.75 * Wt, d1 = Wt - Math.sqrt(Wt * Wt - X1 * X1), m = (tipF - FaB - fAb - d1) / Math.max(1, aH - X1);
      return X <= X1 ? Wt - Math.sqrt(Wt * Wt - X * X) : d1 + (X - X1) * m;
    }
    var aU = Lp.ala[2], aUc = Lp.alau, aW = Lp.ala[0];
    function front(X, u, F) {
      var P0 = Pf(u), low = -1e9, gb = 0;
      // the lower nose: the lobule's front carried down over the nostrils' sills (under the overhang), the columella in the middle
      if (!Lp.lower && u >= 0 && u < cu + 0.6 * R) {
        var Pl = lerp(P0, Pf(Math.max(u, uBk)), sm(colW, colW + 1.5, X));
        low = Pl - recess(X);
        low -= (low - F + 0.5) * sm(Xa - Lp.sidefall, aH, X);      // (the lower nose ends inside the wing, easing down to the face under it: no wall)
        low -= (low - F) * sm(cu - 0.2 * R, cu + 0.6 * R, u) * sm(0.6 * Wt, Wt, X);      // (and above the tip its sides go into the bridge)
      }
      // the wing: an ellipsoid on the face, its outer edge at the alar width, cut under at its foot
      var ex = (X - Xa) / (X > Xa ? (Lp.alawo || aW) : aW), eu = (u - aUc) / aU, e2 = ex * ex + eu * eu;
      if (!Lp.lower && e2 < 1) {
        var Fa = Fc(Xa, aUc), aF = Lp.alaf * tipF - (Fa === null ? F : Fa);
        low = smax(low, F + aF * Math.pow(1 - e2, Lp.wingp), Lp.kala);      // (a lobe: its side meets the face at a slope, the crease a soft groove, not the ellipsoid's wall)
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
      return Lp.npatch ? d : -nSmin(-d, nostril(X, u, f) * mm, kn * mm);      // (npatch: the base closed; the nostrils are carved as loops afterwards)
    }
    function PL(x, y, z, o) {
      var fy = faceY(x, z); if (fy === null) { o[0] = o[1] = o[2] = 1; o[3] = 0; return o; }
      var X = Math.abs(x) * iM, u = (z - zSn) * iM, f = (ySn - y) * iM, F = (ySn - fy) * iM, fr = front(X, u, F);
      o[0] = fr - F > 0.05 ? (f - fr) * mm * Lp.hfk : 1; o[1] = 1; o[2] = Lp.npatch ? 1 : nostril(X, u, f) * mm; o[3] = ((u - bh(Xn) - f * tcb) / nrm) * mm;
      return o;
    }
    // ---- the lower nose from its anatomical parts (Lp.lower; John 2026-12-07, "nose and alar base only"): the tip lobule
    // (the domes), the columella (the medial crura and footplates) and each alar lobule as a swept tube along the alar rim
    // from the soft triangle to the alar base, joined with soft minima, cut underneath by the base plane (the nostril margin)
    // and filleted into the face, whose fillet is the alar crease. The nostrils are carved as loops afterwards (npatch). ----
    if (Lp.lower) {
      var LW = Lp.lower, smin = function (a, b, k) { return nSmin(a, b, k); }, smx = function (a, b, k) { return -nSmin(-a, -b, k); };
      function Fz(X, u) { var v = Fc(X, u); return v === null ? -20 : v; }
      // the alar spine: soft triangle, lobule, alar base; each [X, u, f, r, sv]
      var A = [
        [LW.st[0], uBk + LW.st[1], fBk + LW.st[2], LW.st[3], LW.st[4]],
        [aH - LW.lob[0], LW.lob[1], Fz(aH - LW.lob[0], LW.lob[1]) + LW.lob[2], LW.lob[3], LW.lob[4]],
        [aH - LW.base[0], LW.base[1], Fz(aH - LW.base[0], LW.base[1]) + LW.base[2], LW.base[3], LW.base[4]]];
      function chain(Pt, X, u, f) {
        var best = 1e9;
        for (var i = 0; i < Pt.length - 1; i++) {
          var a = Pt[i], b = Pt[i + 1], dx = b[0] - a[0], du = b[1] - a[1], df = b[2] - a[2], L2 = dx * dx + du * du + df * df;
          var t = clamp(((X - a[0]) * dx + (u - a[1]) * du + (f - a[2]) * df) / L2, 0, 1);
          var cx = a[0] + t * dx, cu2 = a[1] + t * du, cf2 = a[2] + t * df, r = lerp(a[3], b[3], t), sv = lerp(a[4], b[4], t);
          var qx = X - cx, qu = (u - cu2) / sv, qf = f - cf2, d = Math.sqrt(qx * qx + qu * qu + qf * qf) - r;
          if (d < best) best = d;
        }
        return best;
      }
      var C0 = [0, 1 + LW.colh, LW.col0, LW.footw, 1], C1 = [0, uBk + 0.5 * LW.colh, fBk - 1, LW.colw, 1];
      function colum(X, u, f) {      // (an elliptic bar: across by its width, up by colh)
        var dx = C1[1] - C0[1], df = C1[2] - C0[2], L2 = dx * dx + df * df, t = clamp(((u - C0[1]) * dx + (f - C0[2]) * df) / L2, 0, 1);
        var w = lerp(C0[3], C1[3], t); return nEll(X, u - (C0[1] + t * dx), f - (C0[2] + t * df), w, LW.colh, LW.colh + 0.5);
      }
      function bhc(X) { return 1 + Lp.show * sm(colW, colW + 1.5, X); }
      function lowerD(X, u, f) {
        var prof = f - Pf(u), tip = smx(nEll(X, u - cu, f - cf, LW.tipw, R, R), prof, 1.0);
        var col = smx(colum(X, u, f), prof, 1.0), ala = chain(A, X, u, f);
        var core = smin(smin(tip, col, LW.ktc), ala, LW.kcore);
        if (LW.fill) {      // (the floor: the vestibules' roof seen closed, so the base is one surface at the nostril margin until the nostrils are carved)
          var fl = LW.fill, Ff = Fz(fl[0], fl[1]);
          core = smin(core, nEll(X, u - fl[1], f - 0.5 * (fBk + Ff), fl[0], fl[2], 0.5 * (fBk - Ff) + fl[3]), LW.kcore);
        }
        return smx(core, bhc(X) + tcb * f - u, LW.kbase);      // (cut by the base plane: the nostril margin, the columella's lower edge)
      }
      DL = function (x, y, z) {
        var fy = faceY(x, z), dF = fy === null ? 1 : fy - y;
        if (fy === null || Math.abs(x) > 26 * mm || z < zSn - 12 * mm || z > zN + 14 * mm) return dF;
        var X = Math.abs(x) * iM, u = (z - zSn) * iM, f = (ySn - y) * iM, F = (ySn - fy) * iM;
        var dBr = (f - front(X, u, F)) * Lp.hfk, dLo = lowerD(X, u, f);
        return smin(dBr, dLo, LW.kface) * mm;
      };
      PL = function (x, y, z, o) {
        var fy = faceY(x, z); if (fy === null) { o[0] = o[1] = o[2] = 1; o[3] = 0; return o; }
        var X = Math.abs(x) * iM, u = (z - zSn) * iM, f = (ySn - y) * iM, F = (ySn - fy) * iM, fr = front(X, u, F);
        o[0] = Math.min(fr - F > 0.05 ? (f - fr) * Lp.hfk : 1e3, lowerD(X, u, f)) * mm; o[1] = 1; o[2] = 1; o[3] = (u - bhc(X) - tcb * f) * mm;
        return o;
      };
      S.lower = { A: A, C0: C0, C1: C1, tcb: tcb, show: Lp.show, colW: colW };
    }
    D = DL; partsS = PL; nR = [nHalfW * mm, nL * mm, nH * mm];
    S.loft = { H: H, tipF: tipF, hP: cu, R: R, fBk: fBk, uBk: uBk, rimTop: rimTop, aH: aH, nostril: [2 * nHalfW, 2 * nL, nH] };
  })();
