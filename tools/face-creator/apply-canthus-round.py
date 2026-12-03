"""EXPERIMENTAL (John 2026-12-04, both inner corners circled on the full-face render: "Fix this gap").

What the gap was. The medial corner was a fillet of 0.5 mm. The traced lids meet there at about 24 degrees (a 1.5 mm
fillet sets the tip back 5.8 mm), so the opening ended in a long thin slit: a sharp beak with a dark slot under the
caruncle and the lower lid's roll ending short of the tip. The painted liner and the margin's pink wash still ran to
the old corner (u -1), past the carved tip, so they showed as a dark tick and a pink wedge on closed skin.

What it should be. The medial canthus is the rounded angle: medial of the puncta the lid margins are lash-free and turn
round the caruncle and plica in a U (the lacus lacrimalis), unlike the sharp lateral angle (EyeWiki, Lacrimal Drainage
System; Plastic Surgery Key, Applied Anatomy 2). The radius is set by the eye's width: Rana et al. 2023 (Int Ophthalmol
43:2695, 215 women) give a horizontal palpebral aperture of 25.1 +/- 1.9 mm in women. At radius 0.5 the Warden's eye
was 27.2 mm wide (+1.1 SD); at 1.5 it would be 22.9 mm (-1.2 SD); at 1.0 it is 25.07 mm, the mean. Stretching the
lids to keep the tip on the traced corner was tried and rejected: the lids are so close near the corner that the
lacrimal run had to grow by over 20 mm.

Changes:
1. canthus_r_med 0.5 -> 1.0 mm.
2. The carved tip's u (OPEN_UMED, -0.75 on the Warden) is read off the wet line, and the margin wash (shade, waterline,
   rosy rim) fades out at it instead of at u -1.
3. The liner starts at the upper punctum (u -0.62, tapering in to -0.3), like the lashes (apply-lash-span.py): no
   lashes or liner on the lacrimal part of the lid.

    python3 tools/face-creator/apply-canthus-round.py FILES...      (after apply-lash-span.py)"""
import sys
FILES = sys.argv[1:]
EYE = "  eyes.forEach(function (E) { E.S = S; E.k = S.a / RX; E.ox = E.s * (S.cx + S.xc); E.oz = S.cz - S.lift + S.tilt * S.xc; });\n"
FADE = " * sm(OPEN_UMED - 0.02, OPEN_UMED + 0.12, u)"
REPL = [
  ("canthus_med_fwd: 2.5,", None),
  (EYE, EYE + "  // (the carved medial corner's tip in the opening's u: the fillet round the caruncle stops short of u = -1, and the\n"
   "  // margin paint stops with it, or it shows as a pink wedge on the closed skin past the tip: apply-canthus-round.py)\n"
   "  OPEN_UMED = S.canthus_r_med > 0 ? clamp((orbitWetLine(S, 800).tipMed[0] - S.cx - S.xc) / S.a, -1, -0.5) : -1; window.__OPEN_UMED = OPEN_UMED;\n"),
  ("sm(0.9, 0.5, Math.abs(u)) : 0; WASH.up", "sm(0.9, 0.5, Math.abs(u))" + FADE + " : 0; WASH.up"),
  ("var cf = Math.abs(u) < 1 ? sm(1.04, 0.9, Math.abs(u)) : 0;", "var cf = Math.abs(u) < 1 ? sm(1.04, 0.9, Math.abs(u))" + FADE + " : 0;"),
  ("var WASH = { c: null", "var OPEN_UMED = -1;\nvar WASH = { c: null"),
  ("* sm(-1.0, -0.7, uu)); };", "* sm(-0.62, -0.3, uu)); };"),
  ("var uu = -0.97 + 1.97 * k2 / 80", "var uu = -0.62 + 1.62 * k2 / 80"),
  ("var uq = -0.97 + 1.97 * k2 / 80", "var uq = -0.62 + 1.62 * k2 / 80"),
]
for f in FILES:
    s = open(f).read(); n = 0
    if 'OPEN_UMED' in s: print(f, 'already applied'); continue
    import re
    s, k = re.subn(r"canthus_r_med: 0\.5\b", "canthus_r_med: 1.0", s); n += k
    for a, b in REPL[1:]:
        if s.count(a) != 1: print(f, 'MISSING', a[:50]); continue
        s = s.replace(a, b); n += 1
    open(f, 'w').write(s)
    print(f, 'ok', n)
