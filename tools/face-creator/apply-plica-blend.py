r"""The plica takes the eye white's own colour, and the caruncle's pink fades into it over a wider band, so the
caruncle runs into the white with no line. Run after apply-caruncle.py (it retunes that script's vertex tint).

    python3 tools/face-creator/apply-plica-blend.py main.js face-creator.html

John 2026-12-08, "Yes make the fixes" (the join's faint vertical line). Measured on the eye-shape thread's
plica-front copy (Ranger, front, grey level across the join at three heights): the line was the caruncle's own
plica band, not the ball. Its tint (linear 0.95, 0.80, 0.80 out to u 0.85) held it 15 to 25 levels below the white
beside it (white 190-200, band 155-176). The band samples the same painting as the ball at that spot (the front
projection), which is already pink toward the corner (texture 202, 180, 174 against 206, 197, 191 mid-white), so with
no tint of its own it matches the ball exactly: band 165-189 against the white's 180-195. The caruncle's pink
(cw) now fades over u 0.55 to 0.9 instead of 0.5 to 0.7, so it reaches into the corner as a gradient, not a patch.
Anatomy: the plica is a fold of the bulbar conjunctiva (Gray's Anatomy), so it carries the white's colour; the
caruncle is the pink body medial to it (Levy et al., Eye 2009).
"""
import sys

MARK = '@@PLICA_BLEND@@'
OLD = "var cw = 1 - osm(0.5, 0.7, cu), pw = 1 - osm(0.85, 1.0, cu), k = (nG + ci) * 3;"
NEW = "var cw = 1 - osm(0.55, 0.9, cu), pw = 0 /* " + MARK + " (the plica in the white's own colour) */, k = (nG + ci) * 3;"


def main(main_path, html_path):
    # (main.js and the page are patched each on its own: other threads edit the page's module in place, so the two
    # need not be byte-identical; the anchor must be there once in each)
    for path in (main_path, html_path):
        src = open(path, encoding='utf-8').read()
        if MARK in src:
            print('already has the plica blend:', path)
            continue
        if src.count(OLD) != 1:
            raise SystemExit('%s: anchor found %d times, nothing written' % (path, src.count(OLD)))
        open(path, 'w', encoding='utf-8').write(src.replace(OLD, NEW))
        print('plica blend written into', path)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
