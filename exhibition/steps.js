/* The teardown, one piece and one interface a step. Every number carries its tag and source, as on the walls.
   Pieces and numbers: the face thread's final eye, build T1 (eye-catchlight/final-eye/HANDOFF.md, parts/interfaces.json). */
{
const M = '<span class="tag M">measured</span>', S = s => `<span class="tag S">${s}</span>`, I = '<span class="tag I">inferred</span>', G = s => `<span class="tag G">${s || 'guessed'}</span>`;
const all = {skin: {}, plateU: {}, plateL: {}, edgeU: {}, edgeL: {}, tendon: {show: 0}, lining: {}, plica: {}, caruncle: {}, meniscus: {show: 0}, sclera: {}, cornea: {}, iris: {}, marks: {show: 0}, cone: {show: 0}};
const with_ = (o) => { const r = JSON.parse(JSON.stringify(all)); for (const k in o) r[k] = Object.assign({}, r[k], o[k]); return r; };
const off = {skin: {off: [0, 0, 30], show: 0}};                 // the skin, lifted away and gone
const lidsOut = {plateU: {off: [0, 9, 16], show: 0}, plateL: {off: [0, -9, 16], show: 0}, edgeU: {off: [0, 5, 10], show: 0}, edgeL: {off: [0, -5, 10], show: 0}};
const V34 = [78, 26, 100], T34 = [4, 0, 6], VC = [66, 34, 76], TC = [9, -1, 6];
window.HERO_STEPS = [
 {no: 'I', title: 'The eye, whole', cam: [-11, 5, 98], target: [2, 0, 3], hold: 6500, parts: with_({}),
  text: `The Warden's left eye, build T1, the face thread's current best, in twelve pieces joined at nine interfaces. Nothing was solved for this page: it is the build's own geometry, lit as a gallery object. Drag to turn it.`,
  src: 'eye-catchlight/final-eye · branch claude/project-thread-vydjwc, 630ef9b · not yet accepted by John'},
 {no: 'II', title: 'The skin around', cam: V34, target: T34, anchor: 'skin', parts: with_({skin: {off: [0, 0, 26], show: 0.9}}),
  text: `The moulded skin out to the orbit rim. Its inner corner is not free: it hangs from the head's anterior lacrimal crest, so moving the eye forward shortens the lacus, as in a real head ${I}. The offset of the eye is a relation, not a setting.`,
  src: 'HANDOFF.md, interface 8'},
 {no: 'III', title: 'The lid plates', cam: V34, target: T34, anchor: 'plateU', parts: with_({...off, plateU: {off: [0, 9, 16]}, plateL: {off: [0, -9, 16]}}),
  text: `Eight rows of skin over the tarsal plate, up to the crease. The plate is stiff and ends at the tear duct, and that is where the taut-line rule stops: beyond it the soft lid bends round the tear lake, held back on the globe by Horner's muscle ${S('Shinohara 2001')}.`,
  src: 'HANDOFF.md, interface 3 · Entokey, eyelid anatomy'},
 {no: 'IV', title: 'The lid edges, on the wet line', cam: V34, target: T34, anchor: 'edgeU', parts: with_({...off, plateU: {off: [0, 9, 16], show: 0}, plateL: {off: [0, -9, 16], show: 0}, edgeU: {off: [0, 4, 8]}, edgeL: {off: [0, -4, 8]}, marks: {show: 1}}),
  text: `The 2 mm margin, from the wet row to just past the lashes. Each edge rides a tear film on the ball (0.15 mm ${G()}), drawn in blue. Upper edge 1.68 mm below the limbus ${M} against 1.5 to 2.0; lower −0.14 against 0. Margin 2.21 mm along its surface ${M} against 2 ${S('Entokey')}.`,
  src: 'HANDOFF.md, interface 1 · measured.json'},
 {no: 'V', title: 'The tear meniscus', cam: V34, target: T34, anchor: 'meniscus', parts: with_({...off, ...lidsOut, meniscus: {off: [0, 0, 6], show: 1}}),
  text: `A wedge of tears along every margin, 0.27 to 0.34 mm tall ${S('Wang 2008')}. Not in the build: derived for this room as a strip from the wet row to its foot on the ball wherever the gap is under 0.6 mm ${G('derived')}. The 0.305 mm reach is what sets the corner's depth.`,
  src: 'parts/tear_meniscus.obj · Wang, Palakuru and Aquavella 2008'},
 {no: 'VI', title: 'The tendon band', cam: VC, target: TC, anchor: 'tendon', parts: with_({...off, ...lidsOut, tendon: {off: [4, 0, 6], show: 1}, lining: {show: 0.35}, plica: {show: 0.35}, caruncle: {show: 0.5}}),
  text: `The lids' rows within 10° of the inner corner: the medial canthal tendon's band, 9.6 by 2.4 mm ${M}. The face solve was dragging the corner's wet row up to 3.9 mm; holding the band (2.4 mm) and the tagged rows (8) cut that to 0.04 mm ${M}.`,
  src: 'HANDOFF.md, interfaces 2 and 5 · EyeWiki, canthal tendon'},
 {no: 'VII', title: 'The tangent cone', cam: [26, 62, 60], target: [6, 0, 4], hold: 8500, anchor: 'corner', anchorPart: 'cone', parts: with_({...off, plateU: {show: 0}, plateL: {show: 0}, edgeU: {show: 0.55}, edgeL: {show: 0.55}, lining: {show: 0}, plica: {show: 0}, caruncle: {show: 0}, tendon: {show: 0}, cone: {show: 1}, marks: {show: 1}}),
  text: `A lid tied at the corner and lying on the ball is a tangent line to a sphere. All of them form one cone: D 15.59, r 12.1, every tangent √(D² − r²) = 9.83 mm, half angle 50.9° ${I}. The lids leave the corner at 51.4° and 50.5° ${M}. Forcing them onto the cone all the way in pinched the corner to 50° and crushed the caruncle, so the rule runs only to the ducts (red).`,
  src: 'parts/interfaces.json · Gao, QIMS · eyeplastics.com'},
 {no: 'VIII', title: 'Where "the corner" is', cam: VC, target: TC, anchor: 'ductU', anchorPart: 'marks', parts: with_({...off, plateU: {show: 0.2}, plateL: {show: 0.2}, lining: {show: 0.25}, plica: {show: 0.25}, caruncle: {show: 0.6}, tendon: {show: 0}, marks: {show: 1}}),
  text: `Rounding the corner moved its tip one column, so everything measured "6 mm from the corner" began 0.5 mm down the lower lid. The upper lid read 1.07 mm off the ball, the lower 0.27. From the true tip: 0.61 and 0.40 against 0.305 ${M}. The 0.2 mm left is the path bending round the tip: 6 mm along it is 5.6 from the corner. A measuring origin is an interface too.`,
  src: 'HANDOFF.md, interface 4 · face thread 04:47'},
 {no: 'IX', title: 'The lining', cam: V34, target: T34, anchor: 'lining', parts: with_({...off, ...lidsOut, tendon: {show: 0}, lining: {off: [0, 0, 7]}, plica: {off: [0, 0, 7]}, caruncle: {off: [0, 0, 7]}}),
  text: `One closed sheet, the conjunctiva, from the lid edge to the ball. Six rules replaced every shaped part: closed, slack, contact, anchors, tears, size from the gap. Still open: where it leaves the lid edge at the inner corner it folds over 30 to 40 mm, up to 178° ${M}.`,
  src: 'HANDOFF.md, interface 6 · PRs 147 to 149'},
 {no: 'X', title: 'Plica and caruncle, in the lacus', cam: VC, target: TC, anchor: 'caruncle', parts: with_({...off, ...lidsOut, tendon: {show: 0}, lining: {off: [0, 0, 7], show: 0.2}, plica: {off: [3, 0, 9]}, caruncle: {off: [7, 0, 11]}}),
  text: `The lacus is the ducts' distance along the corner's axis, 5.02 mm ${M}: room for a 3 mm caruncle beside a 2 mm plica ${S('Valencia 2019')}, a 0.6 share. Ours 3.0 by 3.2, standing 1.5, against 3 by 5 ${S('Nature Eye 2009')}. The plica here is an approximate cut ${G('approximate')}: the build has no plica tag.`,
  src: 'HANDOFF.md, interface 7 · parts/plica_approx.obj'},
 {no: 'XI', title: 'The cornea', cam: [40, 14, 86], target: [0, 0, 8], anchor: 'cornea', parts: with_({...off, plateU: {show: 0}, plateL: {show: 0}, edgeU: {show: 0}, edgeL: {show: 0}, tendon: {show: 0}, lining: {show: 0}, plica: {show: 0}, caruncle: {show: 0}, cornea: {off: [0, 0, 12]}}),
  text: `The bulge over the ball, apex radius 7.8 mm ${S('Nishino and Nayar 2006')}, index 1.376. Its tear film mirrors 2.1% of a light ${I}, so a catchlight's brightness depends only on the light's size. The painted coat was 0.04, twice too strong.`,
  src: 'eye-catchlight-study.md'},
 {no: 'XII', title: 'The iris', cam: [40, 14, 86], target: [0, 0, 8], anchor: 'iris', parts: with_({...off, plateU: {show: 0}, plateL: {show: 0}, edgeU: {show: 0}, edgeL: {show: 0}, tendon: {show: 0}, lining: {show: 0}, plica: {show: 0}, caruncle: {show: 0}, cornea: {off: [0, 0, 18], show: 0.5}, iris: {off: [0, 0, 7]}}),
  text: `Recessed 3.6 mm behind the cornea's apex, not painted on it. Through the cornea the pupil reads 11% larger from the front ${M}, and the limbus shades the iris on the light's side to 0.15 of the bare light: the dark ring comes from depth. The iris is our own model: fibres, crypts and pale trabeculae, two pigment layers at two depths, and its height lit as 0.25 mm of relief. Shown in its hazel preset, the amber ring round the pupil being the same pheomelanin as the hair; the model cannot yet make a clean green, because its pheomelanin's reflectance adds red to the blue scatter.`,
  src: 'eye-catchlight-study.md · PR 136'},
 {no: 'XIII', title: 'The movement, laid out', cam: [104, 46, 118], target: [-4, 4, 12], hold: 8000, parts: with_({
    skin: {off: [0, 0, 46], show: 0.35}, plateU: {off: [0, 3, 38]}, plateL: {off: [0, -3, 38]}, edgeU: {off: [0, 2, 31]}, edgeL: {off: [0, -2, 31]},
    meniscus: {off: [0, 0, 25], show: 1}, tendon: {off: [4, 0, 19], show: 1}, lining: {off: [0, 0, 17]}, plica: {off: [2, 0, 17]}, caruncle: {off: [5, 0, 17]},
    cornea: {off: [0, 0, 10]}, iris: {off: [0, 0, 5]}}),
  text: `Every piece on one axis, like a watch movement: skin, plates, edges, tears, tendon, lining, plica, caruncle, cornea, iris, ball (12.1 mm ${M}). Each was first built as a shape and ended as the result of something else. The last check is against light: the page's shading is matched to a Blender ray trace.`,
  src: 'HANDOFF.md, interface 9 · render request 585'},
];
}
