// The gallery: one piece and its label at a time. Each act is its own question; its pieces are walked in one line through its
// rooms, and the strip along the top keeps that act's answer so far: each room adds a few words to it.
import {TAGS, ACTS} from './rooms.js';
const $ = id => document.getElementById(id), still = matchMedia('(prefers-reduced-motion:reduce)').matches;
const words = ['one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve'];
let A = 0, ROOMS = ACTS[0].rooms, flat = [], at = 0, seen = 0, swap = 0;
const ledger = $('ledger'), strip = $('strip'), pic = $('pic');
ACTS.forEach((a, i) => { const b = document.createElement('button'); b.type = 'button'; const n = document.createElement('b'); n.textContent = a.name;
  b.append(n, a.theme); b.onclick = () => setAct(i, true); $('acts').append(b); });
function setAct(i, poster) {
  A = i; const act = ACTS[i]; ROOMS = act.rooms; at = 0; seen = 0;
  flat = ROOMS.flatMap(([, , list], r) => list.map((e, d) => ({r, d, e})));       // every piece of the act, in walking order
  [...$('acts').children].forEach((b, j) => b.setAttribute('aria-current', j === i));
  $('qa').innerHTML = act.q; $('ph').innerHTML = act.q; $('plede').textContent = act.lede;
  $('pkick').textContent = act.name + ' · ' + act.theme + ' · ' + words[ROOMS.length - 1] + ' rooms';
  $('peye').style.backgroundImage = 'url(' + act.poster + ')'; $('peye').setAttribute('aria-label', act.alt); $('poster').dataset.act = i;
  ledger.replaceChildren(...ROOMS.map(([title, short], r) => { const b = document.createElement('button'); b.type = 'button'; b.title = 'Room ' + (r + 1) + ': ' + title;
    const n = document.createElement('i'); n.textContent = String(r + 1).padStart(2, '0'); b.append(n, short); b.onclick = () => go(flat.findIndex(p => p.r === r)); return b; }));
  history.replaceState(null, '', i ? '#act' + (i + 1) : location.pathname + location.search);
  show(); if (poster) enter(false);
}
function show(dir = 0) {
  const {r, d, e} = flat[at], [img, name, what, ans, nums, moving] = e, [title, , list] = ROOMS[r]; seen = Math.max(seen, r);
  [...ledger.children].forEach((b, i) => { b.setAttribute('aria-current', i === r); b.classList.toggle('seen', i <= seen); });
  ledger.children[r].scrollIntoView({block: 'nearest', inline: 'center', behavior: still ? 'auto' : 'smooth'});
  $('rk').textContent = 'Room ' + (r + 1) + ' of ' + ROOMS.length; $('rt').textContent = title;
  $('pk').textContent = list.length > 1 ? 'Draft ' + (d + 1) + ' of ' + list.length : 'One piece'; $('pt').textContent = name; $('pw').textContent = what; $('pa').textContent = ans;
  $('pn').replaceChildren(...nums.map(([t, tag]) => { const li = document.createElement('li'); li.textContent = t; const s = document.createElement('span'); s.className = 'tag ' + tag; s.textContent = TAGS[tag]; li.append(' ', s); return li; }));
  strip.replaceChildren(...(list.length > 1 ? list.map((x, i) => { const b = document.createElement('button'); b.type = 'button'; b.setAttribute('aria-label', x[1]); b.setAttribute('aria-current', i === d);
    const t = document.createElement('img'); t.src = 'img/' + x[0] + '.jpg'; t.alt = ''; t.loading = 'lazy'; b.append(t); b.onclick = () => go(at - d + i); return b; }) : []));
  const more = $('more'); more.replaceChildren();
  if (at === flat.length - 1) { const a = document.createElement('a'); a.href = 'catalogue.html'; a.textContent = 'Take the eye apart in the catalogue →'; more.append(a);
    if (ACTS[A + 1]) { const b = document.createElement('a'); b.href = '#act' + (A + 2); b.innerHTML = ACTS[A + 1].name + ': ' + ACTS[A + 1].q + ' →'; b.onclick = e => { e.preventDefault(); setAct(A + 1, true); }; more.append(b); } }
  $('prev').disabled = at === 0 && !A; $('next').disabled = at === flat.length - 1 && !ACTS[A + 1];
  // the piece slides out the way you are walking, and the next fades in
  const src = 'img/' + (moving || img + '.jpg'), put = () => { pic.src = src; pic.alt = name; pic.classList.remove('out'); };
  clearTimeout(swap); if (still || !dir) put(); else { pic.style.setProperty('--dx', -dir * 28 + 'px'); pic.classList.add('out'); swap = setTimeout(() => { pic.style.setProperty('--dx', dir * 28 + 'px'); const n = new Image(); n.onload = n.onerror = put; n.src = src; }, 200); }
  $('label').scrollTop = 0;
}
function go(i) {
  if (i >= flat.length && ACTS[A + 1]) return setAct(A + 1, true);                        // walking off an act's end opens the next act's poster
  if (i < 0 && A) { setAct(A - 1); at = flat.length; return go(flat.length - 1); }
  i = Math.max(0, Math.min(flat.length - 1, i)); if (i === at) return; const dir = Math.sign(i - at); at = i; show(dir); }
const enter = on => $('poster').classList.toggle('gone', on);
$('enter').onclick = () => enter(true); $('q').onclick = () => enter(false); $('next').onclick = () => go(at + 1); $('prev').onclick = () => go(at - 1);
addEventListener('keydown', e => { const p = !$('poster').classList.contains('gone'); if (p) { if (e.key === 'Enter' || e.key === 'ArrowRight') enter(true); return; }
  if (e.key === 'ArrowRight') go(at + 1); else if (e.key === 'ArrowLeft') go(at - 1); });
// a sideways swipe on the piece walks on; an up-and-down drag is left to the page's own scroll
let down = null; const view = $('view');
view.addEventListener('pointerdown', e => { down = {x: e.clientX, y: e.clientY}; });
view.addEventListener('pointerup', e => { if (!down) return; const dx = e.clientX - down.x, dy = e.clientY - down.y; down = null; if (Math.abs(dx) > 40 && Math.abs(dx) > 1.5 * Math.abs(dy)) go(at + (dx < 0 ? 1 : -1)); });
view.addEventListener('pointercancel', () => { down = null; });
setAct(Math.max(0, ACTS.findIndex((a, i) => location.hash === '#act' + (i + 1)))); window.gallery = {go, enter, setAct, get count() { return flat.length; }};
