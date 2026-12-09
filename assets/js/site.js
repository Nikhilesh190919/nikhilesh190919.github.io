(() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const RM = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const DATA = window.NR_DATA || { docs: [], edges: [] };
  const C = DATA.docs, EDGES = DATA.edges;
  const EMP = ['Bank of America', 'Optum', 'Deloitte'];
  const kindOf = (d) => EMP.includes(d.s) ? 0 : (/^Résumé|^Contact$|^Open-source work$/.test(d.s) ? 2 : 1);
  const COL = ['#338ced', '#e76624', '#00a888'], ACC = '#f1ece2';
  C.forEach((d) => { d.k = kindOf(d); });
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const easeOut = (t) => 1 - Math.pow(1 - t, 3);

  /* ================= Retrieval: BM25 with stemming and a small synonym map ================= */
  const STOP = new Set('a an the and or of to in on for with by at as is are was were be been it its this that these those from into how what which who does do did he his him you your i me my about any has have had can could should would will across over under than then there their them they we our us not no so such via per using use used work done'.split(' '));
  const stem = (w) => {
    if (w.length < 4) return w;
    let s = w.replace(/ies$/, 'y').replace(/(sses|xes|ches|shes)$/, (m) => m.slice(0, -2)).replace(/([^su])s$/, '$1');
    const t = s.replace(/(ization|izing|ized|ize)$/, '').replace(/(ation|ing|edly|ed)$/, '');
    return t.length >= 3 ? t : s;
  };
  const tok = (s) => (s.toLowerCase().match(/[a-z0-9+#.]+/g) || []).map((w) => w.replace(/\.+$/, '')).filter((w) => w && !STOP.has(w)).map(stem);
  const SYN = {
    llm: ['language', 'generative'], genai: ['generative', 'llm', 'rag'], generative: ['llm', 'rag'],
    rag: ['retrieval', 'augmented', 'vector', 'embedding', 'reranking'], retrieval: ['rag', 'search', 'reranking'], search: ['retrieval', 'semantic'],
    hallucination: ['faithfulness', 'grounded', 'verbatim', 'contradicted', 'unsupported'], catch: ['caught', 'flags', 'detect', 'faults'],
    evaluation: ['benchmark', 'judge', 'faithfulness', 'correctness'], eval: ['evaluation', 'benchmark', 'judge'], test: ['tests', 'benchmark', 'ci'],
    agent: ['agents', 'langgraph', 'tool', 'orchestration', 'mcp'], agents: ['agent', 'langgraph', 'tool', 'orchestration'], tool: ['calling', 'agents'],
    healthcare: ['clinical', 'optum', 'discharge'], health: ['healthcare', 'clinical'], clinical: ['healthcare'], medical: ['clinical', 'healthcare'],
    bank: ['banking', 'america', 'financial'], banking: ['bank', 'financial'], finance: ['banking', 'financial'], financial: ['banking'],
    mlop: ['docker', 'kubernetes', 'mlflow', 'deployment', 'ci/cd', 'monitoring'], mlops: ['docker', 'kubernetes', 'mlflow', 'deployment', 'monitoring'],
    deploy: ['deployment', 'deployed', 'kubernetes', 'docker', 'sagemaker'], deployment: ['deployed', 'docker', 'kubernetes', 'sagemaker'],
    'fine-tun': ['fine-tuned', 'fine-tuning', 'lora', 'peft'], fine: ['fine-tuned', 'fine-tuning', 'lora', 'peft'], tuning: ['fine-tuned', 'lora', 'hyperparameter'],
    inference: ['latency', 'microservices', 'low-latency'], latency: ['inference', 'caching', 'low-latency'], cost: ['caching', 'latency'],
    nlp: ['bert', 'transformers', 'text', 'language'], cloud: ['aws', 'azure', 'sagemaker'], aws: ['sagemaker', 'bedrock', 'eks'], azure: ['aks', 'ml'],
    data: ['pipelines', 'spark', 'airflow', 'pyspark'], pipeline: ['airflow', 'spark', 'pyspark'], monitor: ['monitoring', 'drift', 'alerting'], monitoring: ['drift', 'alerting', 'monitored'],
    contact: ['email', 'phone', 'linkedin'], email: ['contact'], reach: ['contact', 'email'], hire: ['roles', 'contact'], hiring: ['roles', 'contact'],
    education: ['master', 'bachelor', 'university'], degree: ['master', 'bachelor'], legal: ['contract', 'clause', 'playbook'],
    memory: ['ledger', 'summary', 'conversation'], experience: ['years'], security: ['soc', 'alerts'], judge: ['llm-as-judge', 'bias'], bias: ['judge', 'biased'],
  };
  const SYNS = {};
  for (const k in SYN) { const key = stem(k); SYNS[key] = (SYNS[key] || []).concat(SYN[k]); }
  const docs = C.map((d) => tok(d.t + ' ' + d.s));
  const N = docs.length, avg = docs.reduce((a, d) => a + d.length, 0) / (N || 1);
  const df = new Map();
  for (const d of docs) for (const w of new Set(d)) df.set(w, (df.get(w) || 0) + 1);
  const tf = docs.map((d) => { const m = new Map(); for (const w of d) m.set(w, (m.get(w) || 0) + 1); return m; });
  const idf = (w) => Math.log(1 + (N - (df.get(w) || 0) + 0.5) / ((df.get(w) || 0) + 0.5));
  const expand = (q) => {
    const out = new Map();
    for (const w of tok(q)) {
      out.set(w, 1);
      for (const s of (SYNS[w] || [])) for (const t of tok(s)) if (!out.has(t)) out.set(t, 0.45);
    }
    return out;
  };
  const search = (q) => {
    const terms = expand(q), k1 = 1.2, b = 0.75;
    // coverage gate: if most of the question's weight sits on words this corpus has never seen, abstain
    const seen = (w) => { let best = 0; for (const dw of df.keys()) if (dw === w || (w.length >= 5 && dw.startsWith(w))) best = Math.max(best, idf(dw)); return best; };
    let have = 0, all = 0;
    for (const [w, wt] of terms) {
      if (wt !== 1) continue;
      const own = seen(w), viaSyn = own ? 0 : Math.max(0, ...(SYNS[w] || []).flatMap(tok).map(seen));
      all += own || idf(w); have += own || (viaSyn ? idf(w) * 0.6 : 0);
    }
    if (all && have / all < 0.5) return { picked: [], terms };
    const scored = tf.map((m, i) => {
      let s = 0;
      for (const [w, wt] of terms) for (const [dw, f] of m) {
        if (dw !== w && !(w.length >= 5 && dw.startsWith(w))) continue;
        s += wt * idf(dw) * (f * (k1 + 1)) / (f + k1 * (1 - b + b * docs[i].length / avg));
      }
      return { i, s };
    }).filter((x) => x.s > 0).sort((a, z) => z.s - a.s);
    const top = scored[0] ? scored[0].s : 0, picked = [], per = {};
    for (const x of scored) {
      if (picked.length >= 4) break;
      if (x.s < Math.max(2.2, top * 0.34)) break;
      const src = C[x.i].s;
      if ((per[src] || 0) >= 2) continue;
      per[src] = (per[src] || 0) + 1;
      picked.push(x);
    }
    return { picked, terms };
  };
  const highlight = (text, terms) => esc(text).replace(/[A-Za-z0-9+#]+(?:[-'/][A-Za-z0-9]+)*/g, (w) => {
    const t = stem(w.toLowerCase());
    for (const [q, wt] of terms) if (wt === 1 && (t === q || (q.length >= 5 && t.startsWith(q)))) return '<mark>' + w + '</mark>';
    return w;
  });

  /* ================= The map ================= */
  const cv = $('#cv'), mapEl = $('#map'), tt = $('#tt');
  const map = (() => {
    if (!cv || !C.length) return null;
    const ctx = cv.getContext('2d');
    let W = 0, H = 0, dpr = 1, wide = true, running = false, raf = 0, resR = 0;
    const ansEl = $('.ans');
    const pts = C.map((d, i) => {
      const r1 = Math.sin(i * 12.9898) * 43758.5453, r2 = Math.sin(i * 78.233) * 12345.6789;
      const u = r1 - Math.floor(r1), v = r2 - Math.floor(r2);
      return { d, i, z: 0.75 + u * 0.55, ph: v * 6.283, sp: 0.35 + u * 0.5, a: 0, ta: 0.9, s: 1, ts: 1, x: 0, y: 0, hit: 0 };
    });
    // labels for projects whose passages land close together
    const groups = {};
    pts.forEach((p) => { if (p.d.k === 1) (groups[p.d.s] = groups[p.d.s] || []).push(p); });
    const sprite = (hex) => {
      const c = document.createElement('canvas'); c.width = c.height = 128;
      const g = c.getContext('2d'), gr = g.createRadialGradient(64, 64, 0, 64, 64, 64);
      gr.addColorStop(0, hex + 'cc'); gr.addColorStop(0.18, hex + '66'); gr.addColorStop(0.5, hex + '1a'); gr.addColorStop(1, hex + '00');
      g.fillStyle = gr; g.fillRect(0, 0, 128, 128); return c;
    };
    const SPR = COL.map(sprite), SPA = sprite(ACC);
    let hover = -1, pinned = -1, mx = 0.5, my = 0.5;
    const probe = { on: false, x: 0, y: 0, fx: 0, fy: 0, tx: 0, ty: 0, t0: 0, hits: [], miss: false };

    const layout = () => {
      const r = mapEl.getBoundingClientRect();
      W = Math.max(10, r.width); H = Math.max(10, r.height); dpr = Math.min(window.devicePixelRatio || 1, 2);
      cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
      wide = matchMedia('(min-width:1021px)').matches;
      const ar = ansEl ? ansEl.getBoundingClientRect() : null;
      resR = ar && ar.left < r.right && ar.top < r.bottom && ar.bottom > r.top && ar.left > r.left ? r.right - ar.left + 26 : 0;
    };
    const base = (p) => {
      const pl = wide ? W * 0.17 : 26, pr = wide ? Math.max(W * 0.07, resR) : 26, pt = wide ? 78 : 58, pb = wide ? 124 : 76;
      return [pl + p.d.x * (W - pl - pr), pt + p.d.y * (H - pt - pb)];
    };
    const place = (t) => {
      for (const p of pts) {
        const [bx, by] = base(p), amp = RM ? 0 : 2.6 * p.z;
        p.x = bx + Math.cos(t * 0.00045 * p.sp + p.ph) * amp + (mx - 0.5) * 14 * (p.z - 0.6);
        p.y = by + Math.sin(t * 0.00052 * p.sp + p.ph * 1.7) * amp + (my - 0.5) * 10 * (p.z - 0.6);
      }
    };
    const draw = (t) => {
      place(t);
      const k = RM ? 1 : 0.11;
      for (const p of pts) { p.a += (p.ta - p.a) * k; p.s += (p.ts - p.s) * (RM ? 1 : 0.16); }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H);
      // registration marks, as on a chart plate
      ctx.strokeStyle = 'rgba(241,236,226,.09)'; ctx.lineWidth = 1; ctx.beginPath();
      for (let x = (wide ? W * 0.17 : 26); x < W - 10; x += 104) for (let y = 62; y < H - 30; y += 104) { ctx.moveTo(x - 4, y + 0.5); ctx.lineTo(x + 4, y + 0.5); ctx.moveTo(x + 0.5, y - 4); ctx.lineTo(x + 0.5, y + 4); }
      ctx.stroke();
      // constellation edges: nearest neighbours in the original vector space
      ctx.lineWidth = 1;
      for (const [a, b] of EDGES) {
        const p = pts[a], q = pts[b], both = p.hit && q.hit;
        ctx.strokeStyle = both ? 'rgba(241,236,226,.5)' : `rgba(190,205,230,${0.05 + 0.1 * Math.min(p.a, q.a)})`;
        ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y); ctx.stroke();
      }
      // probe + beams
      if (probe.on) {
        const el = t - probe.t0, fly = RM ? 1 : clamp(el / 720, 0, 1), e = easeOut(fly);
        const cx = (probe.fx + probe.tx) / 2 + (probe.ty - probe.fy) * 0.22, cy = (probe.fy + probe.ty) / 2 - (probe.tx - probe.fx) * 0.22;
        probe.x = (1 - e) * (1 - e) * probe.fx + 2 * (1 - e) * e * cx + e * e * probe.tx;
        probe.y = (1 - e) * (1 - e) * probe.fy + 2 * (1 - e) * e * cy + e * e * probe.ty;
        if (fly < 1) { // trail
          for (let j = 1; j <= 10; j++) {
            const e2 = easeOut(clamp(fly - j * 0.018, 0, 1));
            const x = (1 - e2) * (1 - e2) * probe.fx + 2 * (1 - e2) * e2 * cx + e2 * e2 * probe.tx, y = (1 - e2) * (1 - e2) * probe.fy + 2 * (1 - e2) * e2 * cy + e2 * e2 * probe.ty;
            ctx.fillStyle = `rgba(241,236,226,${0.32 * (1 - j / 10)})`; ctx.beginPath(); ctx.arc(x, y, 3.2 * (1 - j / 12), 0, 6.283); ctx.fill();
          }
        }
        probe.hits.forEach((pi, n) => {
          const p = pts[pi], pr = RM ? 1 : clamp((el - 640 - n * 120) / 460, 0, 1);
          if (pr <= 0) return;
          const ee = easeOut(pr), x2 = probe.x + (p.x - probe.x) * ee, y2 = probe.y + (p.y - probe.y) * ee;
          const g = ctx.createLinearGradient(probe.x, probe.y, x2, y2);
          g.addColorStop(0, 'rgba(241,236,226,.95)'); g.addColorStop(1, 'rgba(241,236,226,.25)');
          ctx.strokeStyle = g; ctx.lineWidth = 1.6; ctx.beginPath(); ctx.moveTo(probe.x, probe.y); ctx.lineTo(x2, y2); ctx.stroke();
          if (pr >= 1 && !RM) { // travelling pulse
            const u = ((t * 0.0007 + n * 0.27) % 1);
            ctx.fillStyle = 'rgba(255,255,255,.95)'; ctx.beginPath(); ctx.arc(probe.x + (p.x - probe.x) * u, probe.y + (p.y - probe.y) * u, 2, 0, 6.283); ctx.fill();
          }
        });
      }
      // glows
      ctx.globalCompositeOperation = 'lighter';
      for (const p of pts) {
        const g = (p.hit ? 34 : 24) * p.z * p.s;
        ctx.globalAlpha = clamp(p.a * (p.hit ? 1 : 0.8), 0, 1);
        ctx.drawImage(SPR[p.d.k], p.x - g, p.y - g, g * 2, g * 2);
      }
      ctx.globalAlpha = 1; ctx.globalCompositeOperation = 'source-over';
      // cores
      for (const p of pts) {
        const r = (2.7 * p.z + 1.1) * p.s;
        ctx.globalAlpha = clamp(0.25 + p.a * 0.75, 0, 1);
        ctx.fillStyle = COL[p.d.k]; ctx.beginPath(); ctx.arc(p.x, p.y, r, 0, 6.283); ctx.fill();
        ctx.globalAlpha = clamp(p.a, 0, 1) * 0.85; ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.arc(p.x, p.y, r * 0.38, 0, 6.283); ctx.fill();
      }
      ctx.globalAlpha = 1;
      // project labels
      if (W >= 560) {
        ctx.font = '500 10.5px "Geist Mono", ui-monospace, monospace'; ctx.textAlign = 'center'; ctx.textBaseline = 'alphabetic';
        for (const name in groups) {
          const g = groups[name]; let x = 0, top = 1e9, lit = false, al = 0;
          for (const p of g) { x += p.x; top = Math.min(top, p.y); lit = lit || p.hit; al = Math.max(al, p.a); }
          ctx.fillStyle = lit ? 'rgba(255,255,255,.98)' : `rgba(200,208,222,${0.55 * al})`;
          ctx.fillText(name, x / g.length, top - 13);
        }
      }
      // rings and numbers on retrieved passages
      if (probe.on) {
        const el = t - probe.t0;
        probe.hits.forEach((pi, n) => {
          const p = pts[pi], pr = RM ? 1 : clamp((el - 900 - n * 120) / 300, 0, 1);
          if (pr <= 0) return;
          const r = (2.7 * p.z + 1.1) * p.s + 7;
          ctx.strokeStyle = `rgba(241,236,226,${pr})`; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(p.x, p.y, r + (1 - pr) * 10, 0, 6.283); ctx.stroke();
          const bx = p.x + r + 9, by = p.y - r - 5;
          ctx.globalAlpha = pr; ctx.fillStyle = ACC; ctx.beginPath(); ctx.arc(bx, by, 8.5, 0, 6.283); ctx.fill();
          ctx.fillStyle = '#0a0a0b'; ctx.font = '700 10.5px "Geist Mono", ui-monospace, monospace'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
          ctx.fillText(String(n + 1), bx, by + 0.5); ctx.globalAlpha = 1;
        });
        // the query itself
        const el2 = t - probe.t0, fade = probe.miss ? clamp(1 - (el2 - 900) / 900, 0, 1) : 1;
        if (fade > 0) {
          const pulse = RM ? 0.5 : (t * 0.0012) % 1;
          ctx.globalCompositeOperation = 'lighter'; ctx.globalAlpha = fade; ctx.drawImage(SPA, probe.x - 34, probe.y - 34, 68, 68); ctx.globalCompositeOperation = 'source-over';
          ctx.strokeStyle = `rgba(241,236,226,${(1 - pulse) * 0.8 * fade})`; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.arc(probe.x, probe.y, 7 + pulse * (probe.miss ? 40 : 18), 0, 6.283); ctx.stroke();
          ctx.fillStyle = '#fff'; ctx.beginPath(); ctx.arc(probe.x, probe.y, 4.6, 0, 6.283); ctx.fill();
          ctx.globalAlpha = 1;
        }
      }
      // hover ring
      const h = hover >= 0 ? hover : pinned;
      if (h >= 0) { const p = pts[h]; ctx.strokeStyle = 'rgba(255,255,255,.9)'; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.arc(p.x, p.y, (2.7 * p.z + 1.1) * p.s + 6, 0, 6.283); ctx.stroke(); }
    };
    const loop = (t) => { draw(t); raf = running ? requestAnimationFrame(loop) : 0; };
    const start = () => { if (!running) { running = true; raf = requestAnimationFrame(loop); } };
    const stop = () => { running = false; if (raf) cancelAnimationFrame(raf); raf = 0; };

    const targets = () => {
      const active = probe.on && !probe.miss;
      for (const p of pts) {
        p.hit = active && probe.hits.includes(p.i) ? 1 : 0;
        p.ta = active ? (p.hit ? 1 : 0.34) : 0.9;
        p.ts = p.hit ? 1.75 : (p.i === hover || p.i === pinned ? 1.6 : 1);
        if ((p.i === hover || p.i === pinned) && !p.hit) p.ta = 1;
      }
    };
    const showTip = (i) => {
      if (i < 0) { tt.classList.remove('on'); return; }
      const p = pts[i], d = p.d, txt = d.t.length > 230 ? d.t.slice(0, 228).replace(/\s+\S*$/, '') + '…' : d.t;
      tt.innerHTML = `<b><i style="background:${COL[d.k]}"></i>${esc(d.s)}</b>${esc(txt)}`;
      const tw = Math.min(310, W - 16), th = tt.offsetHeight || 120;
      tt.style.left = clamp(p.x + 16, 8, W - tw - 8) + 'px';
      tt.style.top = (p.y + th + 30 > H ? p.y - th - 14 : p.y + 16) + 'px';
      tt.classList.add('on');
    };
    const nearest = (x, y, rad) => {
      let best = -1, bd = rad * rad;
      for (const p of pts) { const dd = (p.x - x) * (p.x - x) + (p.y - y) * (p.y - y); if (dd < bd) { bd = dd; best = p.i; } }
      return best;
    };
    cv.addEventListener('pointermove', (e) => {
      const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
      mx = x / W; my = y / H;
      const n = nearest(x, y, e.pointerType === 'touch' ? 26 : 18);
      if (n !== hover) { hover = n; cv.style.cursor = n >= 0 ? 'pointer' : 'crosshair'; targets(); showTip(n >= 0 ? n : pinned); markCard(n); }
    });
    cv.addEventListener('pointerleave', () => { hover = -1; mx = my = 0.5; targets(); showTip(pinned); markCard(-1); });
    cv.addEventListener('click', (e) => {
      const r = cv.getBoundingClientRect(), n = nearest(e.clientX - r.left, e.clientY - r.top, 26);
      if (n < 0) { pinned = -1; targets(); showTip(-1); return; }
      if (pinned === n || matchMedia('(hover:hover)').matches) { location.hash = C[n].h; return; }
      pinned = n; targets(); showTip(n);
    });
    new ResizeObserver(() => { layout(); if (!running) draw(performance.now()); }).observe(mapEl);
    new IntersectionObserver(([en]) => { en.isIntersecting && !document.hidden ? start() : stop(); }, { rootMargin: '120px' }).observe(mapEl);
    document.addEventListener('visibilitychange', () => { if (document.hidden) stop(); else if (mapEl.getBoundingClientRect().bottom > 0) start(); });
    layout(); targets();
    // fade the field in
    pts.forEach((p) => { p.a = RM ? 0.9 : 0; });

    return {
      query(hitIdx, scores) {
        place(performance.now());
        probe.hits = hitIdx; probe.miss = !hitIdx.length; probe.on = true; probe.t0 = performance.now();
        probe.fx = wide ? W * 0.1 : W * 0.5; probe.fy = wide ? H - 30 : 14;
        if (hitIdx.length) {
          let sx = 0, sy = 0, sw = 0;
          hitIdx.forEach((i, n) => { const [bx, by] = base(pts[i]); const w = scores[n]; sx += bx * w; sy += by * w; sw += w; });
          let tx = sx / sw, ty = sy / sw;
          for (let it = 0; it < 6; it++) for (const i of hitIdx) { // keep clear of the dots it points at
            const [bx, by] = base(pts[i]); let dx = tx - bx, dy = ty - by; const dd = Math.hypot(dx, dy);
            if (dd < 34) { if (dd < 0.01) { dx = 1; dy = -1; } const m = Math.hypot(dx, dy); tx = bx + dx / m * 36; ty = by + dy / m * 36; }
          }
          probe.tx = clamp(tx, 30, W - 30); probe.ty = clamp(ty, 40, H - 40);
        } else { probe.tx = wide ? W * 0.56 : W * 0.5; probe.ty = H * 0.5; }
        pinned = -1; showTip(-1); targets();
        if (!running) draw(performance.now());
      },
      focus(i) { hover = i; targets(); if (!running) draw(performance.now()); },
    };
  })();

  /* ================= Ask ================= */
  const PRESETS = ['RAG at Bank of America', 'LLM evaluation', 'Agents and tool calling', 'Healthcare NLP', 'MLOps and deployment', 'Catching hallucinations'];
  const form = $('#askform'), input = $('#q'), ahead = $('#ahead'), abody = $('#abody'), presets = $('#presets');
  let touched = false;
  function markCard(i) { $$('.card', abody).forEach((c) => c.classList.toggle('hot', +c.dataset.i === i)); }
  const ask = (q) => {
    q = q.trim(); if (!q) return;
    const t0 = performance.now(), res = search(q), ms = performance.now() - t0;
    const hits = res.picked;
    $$('button', presets).forEach((b) => b.setAttribute('aria-pressed', String(b.textContent === q)));
    const time = ms < 0.1 ? 'under 0.1 ms' : ms.toFixed(1) + ' ms';
    if (!hits.length) {
      ahead.innerHTML = `<span><b>0 of ${N} passages</b> clear the floor</span><span class="x">${time}</span>`;
      abody.innerHTML = `<div class="none"><b>No answer, on purpose.</b>Nothing in my résumé or project write-ups matches that closely enough, so this page stays silent instead of guessing. Try one of the example questions, or ask about RAG, agents, evaluation, NLP or MLOps.</div>`;
    } else {
      ahead.innerHTML = `<span><b>${hits.length} passage${hits.length > 1 ? 's' : ''}</b> retrieved from ${N}</span><span class="x">${time}</span>`;
      abody.innerHTML = hits.map((x, n) => {
        const d = C[x.i];
        return `<article class="card" style="--i:${n}" data-i="${x.i}"><div class="card-h"><span class="no">${n + 1}</span><i style="background:${COL[d.k]}"></i>${esc(d.s)}<span class="sc">score ${x.s.toFixed(1)}</span></div><p>${highlight(d.t, res.terms)}</p><a href="${d.h}">Go to source →</a></article>`;
      }).join('');
      $$('.card', abody).forEach((c) => {
        c.addEventListener('pointerenter', () => map && map.focus(+c.dataset.i));
        c.addEventListener('pointerleave', () => map && map.focus(-1));
      });
    }
    if (map) map.query(hits.map((x) => x.i), hits.map((x) => x.s));
  };
  if (form) {
    presets.innerHTML = PRESETS.map((p) => `<button type="button" aria-pressed="false">${esc(p)}</button>`).join('');
    presets.addEventListener('click', (e) => { const b = e.target.closest('button'); if (!b) return; touched = true; input.value = b.textContent; ask(b.textContent); });
    form.addEventListener('submit', (e) => { e.preventDefault(); touched = true; ask(input.value); if (matchMedia('(max-width:1020px)').matches) input.blur(); });
    ['focus', 'input', 'pointerdown'].forEach((ev) => input.addEventListener(ev, () => { touched = true; }));
    ahead.innerHTML = `<span><b>${N} passages</b> indexed</span><span>waiting for a question</span>`;
    // demo: type the first example once
    const demo = () => {
      if (touched) return;
      const q = PRESETS[0];
      if (RM) { input.value = q; ask(q); return; }
      let i = 0;
      const tick = () => { if (touched) return; input.value = q.slice(0, ++i); if (i < q.length) setTimeout(tick, 34); else setTimeout(() => !touched && ask(q), 260); };
      tick();
    };
    setTimeout(demo, 1100);
  }

  /* ================= Page chrome ================= */
  const hdr = $('#hdr');
  const onScroll = () => hdr.classList.toggle('scrolled', scrollY > 24);
  addEventListener('scroll', onScroll, { passive: true }); onScroll();
  const navLinks = $$('.nav a');
  const secIO = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) navLinks.forEach((a) => a.classList.toggle('on', a.getAttribute('href') === '#' + e.target.id)); }), { rootMargin: '-45% 0px -50% 0px' });
  navLinks.forEach((a) => { const s = $(a.getAttribute('href')); if (s) secIO.observe(s); });
  const heroEl = $('#top'); if (heroEl) new IntersectionObserver(([e]) => { if (e.isIntersecting) navLinks.forEach((a) => a.classList.remove('on')); }, { rootMargin: '-45% 0px -50% 0px' }).observe(heroEl);

  const seen = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { e.target.classList.add('in'); seen.unobserve(e.target); e.target.dispatchEvent(new CustomEvent('seen')); } }), { rootMargin: '0px 0px -8% 0px', threshold: 0.06 });
  $$('[data-r]').forEach((el) => seen.observe(el));

  // counters
  const fmt = (v, el) => (el.dataset.sep ? Math.round(v).toLocaleString('en-US') : String(Math.round(v))) + (el.dataset.suffix || '');
  const nums = $('.nums');
  if (nums && !RM) {
    const els = $$('[data-count]', nums); els.forEach((el) => { el.textContent = fmt(0, el); });
    new IntersectionObserver(([e], io) => {
      if (!e.isIntersecting) return; io.disconnect();
      const t0 = performance.now();
      const step = (t) => { const p = clamp((t - t0) / 1500, 0, 1), k = 1 - Math.pow(2, -10 * p); els.forEach((el) => { el.textContent = fmt(+el.dataset.count * (p >= 1 ? 1 : k), el); }); if (p < 1) requestAnimationFrame(step); };
      requestAnimationFrame(step);
    }, { threshold: 0.4 }).observe(nums);
  }
  // copy email
  const copy = $('#copy');
  if (copy) copy.addEventListener('click', async () => { try { await navigator.clipboard.writeText(copy.dataset.copy); copy.textContent = 'Copied'; } catch { copy.textContent = copy.dataset.copy; } setTimeout(() => { copy.textContent = 'Copy email'; }, 1800); });

  /* ================= judgeaudit: release decision ================= */
  const jg = $('#jg');
  if (jg) {
    const J = { a: { raw: [0.593, 0.558, 0.626], eq: [0.503, 0.469, 0.541] }, b: { raw: [0.719, 0.689, 0.748], eq: [0.619, 0.586, 0.654] } };
    const SAY = {
      a: { raw: ['Read raw, this ships v2', 'The interval sits above 0.50, so a team trusting this judge ships v2. But v2 is no better than v1. It is only about twice as long.'], eq: ['Decision: no significant difference', 'With lengths equalised the interval contains 0.50. The win was length bias, and the release is not approved on it.'] },
      b: { raw: ['Read raw, this ships v2', 'v2 really is better in this run, and the raw win rate overstates by how much.'], eq: ['Decision: ship', 'The equalised interval is still above 0.50. A real gain survives the audit, so it removes bias without blocking progress.'] },
    };
    const v = $('#jgv'), ci = $('#jgci'), lab = $('#jgl'), bar = $('#jgbar'), dot = $('#jgdot'), out = $('#jgout'), sw = $('#jgsw');
    let sc = 'a', eq = false, cur = 0.593, anim = 0;
    const pos = (x) => (x - 0.4) / 0.4 * 100;
    const render = () => {
      const [m, lo, hi] = J[sc][eq ? 'eq' : 'raw'];
      bar.style.left = pos(lo) + '%'; bar.style.width = (pos(hi) - pos(lo)) + '%'; dot.style.left = pos(m) + '%';
      ci.textContent = `95% CI ${lo.toFixed(3)} to ${hi.toFixed(3)}`;
      lab.textContent = eq ? 'v2 win rate with answer lengths equalised' : 'v2 win rate, as the judge reports it';
      jg.classList.toggle('flat', lo <= 0.5);
      const s = SAY[sc][eq ? 'eq' : 'raw']; out.innerHTML = `<b>${s[0]}</b>${s[1]}`;
      sw.setAttribute('aria-checked', String(eq));
      $$('.seg button', jg).forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.sc === sc)));
      cancelAnimationFrame(anim);
      const from = cur, t0 = performance.now();
      const step = (t) => { const p = RM ? 1 : clamp((t - t0) / 800, 0, 1); cur = from + (m - from) * easeOut(p); v.textContent = cur.toFixed(3); if (p < 1) anim = requestAnimationFrame(step); };
      anim = requestAnimationFrame(step);
    };
    sw.addEventListener('click', () => { eq = !eq; render(); });
    $$('.seg button', jg).forEach((b) => b.addEventListener('click', () => { sc = b.dataset.sc; render(); }));
    render();
  }

  /* ================= clauseanchor: step through one finding ================= */
  const ca = $('#ca');
  if (ca) {
    const SAY = [
      '<b>The model answers "36 months"</b> and quotes the headline cap in Section 9.1. A reviewer that trusts the model stops here.',
      '<b>The quote is located verbatim</b> at characters 4687 to 4858 of the contract, and the value is parsed again from that span. An unlocated quote would count as nothing.',
      '<b>The override scan reads every clause</b> and finds "Notwithstanding Section 9.1" in Section 7.6, which the model never quoted. It overrides the headline cap.',
      '<b>Operative value: 4 months.</b> Both anchors go in the report.<span class="row"><span>Liability cap</span><span class="bad">✕ RED</span><span>4 months</span><span>§7.6</span><span>3916–4038</span><span class="bad">CONFLICT</span></span>',
    ];
    const say = $('#casay'), btns = $$('.steps button', ca);
    let timer = 0;
    const go = (n) => { ca.dataset.step = n; say.innerHTML = SAY[n - 1]; btns.forEach((b) => (+b.dataset.st === n ? b.setAttribute('aria-current', 'step') : b.removeAttribute('aria-current'))); };
    btns.forEach((b) => b.addEventListener('click', () => { clearInterval(timer); go(+b.dataset.st); }));
    go(RM ? 4 : 1);
    if (!RM) ca.closest('[data-r]').addEventListener('seen', () => { let n = 1; timer = setInterval(() => { n++; go(n); if (n >= 4) clearInterval(timer); }, 2600); });
  }

  /* ================= chartfaith: recall bars ================= */
  const cfb = $('#cfbars');
  if (cfb) {
    const R = [['Dose', 1, 0.312], ['Laterality', 1, 0.162], ['Negation', 1, 0.405], ['Date', 1, 0.125], ['Unsupported', 1, 0.971]];
    cfb.innerHTML = R.map(([n, m, b]) => `<div class="brow"><span>${n}</span><div class="bar m"><i data-w="${m * 100}"></i><b>${m.toFixed(3)}</b></div><div class="bar b"><i data-w="${b * 100}"></i><b>${b.toFixed(3)}</b></div></div>`).join('');
    $('#cftable').innerHTML = `<table><thead><tr><th>Error type</th><th class="n">chartfaith</th><th class="n">Similarity baseline</th></tr></thead><tbody>${R.map(([n, m, b]) => `<tr><td>${n}</td><td class="n">${m.toFixed(3)}</td><td class="n">${b.toFixed(3)}</td></tr>`).join('')}</tbody></table>`;
    const fill = () => $$('i[data-w]', cfb).forEach((i) => { i.style.width = `calc(${i.dataset.w}% - 54px)`; });
    if (RM) fill(); else cfb.closest('[data-r]').addEventListener('seen', () => setTimeout(fill, 250));
  }

  /* ================= stalefact: trace + line chart ================= */
  const tr = $('#trace');
  if (tr) {
    const gold = [7181, 7181, 7181, 1717, 1717, 1717, 1717];
    const cell = (v, st) => `<div class="${st === 'stale' ? 'st' : ''}">${v}<small>${st}</small></div>`;
    tr.innerHTML = '<div class="h"></div>' + gold.map((_, i) => `<div class="h">call ${i + 1}</div>`).join('')
      + '<div class="l">In force</div>' + gold.map((g, i) => `<div class="g${i === 3 ? ' chg' : ''}">${g}<small>${i === 3 ? 'changed' : '&nbsp;'}</small></div>`).join('')
      + '<div class="l">Rolling summary</div>' + gold.map((g) => cell(7181, g === 7181 ? 'correct' : 'stale')).join('')
      + '<div class="l">Fact ledger</div>' + gold.map((g) => cell(g, 'correct')).join('');
  }
  const lc = $('#lc');
  if (lc) {
    const B = [128, 256, 512, 1024];
    const S = [
      { n: 'Fact ledger', v: [96.4, 96.4, 96.4, 96.4], c: ACC, w: 3, d: '', ly: -12 },
      { n: 'Ledger + window hybrid', v: [83.9, 96.7, 96.9, 97.4], c: '#a39f96', w: 1.5, d: '', ly: 20 },
      { n: 'Rolling summary', v: [26.2, 57.7, 88.3, 97.4], c: '#a39f96', w: 1.5, d: '7 5', ly: 22, li: 2 },
      { n: 'Sliding window', v: [16.0, 32.4, 55.9, 82.0], c: '#a39f96', w: 1.5, d: '1.5 5', ly: 22, li: 2 },
    ];
    const VW = clamp(Math.round(lc.clientWidth || 560), 300, 560), VH = Math.round(Math.max(250, VW * 0.607)), NAR = VW < 440, L = 44, Rr = 18, T = 18, Bm = 40, X = (i) => L + i * (VW - L - Rr) / 3, Y = (v) => T + (100 - v) / 100 * (VH - T - Bm);
    let s = `<svg viewBox="0 0 ${VW} ${VH}" role="img" aria-label="Line chart: share of facts retained by four memory strategies at budgets of 128, 256, 512 and 1,024 tokens. The fact ledger holds 96.4% at every budget."><defs><clipPath id="lcc"><rect x="0" y="0" width="${RM ? VW : 0}" height="${VH}"/></clipPath></defs>`;
    for (const g of [0, 25, 50, 75, 100]) s += `<line x1="${L}" x2="${VW - Rr}" y1="${Y(g)}" y2="${Y(g)}" stroke="rgba(255,255,255,.08)"/><text x="${L - 10}" y="${Y(g) + 4}" text-anchor="end" font-size="11" fill="#85817a" font-family="Geist Mono,monospace">${g}%</text>`;
    B.forEach((b, i) => { s += `<text x="${X(i)}" y="${VH - 14}" text-anchor="${i === 3 ? 'end' : i ? 'middle' : 'start'}" font-size="11" fill="#85817a" font-family="Geist Mono,monospace">${b.toLocaleString('en-US')}${i === 3 && !NAR ? ' tokens' : ''}</text>`; });
    s += `<line id="lcx" x1="0" x2="0" y1="${T}" y2="${VH - Bm}" stroke="rgba(255,255,255,.35)" stroke-dasharray="3 4" opacity="0"/><g clip-path="url(#lcc)">`;
    for (const q of [...S].reverse()) {
      s += `<polyline fill="none" stroke="${q.c}" stroke-width="${q.w}" stroke-linejoin="round" stroke-linecap="round" ${q.d ? `stroke-dasharray="${q.d}"` : ''} points="${q.v.map((v, i) => X(i) + ',' + Y(v)).join(' ')}"/>`;
      q.v.forEach((v, i) => { s += `<circle cx="${X(i)}" cy="${Y(v)}" r="4.2" fill="${q.c}" stroke="#0e0e10" stroke-width="2"/>`; });
      const li = q.li || 0; if (!NAR) s += `<text x="${X(li) + (q.an ? 2 : 10)}" y="${Y(q.v[li]) + q.ly}" text-anchor="${q.an || 'start'}" font-size="12" fill="#d9d4ca" font-family="Geist,sans-serif" font-weight="500">${q.n}</text>`;
    }
    s += `</g><rect id="lch" x="${L - 20}" y="0" width="${VW - L - Rr + 40}" height="${VH}" fill="transparent"/></svg><div class="tip" id="lct"></div>`;
    if (NAR) s += '<ul class="lc-key">' + S.map((q) => `<li><svg width="30" height="8" aria-hidden="true"><line x1="1" x2="29" y1="4" y2="4" stroke="${q.c}" stroke-width="${q.w}" stroke-linecap="round" ${q.d ? `stroke-dasharray="${q.d}"` : ''}/></svg>${q.n}</li>`).join('') + '<li class="u">Across: memory budget in tokens</li></ul>';
    lc.innerHTML = s;
    const tip = $('#lct'), xl = $('#lcx'), hit = $('#lch'), svg = $('svg', lc);
    const show = (i) => {
      xl.setAttribute('x1', X(i)); xl.setAttribute('x2', X(i)); xl.setAttribute('opacity', 1);
      tip.innerHTML = `<b>${B[i].toLocaleString('en-US')}-token budget</b>` + S.map((q) => `<span>${q.n}<i>${q.v[i].toFixed(1)}%</i></span>`).join('');
      const fr = X(i) / VW; tip.style.left = fr > 0.55 ? 'auto' : `calc(${fr * 100}% + 14px)`; tip.style.right = fr > 0.55 ? `calc(${(1 - fr) * 100}% + 14px)` : 'auto';
      tip.style.top = '34%'; tip.classList.add('on');
    };
    hit.addEventListener('pointermove', (e) => { const r = svg.getBoundingClientRect(), x = (e.clientX - r.left) / r.width * VW; show(clamp(Math.round((x - L) / ((VW - L - Rr) / 3)), 0, 3)); });
    hit.addEventListener('pointerleave', () => { tip.classList.remove('on'); xl.setAttribute('opacity', 0); });
    $('#lctable').innerHTML = `<table><thead><tr><th>Strategy</th>${B.map((b) => `<th class="n">${b}</th>`).join('')}</tr></thead><tbody>${S.map((q) => `<tr><td>${q.n}</td>${q.v.map((v) => `<td class="n">${v.toFixed(1)}%</td>`).join('')}</tr>`).join('')}</tbody></table>`;
    if (!RM) lc.closest('[data-r]').addEventListener('seen', () => { const rc = $('#lcc rect', lc), t0 = performance.now(); const step = (t) => { const p = clamp((t - t0 - 250) / 1400, 0, 1); rc.setAttribute('width', VW * easeOut(p)); if (p < 1) requestAnimationFrame(step); }; requestAnimationFrame(step); });
  }
})();
