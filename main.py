# Vibration trend classifier: log-space floor removal, robust model scan.
import json, math, os, glob, bisect
from statistics import median as med

def q(a, p):
    a = sorted(a); return a[min(len(a) - 1, max(0, int(p * len(a))))]

def floor_thr(t, y):
    # Threshold separating low inactive floor readings, or None.
    s = sorted(y); n = len(y)
    gaps = [(s[i + 1] - s[i], i) for i in range(n - 1) if i + 1 <= n - 4]
    if not gaps: return None
    g, i = max(gaps)
    if g < 0.18: return None
    thr = (s[i] + s[i + 1]) / 2
    lo = [j for j in range(n) if y[j] <= thr]; hi = [j for j in range(n) if y[j] > thr]
    if len(hi) < 4: return None
    diff = med([y[j] for j in hi]) - med([y[j] for j in lo])
    if diff < 0.45: return None
    lo_t = [t[j] for j in lo]; hi_t = [t[j] for j in hi]
    hi_span = max(hi_t) - min(hi_t); lo_span = max(lo_t) - min(lo_t)
    # Elevated block surrounded by baseline: a spike, not a floor, when the
    # block itself is substantial; a short burst is active data amid floor.
    if lo[0] < hi[0] and lo[-1] > hi[-1]:
        pre = [j for j in lo if j < hi[0]]; post = [j for j in lo if j > hi[-1]]
        if len(pre) >= 6 and len(post) >= 6 and len(hi) >= 7 and hi_span >= 5 and diff < 0.75:
            return None
    # Low readings only before high ones: a step up, unless the high part is
    # too short to confirm a change, the drop is floor-sized, or the low
    # part is sampled much more sparsely (inactive logging).
    if lo[-1] < hi[0]:
        if len(hi) < 15 or hi_span < 14 or diff >= 0.85: return thr
        dens_lo = len(lo) / (lo_span + 1); dens_hi = len(hi) / (hi_span + 1)
        return thr if dens_lo < 0.45 * dens_hi else None
    return thr

def clean(idx, t, y):
    # Drop isolated glitches and brief restart transients from active points.
    keep = [True] * len(y)
    for i in range(len(y)):
        left = y[max(0, i - 3):i]; right = y[i + 1:i + 4]
        if len(left) >= 2 and len(right) >= 2:
            ml, mr = med(left), med(right)
            if abs(ml - mr) < 0.4 * abs(y[i] - (ml + mr) / 2) and abs(y[i] - (ml + mr) / 2) > 0.28:
                keep[i] = False
        elif i == len(y) - 1 and len(left) >= 3 and abs(y[i] - med(left)) > 0.35:
            keep[i] = False
    pts = [(idx[i], t[i], y[i]) for i in range(len(y)) if keep[i]]
    out = []
    i = 0
    while i < len(pts):
        j = i
        while j + 1 < len(pts) and pts[j + 1][1] - pts[j][1] <= 5 and pts[j + 1][0] - pts[j][0] <= 2:
            j += 1
        seg = pts[i:j + 1]
        if len(seg) >= 8:
            base = med([p[2] for p in seg[3:10]])
            k = 0
            while k < 3 and seg[k][2] > base + 0.14 and seg[k][1] - seg[0][1] <= 4:
                k += 1
            if k and seg[k - 1][2] > seg[min(k, len(seg) - 1)][2]:
                seg = seg[k:]
        out += seg; i = j + 1
    return out

def bins(pts):
    # Aggregate to at most ~160 time bins (median level) for the model scan.
    if len(pts) <= 160:
        return [(p[1], p[2], 1.0) for p in pts]
    t0, t1 = pts[0][1], pts[-1][1]; w = (t1 - t0) / 160 or 1
    groups = {}
    for _, ti, yi in pts: groups.setdefault(int((ti - t0) / w), []).append((ti, yi))
    return [(sum(a for a, _ in g) / len(g), med([b for _, b in g]), min(9.0, float(len(g))))
            for _, g in sorted(groups.items())]

def fit_sse(bs, pred):
    return sum(w * (yi - pred(ti)) ** 2 for ti, yi, w in bs)

def solve(a, b):
    # Small dense linear solve (Gaussian elimination), None if singular.
    n = len(b); m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        r = max(range(c, n), key=lambda r: abs(m[r][c]))
        if abs(m[r][c]) < 1e-12: return None
        m[c], m[r] = m[r], m[c]
        for r in range(n):
            if r != c:
                f = m[r][c] / m[c][c]
                for k in range(c, n + 1): m[r][k] -= f * m[c][k]
    return [m[i][n] / m[i][i] for i in range(n)]

def ls(bs, basis):
    # Weighted least squares for basis functions of t; returns (sse, coefs).
    k = len(basis)
    a = [[0.0] * k for _ in range(k)]; b = [0.0] * k
    for ti, yi, w in bs:
        f = [fn(ti) for fn in basis]
        for i in range(k):
            b[i] += w * f[i] * yi
            for j in range(k): a[i][j] += w * f[i] * f[j]
    c = solve(a, b)
    if c is None: return 1e18, None
    return fit_sse(bs, lambda ti: sum(ci * fn(ti) for ci, fn in zip(c, basis))), c

def ls2(bs, f):
    # Weighted LS for y ~ a + b*f(t): closed form, returns (sse, [a, b]).
    sw = sf = sff = sy = sfy = syy = 0.0
    for (ti, yi, w), fi in zip(bs, f):
        sw += w; sf += w * fi; sff += w * fi * fi
        sy += w * yi; sfy += w * fi * yi; syy += w * yi * yi
    det = sw * sff - sf * sf
    if abs(det) < 1e-12: return 1e18, None
    b = (sw * sfy - sf * sy) / det; a = (sy - b * sf) / sw
    return syy - a * sy - b * sfy, [a, b]

def scan(pts):
    # Best confirmed-change model vs constant. Returns (label, onset) or None.
    bs = bins(pts); B = len(bs); pt = [p[1] for p in pts]
    if B < 12: return None
    ts = [b[0] for b in bs]
    sse0, _ = ls(bs, [lambda ti: 1.0])
    # Noise scale from successive differences (robust to level/trend).
    dif = [abs(bs[i + 1][1] - bs[i][1]) for i in range(B - 1)]
    sig = max(0.008, 1.4826 * med(dif) / math.sqrt(2)) if dif else 0.03
    pen = 2.2 * math.log(B)
    def score(sse, k):
        return B * math.log(max(sse, B * 0.006 ** 2) / B) + k * pen
    best = (score(sse0, 1), 'no_change', None, 0.0)
    rise_cands = []
    # Candidate onsets: enough raw points/span before and after.
    for oi in range(B):
        to = ts[oi]
        ci = bisect.bisect_left(pt, to)
        if ci < 6 or len(pts) - ci < 7: continue
        if pt[ci - 1] - pt[0] < 10 or pt[-1] - pt[ci] < 14: continue
        pre = pts[:ci]; post = pts[ci:]
        # Step / finite ramp to a plateau.
        for ramp in (0.0, 3.0, 7.0, 14.0):
            if ramp == 0:
                f = [1.0 if ti >= to else 0.0 for ti in ts]
            else:
                f = [min(1.0, max(0.0, (ti - to) / ramp)) for ti in ts]
            sse, c = ls2(bs, f)
            if c and c[1] > max(0.055, 3.5 * sig / math.sqrt(min(len(pre), len(post)))):
                cand = (score(sse, 3), 'step_stable', to, c[1])
                if cand[0] < best[0]: best = cand
        # Sustained rise: shape models from onset to the end level
        # (slowing, linear, accelerating, two-stage).
        dur = max(1.0, ts[-1] - to)
        for p in (0.5, 1.0, 2.0, -1.0):
            def shape(ti, to=to, dur=dur, p=p):
                u = min(1.0, max(0.0, (ti - to) / dur))
                if p < 0:
                    return 0.5 * min(1.0, 2.5 * u) + 0.5 * max(0.0, (u - 0.55) / 0.45)
                return u ** p
            sse, c = ls(bs, [lambda ti: 1.0, shape,
                             lambda ti, to=to: 1.0 if to - 15 <= ti < to else 0.0])
            if c and c[1] > max(0.09, 4 * sig):
                rise_cands.append((score(sse, 5), 'sustained_rise', to, c[1]))
    if rise_cands:
        # Early onsets often tie with the true one (a pre-rise operating
        # plateau fits a slow shape); prefer the latest near-tied onset.
        floor_score = min(c[0] for c in rise_cands)
        cand = max((c for c in rise_cands if c[0] <= floor_score + 0), key=lambda c: c[2])
        if cand[0] < best[0]: best = cand
    # Spike: elevated middle segment, recovery toward the earlier baseline.
    # Segment means via prefix sums over bins.
    pw = [0.0]; py = [0.0]; pyy = [0.0]
    for ti, yi, w in bs:
        pw.append(pw[-1] + w); py.append(py[-1] + w * yi); pyy.append(pyy[-1] + w * yi * yi)
    def seg(i, j):  # bins [i, j): (mean, sse)
        w = pw[j] - pw[i]; m = (py[j] - py[i]) / w
        return m, (pyy[j] - pyy[i]) - w * m * m
    for i in range(2, B):
        ci = bisect.bisect_left(pt, ts[i])
        if ci < 6 or pt[ci - 1] - pt[0] < 10: continue
        if len(pts) - ci < 7 or pt[-1] - pt[ci] < 14: continue
        m0, s0 = seg(0, i)
        for j in range(i + 2, B - 2):
            if ts[j] - ts[i] < 3: continue
            m1, s1 = seg(i, j); m2, s2 = seg(j, B)
            elev = m1 - m0
            if elev < max(0.07, 4 * sig): continue
            if m2 > m0 + 0.45 * elev: continue  # must mostly recover
            cand = (score(s0 + s1 + s2, 5), 'spike_recovery', ts[i], elev)
            if cand[0] < best[0]: best = cand
    # Spike as a smooth bump (segment means dilute a peaked elevation).
    for oi in range(B):
        to = ts[oi]; ci = bisect.bisect_left(pt, to)
        if ci < 6 or pt[ci - 1] - pt[0] < 10: continue
        if len(pts) - ci < 7 or pt[-1] - pt[ci] < 14: continue
        for dur in (7.0, 14.0, 21.0, 35.0, 56.0):
            if to + dur > ts[-1] - 2: continue
            f = [max(0.0, math.sin(math.pi * (ti - to) / dur)) ** 0.7 if to <= ti <= to + dur else 0.0
                 for ti in ts]
            sse, c = ls2(bs, f)
            if c and c[1] > max(0.07, 4 * sig):
                cand = (score(sse, 5), 'spike_recovery', to, c[1])
                if cand[0] < best[0]: best = cand
    if best[1] == 'no_change': return None
    # Require a clear win over the constant model.
    if score(sse0, 1) - best[0] < 6: return None
    label, to, mag = best[1], best[2], best[3]
    pre = [p[2] for p in pts if p[1] < to]; post = [p for p in pts if p[1] >= to]
    base = med(pre[-30:]) if pre else bs[0][1]
    if label in ('step_stable', 'sustained_rise') and len(post) >= 9:
        # Thirds of the post-onset span: still climbing at the end means a
        # rise; flat after the middle means a plateau (step).
        t_end = post[-1][1]; w3 = (t_end - to) / 3
        thirds = []
        for a in range(3):
            seg_y = [p[2] for p in post if to + a * w3 <= p[1] < to + (a + 1) * w3 or a == 2 and p[1] >= to + 2 * w3]
            thirds.append(med(seg_y) if seg_y else base)
        if label == 'step_stable' and thirds[2] - thirds[0] > max(0.07, 0.4 * mag) and thirds[2] >= thirds[1]:
            label = 'sustained_rise'
        elif label == 'sustained_rise' and thirds[1] - base > 0.6 * mag and thirds[2] - thirds[1] < 0.25 * (thirds[1] - base):
            label = 'step_stable'
    # Onset refinement: walk back from the fitted split to where the level
    # first departs the immediate pre-onset baseline.
    at_onset = [p[2] for p in pts if to <= p[1] <= to + 3]
    if label == 'spike_recovery' and at_onset and med(at_onset) > base + 0.5 * mag:
        thr_y = base + max(0.03, 0.15 * mag)
        cand = [p[1] for p in pts if p[1] <= to + 2 and p[2] > thr_y]
        # Sustained departure: median of the following week above threshold.
        for ti in cand:
            nxt = [p[2] for p in pts if ti <= p[1] <= ti + 7]
            if len(nxt) >= 2 and med(nxt) > thr_y and ti > to - 25:
                to = ti; break
    else:
        # Abrupt step: onset may fall in the gap before the first high point.
        before = [p[1] for p in pts if p[1] < to]
        if before and to - before[-1] > 1:
            to = (to + before[-1]) / 2
    return label, to

def tail_departure(pts, raw_t):
    # Rule C: 2-5 elevated active readings only at the very end.
    # Returns (tail_size, is_rule_c); tail_size 0 means no elevated tail.
    if len(pts) < 17: return 0, False
    dif = [abs(pts[i + 1][2] - pts[i][2]) for i in range(len(pts) - 1)]
    sig = max(0.01, 1.4826 * med(dif) / math.sqrt(2)) if dif else 0.03
    for k in (5, 4, 3, 2):
        tail, pre = pts[-k:], pts[:-k]
        base = q([p[2] for p in pre[-40:]], 0.35)
        elev = med([p[2] for p in tail]) - base
        if elev < max(0.09, min(0.18, 5 * sig)): continue
        if min(p[2] for p in tail) < base + 0.45 * elev: continue
        if pre[-1][2] > base + 0.45 * elev: continue  # departure started earlier
        # Return to an earlier high operating regime is not a departure.
        if q([p[2] for p in pre], 0.9) > base + 0.12 and med([p[2] for p in tail]) <= q([p[2] for p in pre], 0.9) + 0.03:
            return k, False
        # Restart transient: elevated right after a gap/floor and decaying.
        gap = tail[0][1] - pre[-1][1] > 5 or tail[0][0] - pre[-1][0] > 2
        if gap and tail[0][2] - tail[-1][2] > 0.5 * elev: return k, False
        mid = (pre[-1][1] + tail[0][1]) / 2
        return k, raw_t[-1] - mid < 7
    return 0, False

def classify(t, v):
    y = [math.log10(max(x, 1e-12)) for x in v]
    thr = floor_thr(t, y)
    act = [i for i in range(len(t)) if thr is None or y[i] > thr]
    at = [t[i] for i in act]; ay = [y[i] for i in act]
    if len(act) < 15 or (at and at[-1] - at[0] < 14):
        return 'insufficient_data', None
    pts = clean(act, at, ay)
    if len(pts) < 12:
        return 'insufficient_data', None
    k, is_c = tail_departure(pts, at)
    if is_c:
        # An earlier confirmed change still takes its own label.
        head = pts[:-k]
        earlier = scan(head) if len(head) >= 12 else None
        if earlier and earlier[1] < pts[-k - 4][1]:
            return earlier
        return 'insufficient_data', None
    # An elevated tail that is not rule C must not manufacture a step.
    found = scan(pts[:-k] if k else pts)
    if found: return found
    return 'no_change', None

def main():
    inp = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    out = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(out, exist_ok=True)
    for path in sorted(glob.glob(os.path.join(inp, '*.in'))):
        with open(path, encoding='utf-8') as f:
            d = json.load(f)
        label, onset = classify(d['timestamps'], d['values'])
        stem = os.path.splitext(os.path.basename(path))[0]
        with open(os.path.join(out, stem + '.out'), 'w', encoding='utf-8') as f:
            f.write(json.dumps({'label': label, 'onset_time': onset}) + '\n')

if __name__ == '__main__':
    main()
