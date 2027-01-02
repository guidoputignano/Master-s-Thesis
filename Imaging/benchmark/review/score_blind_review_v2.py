"""Score exports of the blind review page (blind_review_v2.html).

Precision (part 1). Each answered item is linked through the hidden key (blind_review_v2_key.json) to its
method, series and agreement stratum. Unsure answers are counted separately and left out of the rate.
Per method the precision is post-stratified: the yes-rate of each series x stratum cell is weighted by the
number of interior objects of that method in the cell (stratum_n in the key), as in Guido's
build_verdicts.py. Intervals: a Wilson interval on the raw answers, and a 95 % interval from Beta draws
(Jeffreys prior) combined with the stratum weights (posterior median and 95 % interval). Results are also given per series.

Recall (part 2). The reviewer's dots on each recall crop are the reference cells. For every method, dots and
predicted objects of the central 512 x 512 crop are matched one-to-one: a dot matches an object when it lies
inside it or within 3 px of it. recall = matched dots / dots. Predicted objects that contain no dot are
counted as unmatched predictions (a precision check that does not depend on the verdicts).
Only crops marked done are scored.

Several exports (for example Guido and a second reviewer) can be given together; each is scored separately,
and for items answered by both reviewers the agreement is reported.

Usage: python score_blind_review_v2.py EXPORT.json [EXPORT2.json ...] [--key KEY.json] [--out DIR]
"""
import os, sys, json, argparse, itertools
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import distance_transform_edt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, '/data/eth_images/work')
from segment_bench import MASKS
sys.path.insert(0, HERE)
from build_blind_review_v2 import load_methods, METHODS  # noqa: E402

CROP = (slice(256, 768), slice(256, 768))


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def parse(path):
    t = open(path).read().strip()
    return json.loads(t[t.find('{'):t.rfind('}') + 1])


def answer_of(v):
    if isinstance(v, dict):
        return v.get('a')
    return v


def stratified(cells, rng, n_draw=200000):
    """cells: list of (weight_population, yes, n). Returns weighted estimate and 95 % interval."""
    cells = [c for c in cells if c[2] > 0]
    if not cells:
        return np.nan, np.nan, np.nan
    w = np.array([c[0] for c in cells], float); w /= w.sum()
    k = np.array([c[1] for c in cells], float); n = np.array([c[2] for c in cells], float)
    draws = rng.beta(k + 0.5, n - k + 0.5, size=(n_draw, len(k))) @ w
    lo, med, hi = np.percentile(draws, [2.5, 50, 97.5])
    return float(med), float(lo), float(hi)


def precision(ex, key, rng):
    items = pd.DataFrame(key['precision_items'])
    pop = pd.DataFrame(key['strata_population'])
    ans = {i: answer_of(v) for i, v in ex.get('answers', {}).items()}
    items['answer'] = items.id.map(ans)
    rows = []
    scopes = [('all series', items, pop)] + [(s, items[items.series == s], pop[pop.series == s]) for s in sorted(items.series.unique())]
    for scope, it, pp in scopes:
        for m, g in it.groupby('method'):
            yn = g[g.answer.isin(['yes', 'no'])]
            k, n = int((yn.answer == 'yes').sum()), len(yn)
            p, lo, hi = wilson(k, n)
            cells = []
            for _, pr in pp[pp.method == m].iterrows():
                c = yn[(yn.series == pr.series) & (yn.stratum == pr.stratum)]
                cells.append((pr.stratum_n, int((c.answer == 'yes').sum()), len(c)))
            est, slo, shi = stratified(cells, rng)
            rows.append(dict(scope=scope, method=m, items=len(g), answered_yes_no=n, yes=k,
                             unsure=int((g.answer == 'unsure').sum()), unanswered=int(g.answer.isna().sum()),
                             yes_rate=p, wilson_lo=lo, wilson_hi=hi,
                             precision_stratified=est, strat_lo=slo, strat_hi=shi,
                             strata_with_answers=sum(1 for c in cells if c[2] > 0), strata=len(cells)))
    return pd.DataFrame(rows), items


def match_dots(dots, lab, radius=3):
    ids = np.unique(lab); ids = ids[ids > 0]
    if not dots or not len(ids):
        return 0, len(dots), len(ids)
    H, W = lab.shape
    dist = {int(i): distance_transform_edt(lab != i) for i in ids}
    cost = np.full((len(dots), len(ids)), 1e6)
    for a, (x, y) in enumerate(dots):
        xi, yi = int(round(x)), int(round(y))
        if not (0 <= xi < W and 0 <= yi < H):
            continue
        for b, i in enumerate(ids):
            dd = dist[int(i)][yi, xi]
            if dd <= radius:
                cost[a, b] = dd
    r, c = linear_sum_assignment(cost)
    matched = int(sum(cost[i, j] < 1e6 for i, j in zip(r, c)))
    return matched, len(dots), len(ids)


def recall(ex, key):
    rows = []
    kf = {r['id']: r for r in key['recall_fields']}
    cache = {}
    for rid, rf in ex.get('recall', {}).items():
        if rid not in kf:
            continue
        f = kf[rid]
        if f['key'] not in cache:
            cache[f['key']] = load_methods(f['key'])
        for m in METHODS:
            lab = cache[f['key']][m][CROP]
            matched, nd, npred = match_dots(rf.get('dots', []), lab)
            rows.append(dict(recall_field=rid, key=f['key'], series=f['series'], condition=f['condition'],
                             magnification=f['magnification'], done=bool(rf.get('done')), method=m,
                             dots=nd, matched=matched, missed_by_method=nd - matched, pred_objects=npred,
                             pred_without_dot=npred - matched,
                             recall=matched / nd if nd else np.nan,
                             dot_precision=matched / npred if npred else np.nan))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('exports', nargs='+')
    ap.add_argument('--key', default='/workspace/endothelium-paper/imaging/review/blind_review_v2_key.json')
    ap.add_argument('--out', default='/workspace/endothelium-paper/imaging/review/blind_v2_scored')
    args = ap.parse_args()
    key = json.load(open(args.key))
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(0)
    all_items = {}
    pd.set_option('display.width', 250)
    for path in args.exports:
        ex = parse(path)
        if ex.get('format') != 'blind_review_v2':
            print('warning: unexpected format in', path)
        who = (ex.get('reviewer') or os.path.splitext(os.path.basename(path))[0]).strip() or 'reviewer'
        tag = ''.join(ch if ch.isalnum() else '_' for ch in who)
        pr, items = precision(ex, key, rng)
        rc = recall(ex, key)
        all_items[who] = items.set_index('id').answer
        pr.to_csv(os.path.join(args.out, f'precision_{tag}.csv'), index=False)
        rc.to_csv(os.path.join(args.out, f'recall_per_field_{tag}.csv'), index=False)
        print(f'\n=== reviewer {who}: complete={ex.get("complete")}, unanswered={len(ex.get("unanswered", []))}, '
              f'recall crops not done={len(ex.get("recall_not_done", []))}')
        cols = ['scope', 'method', 'answered_yes_no', 'yes', 'unsure', 'yes_rate', 'wilson_lo', 'wilson_hi',
                'precision_stratified', 'strat_lo', 'strat_hi']
        print(pr[cols].round(3).to_string(index=False))
        if len(rc):
            use = rc[rc.done]
            summ = []
            for (s, m), g in list(use.groupby(['series', 'method'])) + [(('all', m), g) for m, g in use.groupby('method')]:
                dots, mt, npred = g.dots.sum(), g.matched.sum(), g.pred_objects.sum()
                summ.append(dict(series=s, method=m, crops=len(g), dots=dots, matched=mt,
                                 recall=mt / dots if dots else np.nan, pred_objects=npred,
                                 dot_precision=mt / npred if npred else np.nan))
            sm = pd.DataFrame(summ)
            sm.to_csv(os.path.join(args.out, f'recall_summary_{tag}.csv'), index=False)
            print(f'recall crops done: {use.recall_field.nunique()} of {len(key["recall_fields"])}')
            print(sm.round(3).to_string(index=False))
    if len(all_items) >= 2:
        rows = []
        for a, b in itertools.combinations(all_items, 2):
            x, y = all_items[a], all_items[b]
            both = x.notna() & y.notna()
            rows.append(dict(reviewer_a=a, reviewer_b=b, items_both_answered=int(both.sum()),
                             same_answer=int((x[both] == y[both]).sum()),
                             agreement=float((x[both] == y[both]).mean()) if both.sum() else np.nan))
        ag = pd.DataFrame(rows)
        ag.to_csv(os.path.join(args.out, 'reviewer_agreement.csv'), index=False)
        print('\nagreement between reviewers:')
        print(ag.round(3).to_string(index=False))
    print('\nwritten to', args.out)


if __name__ == '__main__':
    main()
