"""Agreement between reviewers of the blind review v2 precision items (part 1).

Reads several exports in the blind_review_v2 format (Guido and the AI reviewers) and the hidden key, and writes:
  * per_method_precision.csv: per reviewer and method, yes / no / unsure counts, raw yes-rate with Wilson
    interval, and the post-stratified precision (series x agreement stratum weighted by stratum_n) with its
    95 % interval, as in score_blind_review_v2.py;
  * pairwise_agreement.csv: percent agreement and Cohen's kappa for each pair, both on items where both
    reviewers answered yes or no, and on all items with unsure as a third category;
  * fleiss_kappa.csv: Fleiss' kappa across all reviewers, yes/no items only and with unsure;
  * majority_vote_precision.csv: per method, precision from the majority answer of the reviewers
    (yes if more reviewers said yes than no, no if more said no; unsure counts as no vote; ties excluded);
  * ai_vs_gp_disagreements.csv: items where an AI reviewer disagrees with GP, with method and series;
  * ai_vs_gp_disagreements_by_method.csv: counts of those disagreements per method and AI reviewer;
  * item_answers.csv: every item with method, series, stratum and the answer of each reviewer.

Usage: python reviewer_agreement.py EXPORT.json [EXPORT.json ...] [--key KEY.json] [--out DIR] [--reference GP]
"""
import os, sys, json, argparse, itertools
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from score_blind_review_v2 import wilson, stratified, parse, answer_of  # noqa: E402


def cohen_kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    if n == 0:
        return np.nan, np.nan
    po = float((a == b).mean())
    cats = sorted(set(a) | set(b))
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return po, (po - pe) / (1 - pe) if pe < 1 else np.nan


def fleiss_kappa(table):
    """table: n_items x n_categories counts."""
    table = np.asarray(table, float)
    n_items, _ = table.shape
    n_raters = table.sum(1)
    keep = n_raters >= 2
    table, n_raters = table[keep], n_raters[keep]
    if len(table) == 0:
        return np.nan
    P = ((table ** 2).sum(1) - n_raters) / (n_raters * (n_raters - 1))
    p = table.sum(0) / table.sum()
    Pe = (p ** 2).sum()
    return float((P.mean() - Pe) / (1 - Pe)) if Pe < 1 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('exports', nargs='+')
    ap.add_argument('--key', default='/workspace/endothelium-paper/imaging/review/blind_review_v2_key.json')
    ap.add_argument('--out', default='/workspace/endothelium-paper/imaging/review/blind_v2_agreement')
    ap.add_argument('--reference', default='GP')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    key = json.load(open(args.key))
    items = pd.DataFrame(key['precision_items'])[['id', 'series', 'condition', 'method', 'stratum', 'stratum_n']]
    pop = pd.DataFrame(key['strata_population'])
    reviewers = []
    for path in args.exports:
        ex = parse(path)
        who = (ex.get('reviewer') or os.path.splitext(os.path.basename(path))[0]).strip()
        reviewers.append(who)
        ans = {i: answer_of(v) for i, v in ex.get('answers', {}).items()}
        items[who] = items.id.map(ans)
    rng = np.random.default_rng(0)

    def per_method(col_answers, label):
        rows = []
        for m, g in items.assign(ans=col_answers).groupby('method'):
            yn = g[g.ans.isin(['yes', 'no'])]
            k, n = int((yn.ans == 'yes').sum()), len(yn)
            p, lo, hi = wilson(k, n)
            cells = []
            for _, pr in pop[pop.method == m].iterrows():
                c = yn[(yn.series == pr.series) & (yn.stratum == pr.stratum)]
                cells.append((pr.stratum_n, int((c.ans == 'yes').sum()), len(c)))
            est, slo, shi = stratified(cells, rng)
            rows.append(dict(reviewer=label, method=m, items=len(g), yes=k, no=n - k,
                             unsure=int((g.ans == 'unsure').sum()), no_vote=int((~g.ans.isin(['yes', 'no', 'unsure'])).sum()),
                             yes_rate=p, wilson_lo=lo, wilson_hi=hi,
                             precision_stratified=est, strat_lo=slo, strat_hi=shi))
        return rows

    rows = []
    for who in reviewers:
        rows += per_method(items[who], who)

    # majority vote
    def majority(r):
        votes = [r[w] for w in reviewers]
        y, n = votes.count('yes'), votes.count('no')
        if y > n:
            return 'yes'
        if n > y:
            return 'no'
        return 'tie'
    items['majority'] = items.apply(majority, axis=1)
    rows += per_method(items.majority, 'majority')
    pm = pd.DataFrame(rows)
    pm.to_csv(os.path.join(args.out, 'per_method_precision.csv'), index=False)
    pm[pm.reviewer == 'majority'].to_csv(os.path.join(args.out, 'majority_vote_precision.csv'), index=False)

    pr = []
    for a, b in itertools.combinations(reviewers, 2):
        x, y = items[a], items[b]
        both = x.notna() & y.notna()
        yn = both & x.isin(['yes', 'no']) & y.isin(['yes', 'no'])
        po2, k2 = cohen_kappa(x[yn], y[yn])
        po3, k3 = cohen_kappa(x[both], y[both])
        pr.append(dict(reviewer_a=a, reviewer_b=b, items_yes_no_both=int(yn.sum()), agreement_yes_no=po2,
                       cohen_kappa_yes_no=k2, items_all=int(both.sum()), agreement_with_unsure=po3,
                       cohen_kappa_with_unsure=k3,
                       yes_yes=int((yn & (x == 'yes') & (y == 'yes')).sum()),
                       yes_no=int((yn & (x == 'yes') & (y == 'no')).sum()),
                       no_yes=int((yn & (x == 'no') & (y == 'yes')).sum()),
                       no_no=int((yn & (x == 'no') & (y == 'no')).sum())))
    pd.DataFrame(pr).to_csv(os.path.join(args.out, 'pairwise_agreement.csv'), index=False)

    fl = []
    cats3 = ['yes', 'no', 'unsure']
    t3 = np.array([[sum(items.loc[i, w] == c for w in reviewers) for c in cats3] for i in items.index])
    fl.append(dict(categories='yes/no/unsure', items=int(len(items)), fleiss_kappa=fleiss_kappa(t3)))
    yn_all = items[reviewers].isin(['yes', 'no']).all(axis=1)
    t2 = np.array([[sum(items.loc[i, w] == c for w in reviewers) for c in ['yes', 'no']] for i in items.index[yn_all]])
    fl.append(dict(categories='yes/no (items all reviewers answered yes or no)', items=int(yn_all.sum()),
                   fleiss_kappa=fleiss_kappa(t2)))
    pd.DataFrame(fl).to_csv(os.path.join(args.out, 'fleiss_kappa.csv'), index=False)

    ref = args.reference
    dis = []
    for w in reviewers:
        if w == ref:
            continue
        d = items[items[w] != items[ref]]
        for _, r in d.iterrows():
            dis.append(dict(id=r.id, ai_reviewer=w, method=r.method, series=r.series, stratum=r.stratum,
                            gp_answer=r[ref], ai_answer=r[w],
                            kind='opposite (yes/no)' if {r[ref], r[w]} == {'yes', 'no'} else 'involves unsure'))
    dd = pd.DataFrame(dis)
    dd.to_csv(os.path.join(args.out, 'ai_vs_gp_disagreements.csv'), index=False)
    if len(dd):
        by = dd.groupby(['method', 'ai_reviewer', 'kind']).size().rename('n').reset_index()
        by.to_csv(os.path.join(args.out, 'ai_vs_gp_disagreements_by_method.csv'), index=False)
    items.to_csv(os.path.join(args.out, 'item_answers.csv'), index=False)

    pd.set_option('display.width', 250)
    print(pm.round(3).to_string(index=False))
    print(pd.DataFrame(pr).round(3).to_string(index=False))
    print(pd.DataFrame(fl).round(3).to_string(index=False))
    if len(dd):
        print(dd.groupby(['method', 'ai_reviewer']).size().unstack(fill_value=0).to_string())
    print('majority ties:', int((items.majority == 'tie').sum()))
    print('written to', args.out)


if __name__ == '__main__':
    main()
