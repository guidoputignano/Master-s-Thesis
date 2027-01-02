"""Score Guido's adjudication of the disagreements between him and the AI reviewers.

Merges the final answers from adjudication_v2.html over his original blind export and writes a separate
"GP (adjudicated)" export. The original GP export is never modified. Output directory:
  original_blind/   the original blind results for GP, Claude and Codex (the same functions and seed as
                    reviewer_agreement.py)
  adjudicated/      adjudicated export, per-item changes, precision of the adjudicated reviewer, and its
                    agreement with each AI reviewer (the AI answers themselves stay as they were)
  compare_precision.csv   precision per method before and after adjudication

The original blind results remain the primary blind evaluation; adjudicated results are reported separately,
because Guido saw the AI answers before choosing them. Only a complete adjudication export is accepted.

Usage: python score_adjudication_v2.py ADJUDICATION.json [--gp ...] [--claude ...] [--codex ...] [--key ...] [--out DIR]
"""
import os, sys, json, argparse, subprocess, datetime
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from score_blind_review_v2 import precision, answer_of  # noqa: E402
from reviewer_agreement import cohen_kappa, fleiss_kappa  # noqa: E402
from build_adjudication_v2 import REVIEW, select_items, fingerprint, load, split, VALID  # noqa: E402

NAME = 'GP (adjudicated)'
DEFAULT_OUT = os.path.join(REVIEW, 'rescored', 'blind_v2_adjudicated')


def merge(adj, gp, claude, codex):
    if adj.get('format') != 'adjudication_v2':
        raise ValueError('not an adjudication_v2 export')
    selected = select_items(gp, claude, codex)
    ids = [i for i, _ in selected]
    if adj.get('fingerprint') != fingerprint(ids):
        raise ValueError('adjudication export belongs to a different set of items')
    answers = adj.get('answers', {})
    unknown = sorted(set(answers) - set(ids))
    if unknown:
        raise ValueError(f'adjudication contains items that were not on the page: {unknown}')
    bad = [i for i in ids if answer_of(answers.get(i)) not in VALID]
    missing = [it for it in ids if it not in answers]
    if bad or missing or adj.get('complete') is False:
        raise ValueError(f'adjudication is incomplete or invalid: {sorted(set(bad) | set(missing))}')
    merged = dict(gp['answers'])
    changes = []
    for i, n in selected:
        final, note = split(answers[i])
        orig, orig_note = split(gp['answers'][i])
        if n != 0 or final != orig or note:
            merged[i] = dict(a=final, note=note) if note else final
        changes.append(dict(id=i, ai_differing=n, original_gp=orig, original_note=orig_note,
                            claude=answer_of(claude['answers'][i]), codex=answer_of(codex['answers'][i]),
                            adjudicated_gp=final, adjudicated_note=note, changed=final != orig))
    out = dict(format='blind_review_v2', reviewer=NAME, exported=datetime.datetime.now().astimezone().isoformat(),
               source_adjudication_exported=adj.get('exported'), coord='n/a (part 1 only)',
               answers=merged, recall={}, unanswered=[], recall_not_done=[], complete=True)
    return out, pd.DataFrame(changes)


def agreement(x, y, a, b):
    x, y = np.asarray(x), np.asarray(y)
    yn = np.isin(x, ['yes', 'no']) & np.isin(y, ['yes', 'no'])
    po2, k2 = cohen_kappa(x[yn], y[yn])
    po3, k3 = cohen_kappa(x, y)
    return dict(reviewer_a=a, reviewer_b=b, items_yes_no_both=int(yn.sum()), agreement_yes_no=po2,
                cohen_kappa_yes_no=k2, items_all=len(x), agreement_with_unsure=po3, cohen_kappa_with_unsure=k3)


def run(args):
    gp, claude, codex = load(args.gp), load(args.claude), load(args.codex)
    adj = load(args.adjudication)
    merged, changes = merge(adj, gp, claude, codex)
    key = json.load(open(args.key))
    out = os.path.abspath(args.out)
    orig_dir, adj_dir = os.path.join(out, 'original_blind'), os.path.join(out, 'adjudicated')
    protected = {os.path.abspath(p) for p in (args.gp, args.claude, args.codex, args.adjudication, args.key)}
    original_results = os.path.abspath(os.path.join(REVIEW, 'rescored', 'blind_v2_three_reviewers'))
    if out in (original_results, os.path.abspath(REVIEW)) or out.startswith(original_results + os.sep):
        raise ValueError('choose an output directory separate from the original blind results')
    merged_path = os.path.join(adj_dir, 'gp_adjudicated.json')
    if os.path.abspath(merged_path) in protected:
        raise ValueError('refusing to overwrite an input file')
    os.makedirs(orig_dir, exist_ok=True)
    os.makedirs(adj_dir, exist_ok=True)

    subprocess.run([sys.executable, os.path.join(HERE, 'reviewer_agreement.py'), args.gp, args.claude, args.codex,
                    '--key', args.key, '--out', orig_dir], check=True, stdout=subprocess.DEVNULL)
    with open(merged_path, 'w') as f:
        json.dump(merged, f, indent=1)

    rng = np.random.default_rng(0)
    pr, _ = precision(merged, key, rng)
    pr.insert(0, 'reviewer', NAME)
    pr.to_csv(os.path.join(adj_dir, 'precision_GP_adjudicated.csv'), index=False)

    items = pd.DataFrame(key['precision_items'])[['id', 'series', 'method', 'stratum', 'stratum_n']]
    items = items.merge(changes, on='id', how='left')
    items['original_gp'] = items.id.map(lambda i: answer_of(gp['answers'][i]))
    items['adjudicated_gp'] = items.id.map(lambda i: answer_of(merged['answers'][i]))
    items['claude'] = items.id.map(lambda i: answer_of(claude['answers'][i]))
    items['codex'] = items.id.map(lambda i: answer_of(codex['answers'][i]))
    items['reviewed'] = items.ai_differing.notna()
    items.to_csv(os.path.join(adj_dir, 'adjudication_items.csv'), index=False)

    rows = []
    for col, who in (('original_gp', gp.get('reviewer', 'GP')), ('adjudicated_gp', NAME)):
        for ai, ex in (('claude', claude), ('codex', codex)):
            r = agreement(items[col], items[ai], who, ex['reviewer'])
            r['evaluation'] = 'original blind' if col == 'original_gp' else 'adjudicated'
            rows.append(r)
    ag = pd.DataFrame(rows)
    ag[ag.evaluation == 'adjudicated'].to_csv(os.path.join(adj_dir, 'agreement_GP_adjudicated.csv'), index=False)
    ag.to_csv(os.path.join(out, 'compare_agreement.csv'), index=False)

    fl = []
    cols = ['adjudicated_gp', 'claude', 'codex']
    t3 = [[sum(r[c] == k for c in cols) for k in VALID] for _, r in items.iterrows()]
    fl.append(dict(categories='yes/no/unsure', items=len(items), fleiss_kappa=fleiss_kappa(t3)))
    yn = items[cols].isin(['yes', 'no']).all(axis=1)
    t2 = [[sum(r[c] == k for c in cols) for k in ('yes', 'no')] for _, r in items[yn].iterrows()]
    fl.append(dict(categories='yes/no (items all reviewers answered yes or no)', items=int(yn.sum()),
                   fleiss_kappa=fleiss_kappa(t2)))
    pd.DataFrame(fl).to_csv(os.path.join(adj_dir, 'fleiss_kappa_GP_adjudicated.csv'), index=False)

    before = pd.read_csv(os.path.join(orig_dir, 'per_method_precision.csv'))
    before = before[before.reviewer == gp.get('reviewer', 'GP')]
    keep = ['method', 'yes', 'yes_rate', 'wilson_lo', 'wilson_hi', 'precision_stratified', 'strat_lo', 'strat_hi']
    cmp = before[keep + ['unsure']].merge(pr[pr.scope == 'all series'][keep + ['unsure']], on='method',
                                          suffixes=('_original_blind', '_adjudicated'))
    cmp['difference_stratified'] = cmp.precision_stratified_adjudicated - cmp.precision_stratified_original_blind
    cmp.to_csv(os.path.join(out, 'compare_precision.csv'), index=False)

    by = items.groupby('method').apply(lambda g: pd.Series(dict(
        reviewed=int(g.reviewed.sum()), changed=int((g.original_gp != g.adjudicated_gp).sum()))),
        include_groups=False).reset_index()
    by.to_csv(os.path.join(adj_dir, 'changes_by_method.csv'), index=False)

    pd.set_option('display.width', 250)
    print(f"Adjudicated {len(changes)} items; changed {int(changes.changed.sum())} original answers.")
    print("Original blind results and adjudicated results are separate. Report them as separate evaluations.")
    print(cmp[['method', 'yes_original_blind', 'yes_adjudicated', 'precision_stratified_original_blind',
               'precision_stratified_adjudicated']].round(3).to_string(index=False))
    print(ag.round(3).to_string(index=False))
    print('written to', out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('adjudication')
    ap.add_argument('--gp', default=os.path.join(REVIEW, 'guido_blind_v2_20270102.json'))
    ap.add_argument('--claude', default=os.path.join(REVIEW, 'ai_blind_v2_claude.json'))
    ap.add_argument('--codex', default=os.path.join(REVIEW, 'ai_blind_v2_codex.json'))
    ap.add_argument('--key', default=os.path.join(REVIEW, 'blind_review_v2_key.json'))
    ap.add_argument('--out', default=DEFAULT_OUT)
    args = ap.parse_args()
    try:
        run(args)
    except ValueError as e:
        sys.exit(f'error: {e}')


if __name__ == '__main__':
    main()
