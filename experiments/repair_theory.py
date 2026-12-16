"""Exact idealized mechanisms for delayed forgiveness and shock recovery.

These controls explain qualitative patterns in experiment14. They are not
additional MLP training runs, and the idealized policies are not asserted to
match learned policies exactly. Uses only NumPy/Pandas, one numerical thread.
"""
import os
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '1'
import json
from pathlib import Path
import numpy as np
import pandas as pd

DEFAULT_OUT = Path(__file__).parent / 'results' / '14_geometry_mechanisms' / 'repair_theory'
PAY1 = np.array([3., 0., 5., 1.])


def outcomes(p, q):
    p, q = np.asarray(p), np.asarray(q)
    return np.stack([p*q, p*(1-q), (1-p)*q, (1-p)*(1-q)], axis=-1)


def two_level_advantage(a, b, delta):
    """Unnormalized Q(C)-Q(D) after any non-CC history.

    Both players cooperate with probability a after CC, b after other outcomes.
    The opponent is fixed when comparing the focal player's two actions.
    """
    a, b, delta = np.asarray(a), np.asarray(b), np.asarray(delta)
    value_gap = (3*a-a*a-3*b+b*b)/(1-delta*(a*a-b*b))
    return -(1+b)+delta*b*value_gap


def advantage_numerator(a, b, delta):
    """Same sign as two_level_advantage; denominator is strictly positive."""
    return delta*(a*a+3*a*b-4*b*b)-(1+b)


def critical_discount(a, b):
    """Formal threshold; values >=1 cannot be reached by valid discounts.

    A nonpositive denominator means the advantage cannot become positive.
    """
    denominator = np.asarray(a)**2+3*np.asarray(a)*np.asarray(b)-4*np.asarray(b)**2
    return np.divide(1+np.asarray(b), denominator,
                     out=np.full_like(denominator, np.inf, dtype=float), where=denominator>0)


def four_state_advantage(a, b, delta):
    """Independent 4x4 value solve; no use of the closed form above."""
    p = np.array([a, b, b, b])
    transition = outcomes(p, p)
    rewards = transition @ PAY1
    values = np.linalg.solve(np.eye(4)-delta*transition, rewards)
    q_c = 3*b + delta*(b*values[0]+(1-b)*values[1])
    q_d = 1+4*b + delta*(b*values[2]+(1-b)*values[3])
    return q_c-q_d, values[0]-values[3]


def recovery_rounds(y):
    """Exact first-CC hitting time after forced CD/DC for [1,0,0,y].

    The four entries are probabilities after CC,CD,DC,DD. The first move
    after the forced asymmetric outcome is DD. y=0 gives infinite recovery.
    """
    y = np.asarray(y, dtype=float)
    with np.errstate(divide='ignore'):
        return np.where(y>0, 1/y**2+2/y-1, np.inf)


def independent_recovery(y):
    p = np.array([1., 0., 0., y])
    transition = outcomes(p, p)
    transient = transition[1:, 1:]
    hitting = np.linalg.solve(np.eye(3)-transient, np.ones(3))
    return float(hitting[:2].mean())


def run(out=None):
    """Validate both mechanisms and return tables plus numerical audit summary.

    Writes advantage_validation.csv, advantage_scan.csv, recovery.csv,
    validation.json and README.md to out (the repair_theory directory by default).
    """
    out = Path(out) if out is not None else DEFAULT_OUT
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(9271)
    validation = []
    for a, b, delta in rng.uniform([.01, .001, .01], [.999, .999, .999], size=(500, 3)):
        exact, value_gap = four_state_advantage(a, b, delta)
        formula = float(two_level_advantage(a, b, delta))
        numerator = float(advantage_numerator(a, b, delta))
        predicted_gap = (3*a-a*a-3*b+b*b)/(1-delta*(a*a-b*b))
        validation.append(dict(a=a,b=b,discount=delta,formula=formula,
                               four_state_value=exact,error=abs(formula-exact),
                               value_gap_error=abs(value_gap-predicted_gap),
                               numerator_identity_error=abs(formula*(1-delta*(a*a-b*b))-numerator)))
    checks = pd.DataFrame(validation)
    assert checks.error.max()<1e-10
    assert checks.value_gap_error.max()<1e-10
    assert checks.numerator_identity_error.max()<1e-12
    checks.to_csv(out/'advantage_validation.csv',index=False)

    rows=[]
    for a in [.95,.97,.99,.999,1.]:
        for delta in [.6,.9,.92,.94,.96,.98,.99]:
            b=.05
            advantage=float(two_level_advantage(a,b,delta))
            rows.append(dict(a=a,b=b,discount=delta,advantage=advantage,
                             favors_repair=advantage>0,critical_discount=float(critical_discount(a,b))))
    scan=pd.DataFrame(rows)
    scan.to_csv(out/'advantage_scan.csv',index=False)

    rows=[]
    for y in [.01,.02,.035,.05,.1,.2,.5,.82,.95,1.]:
        formula=float(recovery_rounds(y));independent=independent_recovery(y)
        rows.append(dict(dd_cooperation=y,formula_rounds=formula,
                         first_passage_rounds=independent,relative_error=abs(formula-independent)/formula))
    repair=pd.DataFrame(rows)
    assert repair.relative_error.max()<1e-10
    repair.to_csv(out/'recovery.csv',index=False)
    summary=dict(status='passed',random_profiles=500,seed=9271,
                 max_advantage_error=float(checks.error.max()),
                 max_value_gap_error=float(checks.value_gap_error.max()),
                 max_recovery_relative_error=float(repair.relative_error.max()),
                 soft_grim_initial_critical_discount=float(critical_discount(.95,.05)),
                 reliable_cooperation_critical_discount=float(critical_discount(1.,.05)),
                 affinity=sorted(os.sched_getaffinity(0)),
                 scope='Post-hoc idealized exact-policy mechanisms, not fitted MLP endpoints.')
    (out/'validation.json').write_text(json.dumps(summary,indent=2))
    note='''# Exact controls for selective forgiveness

Two different idealizations explain the observed behavior; neither is a fitted
description of every learned policy.

1. With cooperation probability a after CC and b after every other outcome,
   Q(C)-Q(D) after a non-CC outcome is
   -(1+b)+delta*b*(3*a-a*a-3*b+b*b)/(1-delta*(a*a-b*b)).
   Its sign equals that of delta*(a*a+3*a*b-4*b*b)-(1+b).
   For a=.95,b=.05 the critical discount exceeds one: repair is initially
   disfavored for every valid discount. Once a approaches one, the threshold
   falls to .9210526. Thus improving cooperative reliability can reverse the
   direct incentive to repair after mutual defection at delta=.98, but not .9.
   This idealization concerns all non-CC states, while learned policies may
   differentiate DD from CD/DC. It supplies an interpretable continuation-value
   mechanism, not an exact explanation of the complete training trajectory.
   At exact a=1 the bad history is unreachable in ordinary self-play, so its
   on-policy gradient is zero despite a possibly positive conditional advantage.

2. For exact symmetric probabilities [1,0,0,y] after CC,CD,DC,DD, a forced CD/DC
   shock takes H(y)=1/y^2+2/y-1 expected transitions to reach CC. The inverse-square
   term reflects the need for both agents to cooperate simultaneously to escape
   DD. This is an undiscounted first-passage statistic of frozen policies.

The advantage formula agrees with independent four-state value solves at 500
random profiles; the recovery formula agrees with transient-chain linear solves.
See validation.json for errors and the CSVs for every numerical result.
'''
    (out/'README.md').write_text(note)
    print(json.dumps(summary,indent=2))
    print('\nSelected delayed-repair advantages:')
    print(scan[(scan.a.isin([.95,1.])) & scan.discount.isin([.9,.98])].to_string(index=False))
    print('\nShock recovery controls:')
    print(repair.to_string(index=False))
    return dict(advantages=scan,repair=repair,summary=summary)


if __name__=='__main__':
    available=sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{2 if 2 in available else available[0]})
    run()
