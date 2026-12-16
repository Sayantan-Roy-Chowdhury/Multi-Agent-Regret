# Exact controls for selective forgiveness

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
