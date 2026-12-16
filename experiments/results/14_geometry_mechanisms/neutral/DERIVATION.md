# Neutral forgiveness, stable cooperation, and hidden exploitation

State order is initial, CC, CD, DC, DD; both agents see the same global ordering.
Use the symmetric relative-history family

\[
p_b=(1,1,0,1,b),\qquad q_b=(1,1,1,0,b),\qquad 0\leq b\leq1.
\]

Each agent cooperates initially and after CC, retaliates after being suckered,
returns to cooperation after successfully defecting, and forgives mutual
defection with probability b. Every pair in this entire family plays CC forever
from the initial state, giving each player normalized discounted payoff 3.
Here normalization means multiplying discounted rewards by 1−delta, not dividing
by the payoff range.

## Exact behavioral branches

A single initial defection followed by the original strategy causes an endless
DC, CD, DC, CD alternation. The deviator's reward sequence is 5,0,5,0,... and its
normalized payoff is

\[
J_{\mathrm{isolated}}=\frac5{1+\delta}.
\]

This is independent of b: mutual defection is never visited. Thus the two inward
on-path costs of decreasing one's cooperation probability at initial/CC are

\[
c_0=3-\frac5{1+\delta},\qquad
c_{CC}=\frac\delta{1-\delta}c_0.
\]

For delta>2/3, both are strictly positive. Every point on the forgiveness line
therefore locally discourages unilateral defection, and all three off-path
directions are exactly neutral while the on-path probabilities remain one.

But persistent defection makes the opponent alternate probabilistically between
DC and DD, repeatedly exploiting forgiveness after DD. Its normalized payoff is

\[
J_{\mathrm{allD}}=5-\frac{4\delta}{1+\delta b}.
\]

This exceeds cooperation iff b>2−1/delta. At delta=.9 the threshold is 8/9,
although the isolated-defection cost remains exactly 0.368421 on both sides.
Thus local on-path stability and observed cooperative behavior are identical
across a sharp global best-response transition.

## Why these are the only relevant optimal branches

Against q_b, the MDP reduces to three states: X=CC/CD (opponent certainly C),
Y=DC (opponent certainly D), and Z=DD (opponent C with probability b).
Bellman equations are

\[
V_X=\max(3+\delta V_X,\;5+\delta V_Y),
\]
\[
V_Y=\max(\delta V_X,\;1+\delta V_Z),
\]
\[
V_Z=\max(3b+\delta V_X,\;1+4b+\delta[bV_Y+(1-b)V_Z]).
\]

If the optimal action at X is C, the initial value is 3. If it is D and the
action at Y is C, the value is 5/(1+delta). If X,Y,Z all choose D, the value is
5−4delta/(1+delta b). The only remaining distinct branch chooses D at X,Y and C
at Z, giving

\[
J_{DDC}=\frac{5+\delta+3b\delta^2}{1+\delta+\delta^2}.
\]

This last branch is dominated by the maximum of the preceding three. For the
regime delta>=2/3 used in the stability claim, let b*=2−1/delta. J_DDC is affine
in b and is at most 3 at both b=0 and b=b*. For b>=b*, J_allD−J_DDC is concave in
b and nonnegative at both endpoints b*,1; hence it is nonnegative throughout.
The analogous split at b=(4delta−1)/(5delta) proves domination for delta<=2/3
(for delta<=1/4 it suffices to compare endpoints 0 and 1).

Consequently the exact unrestricted best-response value is

\[
B=\max\left(3,\frac5{1+\delta},5-\frac{4\delta}{1+\delta b}\right).
\]

Enumeration of all 32 deterministic five-state policies verifies this formula
at 9,595 (delta,b) pairs, with maximum absolute error 1.29e-14.
For delta>2/3, NashConv along this family is exactly

\[
2\max\left(0,\;2-\frac{4\delta}{1+\delta b}\right).
\]

It is flat below b*, then develops a positive slope. The derivative above the
threshold is 8 delta^2/(1+delta b)^2, so the one-sided slope at the threshold is
exactly **2**, independent of delta. A one-sided finite difference at delta=.9
with step 1e-6 gives approximately 1.999999 on the right and zero on the left.
The behavioral switch is cooperation → persistent-defection
exploitation, driven entirely by a previously unvisited forgiveness coordinate.

## A valley in a straight slice is not a topological barrier

At b=1, straight interpolation from the original policy to all-D lowers return
from 3 to 2.84279 before reaching 3.10526. This might be mistaken for an unavoidable
barrier to profitable deviation. But first set the unvisited own CD/DC/DD actions
to D while preserving initial/CC cooperation. Return stays exactly 3 throughout.
Then decrease initial/CC cooperation: return increases monotonically to 3.10526.

So the apparent valley is bypassed along a neutral direction, then through a
profitable exit. Local gradient ascent cannot traverse the perfectly neutral
part without noise or parameter coupling. A finite sigmoid MLP only approximates
this boundary picture; its tiny exploratory occupancy makes the directions weakly
nonneutral and eventual escape remains possible.

The script saves all path values and a figure. Among all 64 deterministic
cooperative on-path policy pairs, 9 are strictly locally stable and 5 of those
are globally exploitable. In a continuous 81x81 symmetric forgiveness grid,
399 profiles are both locally stable and globally exploitable at delta=.9.
These are exhaustive/grid counts, not independent statistical samples.

## What an LLC-like volume exponent can and cannot see

Fix the opponent. Around any point with positive on-path entry costs, own regret
relative to its local value has the form

\[
R(\pi)-R(\pi_*)=c_0(v)u_0+c_{CC}(v)u_{CC}+O(\|u\|^2),
\]

where u_0,u_CC>=0 are inward deviations from cooperation and v contains three
neutral off-path probabilities. In a small fixed neighborhood where both costs
remain positive, integrating the triangular sublevel section gives

\[
\operatorname{Vol}\{R-R_*<\epsilon\}
\sim\frac{\epsilon^2}{2}\int\frac{dv}{c_0(v)c_{CC}(v)}.
\]

The boundary-policy-chart exponent is therefore **2 both for globally Nash and
globally exploitable locally stable profiles**. The script verifies positive
costs over 20,000 local off-path points for b=.5 and b=1 and reports the leading
volume prefactor. Those volume rows are evaluations of this asymptotic formula,
not independent empirical estimates of the exponent.

On the one-dimensional shared-forgiveness slice, NashConv has a positive-measure
flat zero region. Its sublevel-volume exponent is 0 inside that region and at
the one-sided threshold, not 1: at the threshold half a local interval already
has exactly zero loss. Do not confuse this with a two-sided absolute-value cusp.

These statements concern boundary policy coordinates. A sigmoid network reaches
probability one only at infinite logits, so they are **not claims of measured
finite-parameter neural LLCs**. Finite 43-parameter MLP embeddings with trembles
down to 1e-8 reproduce the qualitative distinction: b=.5 has regret 7.0e-8,
b=.95 has regret .0592993, while both have CC occupancy .9999998 and learning-field
norm approximately 3.0e-6.

## A two-dimensional exact geometry of deterrence and exploitability

Allow forgiveness after being suckered as a second coordinate a:

\[
p_{a,b}=(1,1,a,1,b),\qquad q_{a,b}=(1,1,1,a,b).
\]

Self-play remains CC forever. Isolated defection still never reaches DD, so its
normal cost is independent of b:

\[
c_0(a)=\frac{(1-\delta)[3\delta(1-a)-2]}{1-\delta^2(1-a)^2}.
\]

Strict local entry deterrence therefore requires a<1−2/(3delta). Yet global Nash
equilibrium requires the additional condition a+b<=2−1/delta. The cooperative
Nash region is exactly the intersection of these two half-planes (with weak
inequalities at zero-cost boundaries). The first boundary is vertical in the
phase plot; the second is diagonal. Locally stable but globally exploitable
policies occupy the wedge between them.

The full unrestricted best-response value is the maximum of four branches:

\[
3,\quad \frac{5+3\delta a}{1+\delta},\quad
5-\frac{4\delta(1-a)}{1-\delta a+\delta b},\quad
\frac{5+\delta(1-a)+3\delta^2b(1-a)}{1+\delta(1-a)+\delta^2(1-a)}.
\]

They correspond respectively to cooperation, a D/C response cycle, persistent
defection, and a reset cycle that defects in reduced states X,Y but cooperates
in Z. The reset branch can dominate the value away from a=0, so omitting it would
be incorrect. However it adds no new cooperative-Nash boundary. Put s=1−a.
When the other two deviation branches are <=3, delta*s>=2/3 and
b<=1+s−1/delta. The reset branch's excess-return numerator obeys

\[
2-2\delta s+3\delta^2s(b-1)
\leq(3\delta s-2)(\delta s-1)\leq0.
\]

Enumeration verifies the four-branch formula at 26,244 grid profiles across
discounts .3,.6,.9,.98, with errors below 2.5e-14. The two half-plane inequalities
match all cooperative/exploitable classifications in the saved delta=.9 grid.

This is a concrete mechanistic counterexample and a candidate connection to test
against the literature, not a claim that local-vs-global equilibrium or neutral
off-path beliefs have never been studied.
