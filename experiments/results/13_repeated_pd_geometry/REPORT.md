# Repeated Prisoner's Dilemma: results

## What the experiments support

1. **Memory creates strategic rotation.** At identical random initial weights,
   the antisymmetric fraction of the learning Jacobian rises from numerical zero
   in the one-shot PD to 0.042 at delta=.4 and 0.099 at delta=.9. The stage game is
   potential, but its memory-conditioned repeated game need not be. This is about
   strategic feedback, not merely whether the payoff table is called general-sum.
2. **Cooperative equilibria existing is different from finding them.** Exact grim
   trigger has zero unilateral regret from the initial state for delta>=.5.
   All 30 random-start runs nevertheless approach defection. Reciprocal priors
   reach cooperation in 6/6 runs at delta=.6. These are local-basin findings for
   this architecture, initialization, and independent-gradient algorithm.
3. **The apparent high-discount collapse was step-sensitive.** At eta=.3,
   reciprocal starts cooperate in 5/6 runs at delta=.9 and 1/6 at .98. With
   eta=.03 and the same eta*steps, both become 6/6. This rejects an interpretation
   that more repetition intrinsically destroys cooperation. At delta=.9 the
   smaller-step profiles still have mean NashConv .2444 and maximum .6133.
4. **Near-perfect cooperation can hide a profitable distant deviation.** Three
   selected pilot endpoints have CC occupancy >.99994 but a player's regret is
   .6142, .4812, or .8925 stage-payoff units. At delta=.9/seed2, the opponent now
   cooperates with probability .7137 after CD, although this probability began
   near .05. Punishment eroded in states almost absent from joint play. The exact
   best response exploits those states. This is a profile-level Nash test, not
   a claim of subgame-perfect or off-path optimal behavior.
5. **A local plateau can belong to one player's loss while joint regret is steep.**
   At that selected delta=.9/seed2 checkpoint, the raw-return learning-field norm
   is 0.0002567, while the gradient norm of NashConv/5 is 1.6981. The finite
   localized energy diagnostic is -11.5889 (chain SE .0393) jointly and -11.6014
   when only the opponent moves, yet only -0.0001235 (SE .00001245) for the
   exploiter's own regret. These numbers are not negative complexity or certified
   LLCs: the joint probe descends a slope, while the exploiter's local parameter
   changes barely expose its remote best response. The full regret landscape is
   not flat; the relevant player's accessible local improvement is nearly flat.
6. **Restoring exploration tests that mechanism.** With the other player frozen,
   3,000 ordinary updates leave regrets .1606, .4812, .8925 in the three selected
   cases. Scaling the exploiter's output weights and bias by .2 before otherwise
   identical training leaves .000536, .000495, .000198. This intervention supports
   a saturation bottleneck in these cases; it does not establish a universal cure.

The follow-ups and highlighted seeds were chosen after the pilot, so these are
exploratory findings. Six initialization seeds and four Langevin chains provide
limited uncertainty estimates. Chain SE and split-window drift are reported;
they exclude ULA discretization bias and sensitivity to localization/temperature.
No asymptotic LLC value is claimed at finite-weight, nonminimum policy profiles.

![Repeated PD training](figures/training.png)

![Repeated PD local geometry](figures/geometry.png)
