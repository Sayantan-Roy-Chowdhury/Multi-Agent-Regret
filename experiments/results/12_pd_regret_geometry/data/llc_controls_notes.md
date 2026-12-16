# Analytical controls: corners are not flat minima

For matching pennies with payoffs [[1,-1],[-1,1]], put p=1/2+x and q=1/2+y.
The total unilateral regret, divided by payoff range 2, is exactly |x|+|y|.
Its Hessian is zero away from the axes and undefined on the axes, but the area
of its epsilon sublevel set is 2 epsilon^2 for epsilon <= 1/2: its local-volume
exponent is **2**, not zero. This is a nonsmooth regret exponent, not an assertion
that the analytic-loss hypotheses of singular learning theory hold.

Squaring the same NashConv gives exponent **1**. The squared cusp is not a
globally smooth quadratic: within each orthant its Hessian even has rank one.
A genuinely smooth quadratic x^2+y^2 also has exponent 1. The smooth degenerate
minimum x^4+y^4 has zero Hessian at the origin and exponent **1/2**.

All finite-temperature values below integrate over the valid policy square
[-1/2,1/2]^2, with density proportional to exp(-b f-gamma*(x^2+y^2)/2).
Scaled quadrature avoids under-resolving sharply concentrated densities. For
gamma=0 and b=1e6 all four energies agree with their predicted exponents to
absolute error below 1e-9. Strong localization depresses finite-temperature
energy, particularly for the quartic minimum. These are deterministic controls,
not MCMC estimates and not measured neural-network LLCs.

A constant objective f=0 and a constant objective f=1 both have the centered
energy b(E[f]-f*)=0. A near-zero localized energy therefore cannot by itself
distinguish a good policy from a high-regret saturated policy.

Selected actual quadrature results (gamma=100):

                objective    n_beta  finite_temperature_energy  local_volume_exponent
matching_pennies_nashconv     100.0                   1.961865                    2.0
matching_pennies_nashconv 1000000.0                   2.000000                    2.0
         squared_nashconv     100.0                   0.754480                    1.0
         squared_nashconv 1000000.0                   0.999967                    1.0
         smooth_quadratic     100.0                   0.666667                    1.0
         smooth_quadratic 1000000.0                   0.999950                    1.0
     quartic_flat_minimum     100.0                   0.046732                    0.5
     quartic_flat_minimum 1000000.0                   0.483435                    0.5
