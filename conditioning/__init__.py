"""Target-specific conditioning of endothelial monolayers.

A monolayer-state model (ordering along or across the flow, collapse after shear changes, junction
damage, cell retention) calibrated on published results from the same parallel-plate chamber, and a
design of conditioning paths for the wall shear stress a device will see.

Modules
-------
observations  published values (digitised or quoted, with SE, reading resolution and source) and the
              protocols that produced them
model         the monolayer-state model and its parameter table (bounds with reasons)
_kernel       the model's time loop compiled with numba
calibrate     least-squares point fit, posterior ensemble (adaptive Metropolis), profiles, bound checks,
              leave-out refits and sensitivity refits
bill          the variant kernel for the bill of the model (removals, form changes, additions)
design        design for a target shear: the posterior mean of the worst Q = R (1 - D) F over the use
              window, over step, ramp and two-level paths, chosen by the one-standard-error rule; the
              key claims K1-K4
closed_loop   shrinking-horizon control with imaging feedback against held-out plants
device        the HVAD inflow cannula with the shear bands of Ghodrati et al. 2020
leaveout_switch  leave-out refits with the switch interval refitted
design_checks    the design map under other readiness definitions and with the 1.4-4 Pa switch
                 interval as a mixture
supporting    supporting numbers of the paper, derived from the stored results and short model runs
run_all       reproduces every result in results/conditioning (the candidate model structures of
              Supplementary Table S3 are in candidates/, outside the package)
"""
