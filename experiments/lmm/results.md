
### grouse  (N=403, random effects D=181, 4 chains x 1000 draws after 1000 warmup, 3 seed(s))

| method | warmup s | compile s | sample s | recover s | steps/iter | divergences | θ min ESS | θ med ESS | max R̂ | u min ESS | θ min ESS/s | max posterior-mean gap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| marginal | 15.8 | 1.9 | 15.0 | 0.4 | 56.0 | 0 | 2263 | 3480 | 1.002 | 2213 | 146.6 | — |
| noncentered | 5.2 | 3.1 | 5.0 | 0.0 | 204.0 | 0 | 238 | 2615 | 1.024 | 2450 | 47.4 | 0.03 (tau_locations[0]) |
| centered | 5.9 | 1.9 | 5.2 | 0.0 | 75.9 | 527 | 13 | 280 | 2.055 | 13 | 2.2 | 0.22 (tau_locations[0]) |

### cognitive  (N=2855, random effects D=176, 4 chains x 1000 draws after 1000 warmup, 3 seed(s))

| method | warmup s | compile s | sample s | recover s | steps/iter | divergences | θ min ESS | θ med ESS | max R̂ | u min ESS | θ min ESS/s | max posterior-mean gap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| marginal | 59.3 | 4.3 | 37.3 | 1.3 | 10.7 | 0 | 2048 | 3544 | 1.002 | 2518 | 53.8 | — |
| noncentered | 11.6 | 2.5 | 6.2 | 0.0 | 31.0 | 0 | 271 | 1585 | 1.026 | 378 | 43.6 | 0.05 (tau_subjects[0]) |
| centered | 8.6 | 2.6 | 7.3 | 0.0 | 37.3 | 7 | 37 | 1439 | 1.248 | 107 | 5.2 | 0.05 (sigma) |

### crossed3  (N=10000, random effects D=1314, 2 chains x 1000 draws after 1000 warmup, 1 seed(s))

| method | warmup s | compile s | sample s | recover s | steps/iter | divergences | θ min ESS | θ med ESS | max R̂ | u min ESS | θ min ESS/s | max posterior-mean gap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| marginal | 137.4 | 3.5 | 88.1 | 4.4 | 6.0 | 0 | 1751 | 2404 | 1.001 | 1317 | 18.9 | — |
| noncentered | 14.7 | 0.9 | 6.8 | 0.0 | 31.0 | 0 | 629 | 946 | 1.002 | 901 | 92.8 | 0.05 (tau_professors[0]) |
| centered | 9.2 | 1.0 | 5.9 | 0.0 | 31.0 | 0 | 383 | 2017 | 1.009 | 761 | 64.4 | 0.11 (tau_students[0]) |
