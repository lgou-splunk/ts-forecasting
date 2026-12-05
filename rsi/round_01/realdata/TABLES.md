### T1. Test MSE (z-units, mean over 8 steps) ± batch-means SE; pooled = equal-weight mean of datasets

| forecaster | val pooled | ETTh1 | ETTh2 | ETTm1 | ETTm2 | **test pooled** | test pooled MAE |
|---|---|---|---|---|---|---|---|
| d2 MLP pooled (selected) | 0.1996 | 0.4255 ± 0.0275 | 0.1421 ± 0.0141 | 0.1995 ± 0.0164 | 0.0720 ± 0.0065 | **0.2098 ± 0.0138** | 0.2706 ± 0.0087 |
| i Haar learned (iK4series, selected) | 0.1956 | 0.4425 ± 0.0272 | 0.1369 ± 0.0150 | 0.1996 ± 0.0152 | 0.0707 ± 0.0063 | **0.2125 ± 0.0132** | 0.2627 ± 0.0083 |
| d3 OLS per series | 0.1937 | 0.4887 ± 0.0311 | 0.1378 ± 0.0138 | 0.1955 ± 0.0140 | 0.0698 ± 0.0061 | **0.2229 ± 0.0136** | 0.2721 ± 0.0086 |
| d OLS pooled (selected) | 0.2131 | 0.5180 ± 0.0410 | 0.1478 ± 0.0141 | 0.2113 ± 0.0166 | 0.0745 ± 0.0063 | **0.2379 ± 0.0171** | 0.2817 ± 0.0100 |
| h Haar library EB (hB, selected) | 0.2533 | 0.6645 ± 0.0606 | 0.1512 ± 0.0147 | 0.2128 ± 0.0172 | 0.0701 ± 0.0061 | **0.2747 ± 0.0217** | 0.2903 ± 0.0108 |
| g Haar proto EB | 0.2816 | 0.6200 ± 0.0573 | 0.1580 ± 0.0154 | 0.3581 ± 0.0356 | 0.0810 ± 0.0068 | **0.3043 ± 0.0257** | 0.3162 ± 0.0125 |
| f Haar proto uniform | 0.2885 | 0.6605 ± 0.0589 | 0.1633 ± 0.0162 | 0.3576 ± 0.0356 | 0.0821 ± 0.0068 | **0.3159 ± 0.0261** | 0.3226 ± 0.0126 |
| e proto bank + RevIN | 0.3215 | 0.7364 ± 0.0716 | 0.1618 ± 0.0163 | 0.3927 ± 0.0390 | 0.0854 ± 0.0074 | **0.3441 ± 0.0302** | 0.3349 ± 0.0135 |
| e2 proto student + RevIN | 0.3254 | 0.7438 ± 0.0723 | 0.1633 ± 0.0165 | 0.4025 ± 0.0402 | 0.0862 ± 0.0075 | **0.3490 ± 0.0307** | 0.3374 ± 0.0136 |
| a last value | 0.3464 | 0.9996 ± 0.1048 | 0.1902 ± 0.0169 | 0.2152 ± 0.0168 | 0.0827 ± 0.0066 | **0.3719 ± 0.0329** | 0.3198 ± 0.0127 |
| b history mean | 0.4370 | 0.9540 ± 0.0981 | 0.1944 ± 0.0209 | 0.5512 ± 0.0565 | 0.1042 ± 0.0097 | **0.4510 ± 0.0420** | 0.3929 ± 0.0168 |
| c drift | 0.6004 | 1.7733 ± 0.1943 | 0.3077 ± 0.0283 | 0.2968 ± 0.0222 | 0.1191 ± 0.0097 | **0.6242 ± 0.0577** | 0.4107 ± 0.0165 |

### T2. All candidate variants (selection by pooled validation MSE; test shown for transparency)

| variant | val pooled MSE | test pooled MSE ± SE | selected |
|---|---|---|---|
| d_ols[int] | 0.2131 | 0.2379 ± 0.0171 | yes |
| d_ols[noint] | 0.2131 | 0.2379 ± 0.0171 |  |
| d2_mlp(32, 32) | 0.1996 | 0.2098 ± 0.0138 | yes |
| d2_mlp(128, 128) | 0.2007 | 0.2086 ± 0.0139 |  |
| h0_lib_uniform | 0.3201 | 0.3513 ± 0.0298 |  |
| hA_lib_EB_dataset | 0.2556 | 0.2789 ± 0.0220 |  |
| hB_lib_EB_series | 0.2533 | 0.2747 ± 0.0217 | yes |
| hC_lib_EB_global | 0.3210 | 0.3378 ± 0.0281 |  |
| hD4_lib_top4_EB | 0.2575 | 0.2780 ± 0.0219 |  |
| hD8_lib_top8_EB | 0.2571 | 0.2801 ± 0.0222 |  |
| hD12_lib_top12_EB | 0.2556 | 0.2790 ± 0.0220 |  |
| hD16_lib_top16_EB | 0.2556 | 0.2789 ± 0.0220 |  |
| i_learned_iK1 | 0.2223 | 0.2482 ± 0.0178 |  |
| i_learned_iK2 | 0.2167 | 0.2433 ± 0.0185 |  |
| i_learned_iK4 | 0.2037 | 0.2278 ± 0.0154 |  |
| i_learned_iK8 | 0.2059 | 0.2331 ± 0.0161 |  |
| i_learned_iK1series | 0.1962 | 0.2218 ± 0.0143 |  |
| i_learned_iK2series | 0.1964 | 0.2148 ± 0.0138 |  |
| i_learned_iK4series | 0.1956 | 0.2125 ± 0.0132 | yes |

### T3. Paired test differences (first minus second; negative = first better)

SE from 20 calendar-aligned 6-day batch means of the pooled per-time difference; SE(12d) uses 10 batches of 12 days; ac1 = lag-1 autocorrelation of the 20 batch means.

| comparison | Δ MSE pooled | SE | t | SE(12d) | ac1 | ETTh1 Δ (t) | ETTh2 Δ (t) | ETTm1 Δ (t) | ETTm2 Δ (t) | Δ MAE pooled (t) |
|---|---|---|---|---|---|---|---|---|---|---|
| i Haar learned (iK4series, selected) − h Haar library EB (hB, selected) | -0.0622 | 0.0098 | -6.3 | 0.0090 | -0.09 | -0.2220 (-6.1) | -0.0142 (-4.6) | -0.0132 (-4.2) | +0.0006 (+1.7) | -0.0276 (-7.8) |
| i Haar learned (iK4series, selected) − d OLS pooled (selected) | -0.0255 | 0.0050 | -5.1 | 0.0044 | -0.07 | -0.0755 (-4.7) | -0.0109 (-3.8) | -0.0116 (-3.4) | -0.0038 (-8.0) | -0.0190 (-6.8) |
| i Haar learned (iK4series, selected) − d2 MLP pooled (selected) | +0.0027 | 0.0017 | +1.6 | 0.0015 | +0.03 | +0.0171 (+3.1) | -0.0051 (-2.7) | +0.0001 (+0.0) | -0.0013 (-2.6) | -0.0079 (-7.8) |
| i Haar learned (iK4series, selected) − f Haar proto uniform | -0.1034 | 0.0146 | -7.1 | 0.0136 | -0.03 | -0.2179 (-6.3) | -0.0263 (-8.9) | -0.1580 (-6.8) | -0.0114 (-9.4) | -0.0598 (-10.6) |
| i Haar learned (iK4series, selected) − a last value | -0.1595 | 0.0215 | -7.4 | 0.0200 | -0.03 | -0.5571 (-6.9) | -0.0533 (-9.1) | -0.0156 (-4.4) | -0.0120 (-11.0) | -0.0571 (-9.6) |
| i Haar learned (iK4series, selected) − d3 OLS per series | -0.0105 | 0.0016 | -6.5 | 0.0018 | +0.31 | -0.0462 (-7.0) | -0.0008 (-0.4) | +0.0041 (+1.9) | +0.0009 (+3.8) | -0.0093 (-8.8) |
| i_learned_iK1series − d3 OLS per series | -0.0011 | 0.0011 | -1.0 | 0.0007 | -0.18 | -0.0012 (-0.3) | -0.0020 (-1.2) | -0.0009 (-0.7) | -0.0002 (-3.7) | -0.0023 (-4.7) |
| d3 OLS per series − d OLS pooled (selected) | -0.0150 | 0.0041 | -3.6 | 0.0031 | -0.12 | -0.0293 (-2.4) | -0.0101 (-6.2) | -0.0158 (-5.0) | -0.0048 (-10.6) | -0.0096 (-4.5) |
| i_learned_iK1 − d OLS pooled (selected) | +0.0103 | 0.0010 | +9.9 | 0.0010 | +0.04 | +0.0229 (+4.1) | +0.0031 (+1.8) | -0.0066 (-3.6) | +0.0216 (+9.9) | +0.0033 (+6.7) |
| f Haar proto uniform − e proto bank + RevIN | -0.0282 | 0.0045 | -6.2 | 0.0041 | -0.01 | -0.0759 (-5.6) | +0.0015 (+0.6) | -0.0351 (-8.1) | -0.0033 (-4.0) | -0.0123 (-11.0) |
| g Haar proto EB − f Haar proto uniform | -0.0116 | 0.0010 | -11.8 | 0.0013 | +0.54 | -0.0405 (-10.8) | -0.0053 (-4.8) | +0.0005 (+0.6) | -0.0011 (-4.5) | -0.0064 (-15.1) |
| h Haar library EB (hB, selected) − f Haar proto uniform | -0.0412 | 0.0051 | -8.0 | 0.0051 | +0.11 | +0.0041 (+0.7) | -0.0121 (-4.6) | -0.1448 (-6.8) | -0.0120 (-8.9) | -0.0322 (-13.3) |
| h Haar library EB (hB, selected) − g Haar proto EB | -0.0296 | 0.0050 | -5.9 | 0.0052 | +0.21 | +0.0446 (+8.3) | -0.0068 (-3.3) | -0.1453 (-6.8) | -0.0109 (-7.9) | -0.0258 (-10.2) |
| h Haar library EB (hB, selected) − h0_lib_uniform | -0.0766 | 0.0086 | -8.9 | 0.0097 | -0.16 | -0.2618 (-7.9) | -0.0239 (-8.8) | -0.0125 (-10.6) | -0.0081 (-12.5) | -0.0247 (-14.3) |
| h0_lib_uniform − f Haar proto uniform | +0.0354 | 0.0065 | +5.5 | 0.0086 | +0.04 | +0.2659 (+7.3) | +0.0119 (+3.2) | -0.1322 (-6.2) | -0.0039 (-2.4) | -0.0076 (-3.6) |
| h Haar library EB (hB, selected) − a last value | -0.0973 | 0.0119 | -8.2 | 0.0114 | +0.04 | -0.3351 (-7.4) | -0.0391 (-10.1) | -0.0024 (-1.0) | -0.0127 (-12.9) | -0.0295 (-11.1) |
| h Haar library EB (hB, selected) − d OLS pooled (selected) | +0.0367 | 0.0052 | +7.1 | 0.0051 | -0.09 | +0.1465 (+6.8) | +0.0033 (+1.7) | +0.0016 (+0.6) | -0.0045 (-8.9) | +0.0086 (+7.5) |
| h Haar library EB (hB, selected) − d2 MLP pooled (selected) | +0.0649 | 0.0097 | +6.7 | 0.0094 | -0.02 | +0.2391 (+6.5) | +0.0091 (+3.4) | +0.0133 (+7.6) | -0.0020 (-3.8) | +0.0197 (+6.0) |
| d OLS pooled (selected) − a last value | -0.1340 | 0.0169 | -8.0 | 0.0161 | -0.01 | -0.4816 (-7.3) | -0.0424 (-8.2) | -0.0039 (-9.5) | -0.0082 (-7.5) | -0.0381 (-10.9) |
| d2 MLP pooled (selected) − d OLS pooled (selected) | -0.0281 | 0.0050 | -5.7 | 0.0051 | +0.11 | -0.0925 (-5.6) | -0.0058 (-3.0) | -0.0118 (-4.0) | -0.0025 (-3.6) | -0.0111 (-4.5) |
| e2 proto student + RevIN − e proto bank + RevIN | +0.0049 | 0.0005 | +9.6 | 0.0005 | -0.06 | +0.0074 (+8.5) | +0.0015 (+5.5) | +0.0098 (+8.0) | +0.0008 (+8.8) | +0.0025 (+15.8) |
| e proto bank + RevIN − a last value | -0.0279 | 0.0032 | -8.7 | 0.0030 | -0.12 | -0.2632 (-7.6) | -0.0284 (-4.5) | +0.1774 (+7.5) | +0.0027 (+1.2) | +0.0150 (+7.8) |
| f Haar proto uniform − a last value | -0.0561 | 0.0072 | -7.8 | 0.0068 | -0.03 | -0.3391 (-7.1) | -0.0270 (-5.6) | +0.1424 (+7.0) | -0.0006 (-0.3) | +0.0027 (+1.8) |

### T4. Probabilistic forecasts on test (pooled over datasets; per-step marginals)

Coverage of central intervals (all windows, constant-history windows predicted as point masses); 'nd' = non-degenerate windows only; log score = joint log predictive density per step (z-units, nats, non-degenerate windows); val cov80 for context.

| forecaster | cov50 | cov80 ± SE | cov95 | cov80 nd | log score/step ± SE | mean 80% width (nd) | val cov80 |
|---|---|---|---|---|---|---|---|
| e proto bank + RevIN | 0.418 | 0.652 ± 0.003 | 0.804 | 0.631 | -1.478 ± 0.636 | 0.784 | 0.634 |
| f Haar proto uniform | 0.446 | 0.690 ± 0.006 | 0.832 | 0.717 | 0.232 ± 0.034 | 0.937 | 0.708 |
| g Haar proto EB | 0.487 | 0.732 ± 0.005 | 0.863 | 0.740 | 0.248 ± 0.034 | 0.980 | 0.740 |
| h0_lib_uniform | 0.501 | 0.738 ± 0.007 | 0.857 | 0.798 | 0.320 ± 0.036 | - | 0.768 |
| hA_lib_EB_dataset | 0.540 | 0.776 ± 0.005 | 0.891 | 0.805 | 0.338 ± 0.036 | - | 0.790 |
| h Haar library EB (hB, selected) | 0.561 | 0.799 ± 0.005 | 0.915 | 0.803 | 0.345 ± 0.035 | 1.052 | 0.801 |
| hC_lib_EB_global | 0.556 | 0.791 ± 0.005 | 0.908 | 0.803 | 0.329 ± 0.036 | - | 0.794 |
| i_learned_iK1 | 0.584 | 0.810 ± 0.004 | 0.917 | 0.802 | 0.291 ± 0.035 | - | 0.813 |
| i_learned_iK4 | 0.531 | 0.767 ± 0.003 | 0.884 | 0.787 | 0.472 ± 0.047 | - | 0.782 |
| i_learned_iK1series | 0.567 | 0.802 ± 0.004 | 0.918 | 0.793 | 0.355 ± 0.033 | - | 0.801 |
| i Haar learned (iK4series, selected) | 0.540 | 0.783 ± 0.006 | 0.906 | 0.783 | 0.503 ± 0.039 | 0.895 | 0.779 |

Per-dataset 80% coverage (test):

| forecaster | ETTh1 | ETTh2 | ETTm1 | ETTm2 | degenerate frac |
|---|---|---|---|---|---|
| e proto bank + RevIN | 0.662 | 0.702 | 0.579 | 0.665 | 0.009, 0.104, 0.022, 0.164 |
| f Haar proto uniform | 0.761 | 0.682 | 0.651 | 0.667 | 0.009, 0.104, 0.022, 0.164 |
| g Haar proto EB | 0.798 | 0.725 | 0.679 | 0.724 | 0.009, 0.104, 0.022, 0.164 |
| h Haar library EB (hB, selected) | 0.807 | 0.791 | 0.791 | 0.805 | 0.009, 0.104, 0.022, 0.164 |
| i Haar learned (iK4series, selected) | 0.782 | 0.770 | 0.808 | 0.774 | 0.009, 0.104, 0.022, 0.164 |

Paired log-score differences (pooled; positive = first better):

| comparison | Δ log score/step | SE | t |
|---|---|---|---|
| f Haar proto uniform − e proto bank + RevIN | +1.7091 | 0.6597 | +2.6 |
| g Haar proto EB − f Haar proto uniform | +0.0165 | 0.0004 | +42.8 |
| h Haar library EB (hB, selected) − g Haar proto EB | +0.0964 | 0.0066 | +14.6 |
| h Haar library EB (hB, selected) − f Haar proto uniform | +0.1130 | 0.0067 | +17.0 |
| i Haar learned (iK4series, selected) − h Haar library EB (hB, selected) | +0.1581 | 0.0106 | +14.9 |
| i Haar learned (iK4series, selected) − f Haar proto uniform | +0.2710 | 0.0139 | +19.5 |

### T5. Mean posterior mass on real TEST windows, prototype bank, uniform prior (in-prior value is exactly 1/7 = 0.143)

| dataset | white | AR_positive_OU | AR_negative | periodic | local_periodic | RBF | linear_trend | mean max_k w_k |
|---|---|---|---|---|---|---|---|---|
| ETTh1 | 0.043 | 0.309 | 0.003 | 0.010 | 0.030 | 0.517 | 0.088 | 0.677 |
| ETTh2 | 0.122 | 0.286 | 0.011 | 0.015 | 0.028 | 0.377 | 0.161 | 0.631 |
| ETTm1 | 0.102 | 0.289 | 0.010 | 0.011 | 0.024 | 0.402 | 0.163 | 0.638 |
| ETTm2 | 0.119 | 0.293 | 0.009 | 0.018 | 0.031 | 0.379 | 0.151 | 0.623 |

Library under its per-dataset EB prior, mass aggregated by family (test windows):

| dataset | AR | IRW | LLT | Matern1.5 | Matern2.5 | RW | periodic | proto/AR | proto/periodic | proto/smooth | proto/trend | proto/white | smooth |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ETTh1 | 0.000 | 0.000 | 0.000 | 0.467 | 0.185 | 0.211 | 0.000 | 0.137 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| ETTh2 | 0.469 | 0.014 | 0.000 | 0.023 | 0.213 | 0.016 | 0.000 | 0.265 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| ETTm1 | 0.108 | 0.032 | 0.055 | 0.052 | 0.124 | 0.601 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.027 | 0.000 |
| ETTm2 | 0.180 | 0.153 | 0.019 | 0.165 | 0.072 | 0.295 | 0.000 | 0.038 | 0.000 | 0.000 | 0.057 | 0.019 | 0.003 |

EB weights (train) of the prototype bank (forecaster g):

| dataset | white | AR_positive_OU | AR_negative | periodic | local_periodic | RBF | linear_trend |
|---|---|---|---|---|---|---|---|
| ETTh1 | 0.000 | 0.404 | 0.000 | 0.000 | 0.000 | 0.596 | 0.000 |
| ETTh2 | 0.006 | 0.464 | 0.000 | 0.000 | 0.000 | 0.339 | 0.190 |
| ETTm1 | 0.010 | 0.393 | 0.000 | 0.000 | 0.000 | 0.492 | 0.105 |
| ETTm2 | 0.065 | 0.459 | 0.000 | 0.000 | 0.000 | 0.412 | 0.064 |

### T6. Out-of-family screen: fraction of real windows with shape log-likelihood below the in-prior 1% (0.1%) quantile

In-prior reference: 100k synthetic windows from the same bank and prior (30k per series for the learned per-series bank); by construction the in-prior fractions are 1% (0.1%). 'above q99' = fraction above the in-prior 99% quantile; 'const' = constant-history windows (excluded; probability zero under every continuous location-scale model).

| dataset | bank | train <q1% | val <q1% | test <q1% | test <q0.1% | test above q99 | test mean ell (in-prior mean) | const (test) |
|---|---|---|---|---|---|---|---|---|
| ETTh1 | f_proto_uniform | 0.0007 | 0.0010 | 0.0007 | 0.0000 | 0.000 | 5.68 (4.23) | 0.009 |
| ETTh1 | g_proto_EB | 0.0065 | 0.0069 | 0.0085 | 0.0014 | 0.044 | 6.64 (5.32) | 0.009 |
| ETTh1 | h0_lib_uniform | 0.0012 | 0.0015 | 0.0014 | 0.0001 | 0.000 | 6.43 (5.75) | 0.009 |
| ETTh1 | hA_lib_EB_dataset | 0.0094 | 0.0099 | 0.0114 | 0.0016 | 0.015 | 6.92 (6.29) | 0.009 |
| ETTh1 | i_learned_iK4series | 0.0089 | 0.0102 | 0.0105 | 0.0017 | - | - | 0.009 |
| ETTh2 | f_proto_uniform | 0.0041 | 0.0043 | 0.0031 | 0.0002 | 0.003 | 4.28 (4.23) | 0.104 |
| ETTh2 | g_proto_EB | 0.0059 | 0.0061 | 0.0052 | 0.0002 | 0.114 | 4.89 (3.76) | 0.104 |
| ETTh2 | h0_lib_uniform | 0.0065 | 0.0072 | 0.0059 | 0.0004 | 0.009 | 5.28 (5.72) | 0.104 |
| ETTh2 | hA_lib_EB_dataset | 0.0079 | 0.0094 | 0.0067 | 0.0004 | 0.063 | 5.60 (4.44) | 0.104 |
| ETTh2 | i_learned_iK4series | 0.0106 | 0.0163 | 0.0119 | 0.0021 | - | - | 0.104 |
| ETTm1 | f_proto_uniform | 0.0040 | 0.0049 | 0.0060 | 0.0007 | 0.001 | 4.92 (4.20) | 0.022 |
| ETTm1 | g_proto_EB | 0.0095 | 0.0090 | 0.0125 | 0.0010 | 0.084 | 5.58 (4.57) | 0.022 |
| ETTm1 | h0_lib_uniform | 0.0075 | 0.0083 | 0.0101 | 0.0013 | 0.015 | 6.08 (5.72) | 0.022 |
| ETTm1 | hA_lib_EB_dataset | 0.0091 | 0.0091 | 0.0121 | 0.0010 | 0.017 | 6.20 (6.12) | 0.022 |
| ETTm1 | i_learned_iK4series | 0.0242 | 0.0267 | 0.0338 | 0.0060 | - | - | 0.022 |
| ETTm2 | f_proto_uniform | 0.0063 | 0.0052 | 0.0048 | 0.0003 | 0.001 | 4.55 (4.20) | 0.164 |
| ETTm2 | g_proto_EB | 0.0045 | 0.0048 | 0.0043 | 0.0003 | 0.110 | 5.18 (4.12) | 0.164 |
| ETTm2 | h0_lib_uniform | 0.0101 | 0.0081 | 0.0078 | 0.0007 | 0.043 | 6.00 (5.70) | 0.164 |
| ETTm2 | hA_lib_EB_dataset | 0.0055 | 0.0063 | 0.0055 | 0.0003 | 0.013 | 6.23 (5.86) | 0.164 |
| ETTm2 | i_learned_iK4series | 0.0124 | 0.0143 | 0.0143 | 0.0014 | - | - | 0.164 |

### T7. Two-sided accounting: normalized MSE on the original synthetic benchmark B-loc-scale (f = 0.7068 ± 0.0018, the minimum-risk equivariant rule there)

| forecaster (adapted on) | ETTh1 | ETTh2 | ETTm1 | ETTm2 |
|---|---|---|---|---|
| g_haar_proto_EB | 0.986 (Δ +0.279) | 1.240 (Δ +0.533) | 1.238 (Δ +0.531) | 1.223 (Δ +0.516) |
| hA_lib_EB_dataset | 1.108 (Δ +0.401) | 1.376 (Δ +0.670) | 1.430 (Δ +0.723) | 1.222 (Δ +0.515) |
| hB_lib_EB_series(avg over 7 series priors) | 1.323 (Δ +0.616) | 1.303 (Δ +0.596) | 1.429 (Δ +0.723) | 1.441 (Δ +0.735) |
| d_ols(selected, pooled) | 1.808 (Δ +1.101) | 1.292 (Δ +0.585) | 1.642 (Δ +0.935) | 1.191 (Δ +0.484) |
| d2_mlp(selected) | 1.643 (Δ +0.937) | 1.466 (Δ +0.759) | 2.084 (Δ +1.377) | 1.371 (Δ +0.664) |
| i_learned_iK4series(avg over 7 series) | 1.590 (Δ +0.883) | 2.051 (Δ +1.344) | 1.973 (Δ +1.267) | 1.904 (Δ +1.198) |

### T8. Prototype student vs its Bayes target on real test inputs (per step)

In-prior reference (seed P2): 0.00414 per step in normalized units.

| dataset | E||e2 − e||² (z-units) | same, RevIN-normalized units |
|---|---|---|
| ETTh1 | 0.00289 | 0.00929 |
| ETTh2 | 0.00071 | 0.00763 |
| ETTm1 | 0.00066 | 0.00829 |
| ETTm2 | 0.00036 | 0.00738 |

### T9. Synthetic implementation checks (rd_checks.py)

| check | result |
|---|---|
| C1 reproduce seed P3 (n=200k, seed 4242) | equivariant nMSE 0.706761 (|Δ| 1.0e-15); RevIN 0.724627 (|Δ| 0.0e+00) |
| C2 equivariance, 45-mechanism bank | max rel. error 7.7e-14 |
| C3 invariance to a11'+1v'+v1' | mean 4.4e-08, shape ll 7.1e-09 |
| C4 t-predictive = ratio of Haar marginals | single 2.3e-13, mixture 1.8e-12 |
| C5 exact in-prior calibration (n=200000) | cov50 0.5008±0.0007, cov80 0.8008±0.0006, cov95 0.9503±0.0003, KS p=0.14 |
| C5b prototype prior, random (c,s), cov80 | RevIN Gaussian mixture 0.7086±0.0008; Haar t-mixture 0.8004±0.0007 |
| C6 shape-density normalisation E[1/p_U]=1 | proto:white: 1.0000±0.0000, AR1(0.5): 0.9971±0.0044, proto:AR_negative: 0.9919±0.0142, RW+noise(3.0): 1.0002±0.0031 |
| C7 EB recovers sparse pi (n=100k) | TV 0.061, off-support mass 0.060, KKT gap 6.6e-08 |
| C8 learned-mechanism recovery: single Matern2.5(l=8) | MSE learned − true prior +0.00031 ± 0.00008 (n_test=40k) |
| C8 learned-mechanism recovery: two: RW+noise(0.3) & proto:periodic | MSE learned − true prior +0.00090 ± 0.00053 (n_test=40k) |
