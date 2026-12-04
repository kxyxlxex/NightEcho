# Data card: CAP

Generated 2026-11-26 by `nightecho datacard`.

## Records per group

| diagnosis | records | included | excluded |
|---|---|---|---|
| bruxism | 2 | 0 | 2 |
| control | 16 | 1 | 15 |
| insomnia | 9 | 3 | 6 |
| narcolepsy | 5 | 0 | 5 |
| nfle | 40 | 1 | 39 |
| plm | 10 | 4 | 6 |
| rbd | 22 | 12 | 10 |
| sdb | 4 | 3 | 1 |

Total: 108 records, 24 included.

## Exclusions and reasons

- n2 (control): no labelled chest belt
- n3 (control): no labelled chest belt
- n4 (control): no labelled chest belt
- n5 (control): no labelled chest belt
- n6 (control): no labelled chest belt
- n7 (control): no labelled chest belt
- n8 (control): chest and abdomen disagree (median r 0.46); review: chest belt agrees poorly with abdomen (median band correlation 0.44; low excursion)
- n9 (control): no labelled chest belt
- n10 (control): no labelled chest belt
- n11 (control): no labelled chest belt
- n12 (control): no labelled chest belt
- n13 (control): no labelled chest belt
- n14 (control): no labelled chest belt
- n15 (control): no labelled chest belt
- n16 (control): no labelled chest belt
- brux1 (bruxism): no labelled chest belt
- brux2 (bruxism): no labelled chest belt
- ins1 (insomnia): chest and abdomen disagree (median r 0.21)
- ins2 (insomnia): no labelled chest belt
- ins4 (insomnia): no labelled chest belt
- ins5 (insomnia): no labelled chest belt
- ins6 (insomnia): no labelled chest belt
- ins7 (insomnia): no labelled chest belt
- narco1 (narcolepsy): narcolepsy protocol exclusion
- narco2 (narcolepsy): narcolepsy protocol exclusion
- narco3 (narcolepsy): narcolepsy protocol exclusion
- narco4 (narcolepsy): narcolepsy protocol exclusion
- narco5 (narcolepsy): narcolepsy protocol exclusion
- nfle1 (nfle): no labelled chest belt
- nfle2 (nfle): no labelled chest belt
- nfle3 (nfle): no labelled chest belt
- nfle4 (nfle): no labelled chest belt
- nfle5 (nfle): no labelled chest belt
- nfle6 (nfle): no labelled chest belt
- nfle7 (nfle): no labelled chest belt
- nfle8 (nfle): no labelled chest belt
- nfle9 (nfle): no labelled chest belt
- nfle10 (nfle): no labelled chest belt
- nfle11 (nfle): no labelled chest belt
- nfle12 (nfle): no labelled chest belt
- nfle13 (nfle): no labelled chest belt
- nfle14 (nfle): no labelled chest belt
- nfle15 (nfle): no labelled chest belt
- nfle16 (nfle): no labelled chest belt
- nfle17 (nfle): no labelled chest belt
- nfle18 (nfle): no labelled chest belt
- nfle19 (nfle): no labelled chest belt
- nfle20 (nfle): no labelled chest belt
- nfle21 (nfle): no labelled chest belt
- nfle22 (nfle): no labelled chest belt
- nfle23 (nfle): no labelled chest belt
- nfle24 (nfle): no labelled chest belt
- nfle25 (nfle): review: respiratory channels share rapid fluctuations; cause unresolved so the whole respiratory recording is held
- nfle26 (nfle): no labelled chest belt
- nfle27 (nfle): no labelled chest belt
- nfle28 (nfle): no labelled chest belt
- nfle29 (nfle): no labelled chest belt
- nfle30 (nfle): no labelled chest belt
- nfle32 (nfle): no labelled chest belt
- nfle33 (nfle): leg emg not verified; review: leg candidates are not emg-like (under 10% of power above 20 Hz)
- nfle34 (nfle): no labelled chest belt
- nfle35 (nfle): no labelled chest belt
- nfle36 (nfle): no labelled chest belt
- nfle37 (nfle): no labelled chest belt
- nfle38 (nfle): no labelled chest belt
- nfle39 (nfle): no labelled chest belt
- nfle40 (nfle): no labelled chest belt
- plm1 (plm): no usable leg emg
- plm2 (plm): no labelled chest belt
- plm3 (plm): no labelled chest belt
- plm6 (plm): no labelled chest belt
- plm7 (plm): no labelled chest belt
- plm9 (plm): no labelled chest belt
- rbd2 (rbd): no labelled chest belt
- rbd9 (rbd): no labelled chest belt
- rbd11 (rbd): leg emg not verified; review: edf is byte-identical to rbd10.edf (same sha-256) with a different hypnogram; kept rbd10 (lower number) to avoid one night appearing twice
- rbd15 (rbd): no labelled chest belt
- rbd17 (rbd): no labelled chest belt
- rbd18 (rbd): no labelled chest belt
- rbd19 (rbd): no labelled chest belt
- rbd20 (rbd): no labelled chest belt
- rbd21 (rbd): no labelled chest belt
- rbd22 (rbd): no labelled chest belt
- sdb1 (sdb): no usable leg emg; review: leg channels have invalid calibration fields and hit the 16-bit storage limits in 5% of samples

## Share of epochs per stage (included, preprocessed nights)

| stage | epochs | share |
|---|---|---|
| wake | 6499 | 18.4% |
| n1 | 1490 | 4.2% |
| n2 | 11060 | 31.2% |
| n3 | 7084 | 20.0% |
| rem | 4185 | 11.8% |
| unknown | 5096 | 14.4% |

## Signal flags per night

- ins1: thorax: nan epochs 7.3%, flat epochs 0.0%; tib_left: nan epochs 0.4%, flat epochs 0.0%; tib_right: nan epochs 0.4%, flat epochs 0.0%
- ins3: thorax: nan epochs 1.3%, flat epochs 0.0%; tib_left: nan epochs 0.0%, flat epochs 0.0%; tib_right: nan epochs 0.0%, flat epochs 0.0%
- ins8: thorax: nan epochs 14.1%, flat epochs 0.0%; tib_left: nan epochs 0.6%, flat epochs 0.0%; tib_right: nan epochs 0.1%, flat epochs 0.0%
- ins9: thorax: nan epochs 6.8%, flat epochs 0.0%; tib_left: nan epochs 0.7%, flat epochs 0.0%; tib_right: nan epochs 0.4%, flat epochs 0.0%
- n1: thorax: nan epochs 5.1%, flat epochs 0.0%; tib_left: nan epochs 0.1%, flat epochs 0.0%; tib_right: nan epochs 0.0%, flat epochs 0.0%
- n8: thorax: nan epochs 0.0%, flat epochs 0.0%; tib_left: nan epochs 0.0%, flat epochs 0.0%; tib_right: nan epochs 0.0%, flat epochs 0.0%
- nfle25: thorax: nan epochs 0.0%, flat epochs 0.0%; tib_left: nan epochs 0.3%, flat epochs 0.0%; tib_right: nan epochs 0.1%, flat epochs 0.0%
- nfle31: thorax: nan epochs 31.7%, flat epochs 0.0%; tib_left: nan epochs 4.5%, flat epochs 0.0%; tib_right: nan epochs 2.2%, flat epochs 0.0%
- nfle33: thorax: nan epochs 0.0%, flat epochs 0.0%; tib_left: nan epochs 100.0%, flat epochs 0.0%; tib_right: nan epochs 100.0%, flat epochs 0.0%
- plm1: thorax: nan epochs 11.6%, flat epochs 0.0%; tib_left: missing; tib_right: missing
- plm10: thorax: nan epochs 11.6%, flat epochs 0.0%; tib_left: nan epochs 0.2%, flat epochs 0.0%; tib_right: nan epochs 8.9%, flat epochs 0.0%
- plm4: thorax: nan epochs 5.0%, flat epochs 0.0%; tib_left: nan epochs 1.3%, flat epochs 0.0%; tib_right: nan epochs 1.1%, flat epochs 0.0%
- plm5: thorax: nan epochs 8.9%, flat epochs 0.0%; tib_left: nan epochs 14.5%, flat epochs 0.0%; tib_right: nan epochs 3.7%, flat epochs 0.0%
- plm8: thorax: nan epochs 7.5%, flat epochs 0.0%; tib_left: nan epochs 0.0%, flat epochs 0.0%; tib_right: nan epochs 0.0%, flat epochs 0.0%
- rbd1: thorax: nan epochs 9.2%, flat epochs 0.0%; tib_left: nan epochs 0.0%, flat epochs 0.0%; tib_right: nan epochs 0.0%, flat epochs 0.0%
- rbd10: thorax: nan epochs 11.5%, flat epochs 0.0%; tib_left: nan epochs 3.1%, flat epochs 0.0%; tib_right: nan epochs 1.7%, flat epochs 0.0%
- rbd11: thorax: nan epochs 11.5%, flat epochs 0.0%; tib_left: nan epochs 3.1%, flat epochs 0.0%; tib_right: nan epochs 1.7%, flat epochs 0.0%
- rbd12: thorax: nan epochs 3.1%, flat epochs 0.0%; tib_left: nan epochs 0.7%, flat epochs 0.0%; tib_right: nan epochs 0.1%, flat epochs 0.0%
- rbd13: thorax: nan epochs 0.9%, flat epochs 0.0%; tib_left: nan epochs 0.3%, flat epochs 0.0%; tib_right: nan epochs 2.0%, flat epochs 0.0%
- rbd14: thorax: nan epochs 2.4%, flat epochs 0.0%; tib_left: nan epochs 0.3%, flat epochs 0.0%; tib_right: nan epochs 0.0%, flat epochs 0.0%
- rbd16: thorax: nan epochs 31.0%, flat epochs 0.0%; tib_left: nan epochs 0.0%, flat epochs 0.0%; tib_right: missing
- rbd3: thorax: nan epochs 4.0%, flat epochs 0.0%; tib_left: nan epochs 3.9%, flat epochs 0.0%; tib_right: nan epochs 2.6%, flat epochs 0.0%
- rbd4: thorax: nan epochs 24.4%, flat epochs 0.0%; tib_left: nan epochs 0.7%, flat epochs 0.0%; tib_right: nan epochs 1.6%, flat epochs 0.0%
- rbd5: thorax: nan epochs 9.7%, flat epochs 0.0%; tib_left: nan epochs 0.0%, flat epochs 0.0%; tib_right: nan epochs 0.0%, flat epochs 0.0%
- rbd6: thorax: nan epochs 6.4%, flat epochs 0.0%; tib_left: nan epochs 22.7%, flat epochs 0.0%; tib_right: nan epochs 14.8%, flat epochs 0.0%
- rbd7: thorax: nan epochs 0.7%, flat epochs 0.0%; tib_left: nan epochs 0.0%, flat epochs 0.0%; tib_right: nan epochs 0.0%, flat epochs 0.0%
- rbd8: thorax: nan epochs 13.2%, flat epochs 0.0%; tib_left: nan epochs 0.5%, flat epochs 0.0%; tib_right: nan epochs 0.0%, flat epochs 0.0%
- sdb1: thorax: nan epochs 14.8%, flat epochs 0.0%; tib_left: missing; tib_right: missing
- sdb2: thorax: nan epochs 8.6%, flat epochs 0.0%; tib_left: nan epochs 0.0%, flat epochs 0.0%; tib_right: nan epochs 0.0%, flat epochs 0.0%
- sdb3: thorax: nan epochs 17.4%, flat epochs 0.0%; tib_left: nan epochs 16.0%, flat epochs 0.0%; tib_right: nan epochs 1.0%, flat epochs 0.0%
- sdb4: thorax: nan epochs 12.0%, flat epochs 0.0%; tib_left: nan epochs 0.0%, flat epochs 0.0%; tib_right: nan epochs 0.0%, flat epochs 0.0%

Source: CAP Sleep Database (Terzano et al., Sleep Medicine 2001), PhysioNet, ODC-By 1.0.
