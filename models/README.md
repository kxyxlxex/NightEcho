# Models

`stager_pretrained.pt` is the CNN-BiLSTM sleep stager (step 4.4) pre-trained
on simulated sonar from 200 PhysioNet/Computing in Cardiology Challenge 2018
training nights (180 for training, 20 held out). Made with
`nightecho download-p18 --limit 200`, `nightecho simulate --versions 1` and
`nightecho pretrain --epochs 20` on 2026-11-26.

Held-out PhysioNet check (`stager_pretrained.json`): kappa 0.34, recall wake
0.77, NREM 0.58, REM 0.69. Training loss was still falling at epoch 20.

Data: Ghassemi et al., "You Snooze, You Win: the PhysioNet/Computing in
Cardiology Challenge 2018", PhysioNet (Open Data Commons Attribution 1.0).
This is a research model trained on simulated sonar, not a medical device.
