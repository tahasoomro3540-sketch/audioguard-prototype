# Train the AudioGuard model (about 1 hour on Google Colab, free)

## 1. Datasets (download on your side, they are large and need licence acceptance)
- ASVspoof 2019 LA: datashare.ed.ac.uk/handle/10283/3336  (LA_train + protocol files)
- WaveFake: zenodo.org/record/5642694  (AI voices)
- In-the-Wild: deepfake-total.com/in_the_wild  (real-world fakes, best for honest testing)
- Urdu set (your own): record 100+ genuine Urdu clips on phones, and create fakes with an Urdu TTS or voice cloning tool. Put them in urdu/real and urdu/fake.

## 2. Train on Colab
1. colab.research.google.com > New notebook > upload the training folder (or train.py).
2. Cell 1:  !pip install soundfile scikit-learn
3. Cell 2 (example):
   !python train.py --asvspoof LA/ASVspoof2019_LA_train/flac LA/protocols/ASVspoof2019.LA.cm.train.trn.txt --real urdu/real --fake wavefake urdu/fake --out model.json
4. Read the printed held-out accuracy and EER. Download model.json.

## 3. Put the model in the app
Copy model.json next to index.html in BOTH places:
- app/model.json
- AudioGuardAndroid/app/src/main/assets/www/model.json
Rebuild the APK (GitHub Actions run). On the About screen the app then says Trained model loaded and shows the accuracy and EER stored in the file.

## 4. Be honest in the report
- Report accuracy and EER on files not used for training. Best: train on ASVspoof and test on In-the-Wild, the drop shows real-world difficulty.
- This model is a small MLP on 80 log-mel statistics. It is a baseline. RawNet2 / AASIST-lite in PyTorch exported to ONNX is the planned upgrade.
- Features in train.py and index.html are identical. Checked: Python and the app gave the same score (0.2175) on a test clip.
