"""AudioGuard model training.  label 1 = AI/spoof, 0 = genuine.
Folders:  python train.py --real DIR [DIR..] --fake DIR [DIR..] --out model.json
ASVspoof 2019 LA:  --asvspoof FLAC_DIR PROTOCOL_TXT   (reads bonafide/spoof labels)
Features (must match the app): 16 kHz mono, peak-normalised 4 s segment, 512-pt FFT, hop 256,
40 mel bands, ln energy, mean+std over frames (80 numbers)."""
import argparse, glob, json, os, random
import numpy as np
SR, NFFT, HOP, NM, SEG = 16000, 512, 256, 40, 64000
def _h(f): return 2595*np.log10(1+f/700)
def _g(m): return 700*(10**(m/2595)-1)
def filterbank():
    pts = _g(np.linspace(_h(0), _h(SR/2), NM+2))/(SR/2)*(NFFT//2); k = np.arange(NFFT//2+1)
    return np.array([np.maximum(0, np.minimum((k-pts[m])/(pts[m+1]-pts[m]), (pts[m+2]-k)/(pts[m+2]-pts[m+1]))) for m in range(NM)])
FB = filterbank()
def feats(x):
    x = x/max(np.abs(x).max(), 1e-9)
    n = 1+(len(x)-NFFT)//HOP
    w = 0.5-0.5*np.cos(2*np.pi*np.arange(NFFT)/NFFT)
    idx = np.arange(NFFT)[None, :]+HOP*np.arange(n)[:, None]
    L = np.log(np.maximum((np.abs(np.fft.rfft(x[idx]*w, axis=1))**2) @ FB.T, 1e-10))
    return np.concatenate([L.mean(0), L.std(0)])
def read(path):
    try:
        import soundfile as sf; x, sr = sf.read(path, dtype="float64")
    except ImportError:
        from scipy.io import wavfile; sr, x = wavfile.read(path); x = x/32768.0
    if x.ndim > 1: x = x.mean(1)
    if sr != SR: x = np.interp(np.arange(int(len(x)*SR/sr))*sr/SR, np.arange(len(x)), x)
    return x
def segments(x, maxseg=3):
    if len(x) < SR: return []
    if len(x) < SEG: x = np.resize(x, SEG)
    return [x[i*SEG:(i+1)*SEG] for i in range(min(maxseg, len(x)//SEG))]
def eer(y, p):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y, p); i = np.nanargmin(np.abs(fpr-(1-tpr))); return float((fpr[i]+1-tpr[i])/2)
def main():
    a = argparse.ArgumentParser()
    a.add_argument("--real", nargs="*", default=[]); a.add_argument("--fake", nargs="*", default=[])
    a.add_argument("--asvspoof", nargs=2); a.add_argument("--out", default="model.json"); a.add_argument("--limit", type=int, default=0)
    o = a.parse_args(); items = []
    for d in o.real: items += [(p, 0) for p in glob.glob(os.path.join(d, "**", "*.*"), recursive=True) if p.lower().endswith((".wav", ".flac"))]
    for d in o.fake: items += [(p, 1) for p in glob.glob(os.path.join(d, "**", "*.*"), recursive=True) if p.lower().endswith((".wav", ".flac"))]
    if o.asvspoof:
        for line in open(o.asvspoof[1]):
            t = line.split(); items.append((os.path.join(o.asvspoof[0], t[1]+".flac"), 0 if t[-1] == "bonafide" else 1))
    random.seed(0); random.shuffle(items)
    if o.limit: items = items[:o.limit]
    cut = int(.8*len(items)); sets = {"tr": items[:cut], "te": items[cut:]}   # split by FILE, no leakage
    D = {}
    for k, s in sets.items():
        X, Y = [], []
        for p, y in s:
            try:
                for seg in segments(read(p)): X.append(feats(seg)); Y.append(y)
            except Exception as e: print("skip", p, e)
        D[k] = (np.array(X), np.array(Y)); print(k, D[k][0].shape, "fake share", D[k][1].mean())
    rs = np.random.RandomState(0); X, Y = D["tr"]; i0, i1 = np.where(Y == 0)[0], np.where(Y == 1)[0]; k = min(len(i0), len(i1))   # balance classes (ASVspoof is ~90% fake)
    sel = np.concatenate([rs.choice(i0, k, False), rs.choice(i1, k, False)]); D["tr"] = (X[sel], Y[sel]); print("balanced train:", k, "per class")
    from sklearn.neural_network import MLPClassifier
    mu = D["tr"][0].mean(0); sd = D["tr"][0].std(0)+1e-6
    m = MLPClassifier((32,), max_iter=400, early_stopping=True, random_state=0).fit((D["tr"][0]-mu)/sd, D["tr"][1])
    p = m.predict_proba((D["te"][0]-mu)/sd)[:, 1]; yt = D["te"][1]; acc = float((((p > .5)[yt == 0] == 0).mean() + ((p > .5)[yt == 1] == 1).mean())/2); e = eer(D["te"][1], p)
    print(f"held-out balanced accuracy {acc:.3f}   EER {e:.3f}")
    json.dump({"mu": mu.tolist(), "sd": sd.tolist(), "W1": m.coefs_[0].tolist(), "b1": m.intercepts_[0].tolist(),
               "W2": m.coefs_[1][:, 0].tolist(), "b2": float(m.intercepts_[1][0]), "meta": {"acc": acc, "eer": e, "files": len(items)}}, open(o.out, "w"))
    print("saved", o.out)
if __name__ == "__main__": main()
