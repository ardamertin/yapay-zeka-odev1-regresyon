"""
Ödev 1: Bir regresyon probleminde ağ meta parametrelerinin ağ performansına etkisi
Hedef: y = 1 + sin(pi * p / 4),  -2 <= p <= 2
Ağ: Keras, çıkış katmanı 1 lineer nöron, 300 epoch, tam batch (81 örnek)
Rastgele çekirdek: okul numarasının son 2 hanesi = 12

Deneyler sırayla yapılır; her deneyde bir önceki deneyin en iyi değeri sabit tutulur.
Çıktılar: sonuclar/*.csv, grafikler/*.png
"""
import os, sys, json
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
from time import perf_counter
import numpy as np
import pandas as pd
import keras
from keras import layers, initializers
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 12
EPOCHS = 300
CIKTI = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(f"{CIKTI}/sonuclar", exist_ok=True)
os.makedirs(f"{CIKTI}/grafikler", exist_ok=True)

p = np.linspace(-2, 2, 81).reshape(-1, 1).astype("float32")
t = (1.0 + np.sin(np.pi * p / 4.0)).astype("float32")
SS_TOT = float(np.sum((t - t.mean()) ** 2))

AKT = {"Lineer": "linear", "Sigmoid": "sigmoid", "Hiperbolik Tanjant": "tanh",
       "ReLU": "relu", "LeakyReLU": "leaky_relu", "ELU": "elu", "SiLU": "silu"}


def baslatici(ad):
    if ad == "normal":
        return initializers.RandomNormal(mean=0.0, stddev=1.0, seed=SEED)
    return initializers.RandomUniform(minval=-1.0, maxval=1.0, seed=SEED)


def optimizer(ad, lr):
    return {"SGD": keras.optimizers.SGD, "RMSProp": keras.optimizers.RMSprop,
            "ADAM": keras.optimizers.Adam}[ad](learning_rate=lr)


class Kayit(keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.mse, self.r2, self.cikis = [], [], []

    def on_epoch_end(self, epoch, logs=None):
        y = self.model(p, training=False).numpy()
        sse = float(np.sum((t - y) ** 2))
        self.mse.append(sse / len(p))
        self.r2.append(1 - sse / SS_TOT)
        self.cikis.append(y.ravel().copy())


def calistir(akt="ReLU", lr=0.1, opt="SGD", dagilim="normal", katman=1, noron=2):
    keras.utils.set_random_seed(SEED)
    m = keras.Sequential([keras.Input(shape=(1,))])
    for i in range(katman):
        m.add(layers.Dense(noron, kernel_initializer=baslatici(dagilim),
                           bias_initializer=baslatici(dagilim)))
        if AKT[akt] == "leaky_relu":
            m.add(layers.LeakyReLU(negative_slope=0.01))
        else:
            m.add(layers.Activation(AKT[akt]))
    m.add(layers.Dense(1, activation="linear", kernel_initializer=baslatici(dagilim),
                       bias_initializer=baslatici(dagilim)))
    m.compile(optimizer=optimizer(opt, lr), loss="mse")
    k = Kayit()
    b = perf_counter()
    m.fit(p, t, epochs=EPOCHS, batch_size=len(p), verbose=0, callbacks=[k], shuffle=False)
    sure = perf_counter() - b
    mse = k.mse[-1]
    if not np.isfinite(mse):
        mse = float("nan")
    return dict(MSE=mse, RMSE=float(np.sqrt(mse)) if np.isfinite(mse) else float("nan"),
                R2=k.r2[-1], Sure=sure, kayit=k)


def en_iyi(sonuclar):
    """RMSE'si en küçük olanın anahtarı (nan'lar elenir)."""
    gecerli = {k: v for k, v in sonuclar.items() if np.isfinite(v["RMSE"])}
    return min(gecerli, key=lambda k: gecerli[k]["RMSE"])


deneyler = [
    ("Tablo1_aktivasyon", "akt", list(AKT.keys())),
    ("Tablo2_ogrenme_orani", "lr", [0.1, 0.01, 0.001]),
    ("Tablo3_optimizer", "opt", ["SGD", "RMSProp", "ADAM"]),
    ("Tablo4_dagilim", "dagilim", ["normal", "uniform"]),
    ("Tablo5_gizli_katman", "katman", [1, 2, 5, 10, 20]),
    ("Tablo6_noron", "noron", [2, 5, 10, 20, 50]),
]

ayar = dict(akt="ReLU", lr=0.1, opt="SGD", dagilim="normal", katman=1, noron=2)
ozet = []
tum_en_iyiler = {}
for ad, anahtar, degerler in deneyler:
    sonuc = {}
    sabit = dict(ayar)
    for d in degerler:
        a = dict(ayar)
        a[anahtar] = d
        sonuc[d] = calistir(**a)
        r = sonuc[d]
        print(f"{ad} | {anahtar}={d} | RMSE={r['RMSE']:.5f} R2={r['R2']:.5f} t={r['Sure']:.1f}s", flush=True)
    iyi = en_iyi(sonuc)
    ayar[anahtar] = iyi
    tum_en_iyiler[ad] = (anahtar, iyi, sabit, sonuc)
    pd.DataFrame([{anahtar: d, "MSE": r["MSE"], "RMSE": r["RMSE"], "R2": r["R2"], "Sure_sn": r["Sure"],
                   "en_iyi": d == iyi} for d, r in sonuc.items()]).to_csv(
        f"{CIKTI}/sonuclar/{ad}.csv", index=False)
    ozet.append(dict(tablo=ad, degisen=anahtar, en_iyi=str(iyi), sabit_ayar={k: str(v) for k, v in sabit.items() if k != anahtar}))

    # --- yalnızca en iyi sonuç için grafikler ---
    r = sonuc[iyi]["kayit"]
    ep = np.arange(1, EPOCHS + 1)
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    ax[0].semilogy(ep, r.mse, color="tab:blue")
    ax[0].set(title="Epoch / MSE (log)", xlabel="Epoch", ylabel="MSE")
    ax[1].plot(p, t, "k--", label="Hedef")
    for e in (1, 10, 50, 100):
        ax[1].plot(p, r.cikis[e - 1], alpha=.45, lw=1, label=f"Epoch {e}")
    ax[1].plot(p, r.cikis[-1], "r", lw=2, label=f"Epoch {EPOCHS}")
    ax[1].set(title="Hedef - Ağ çıkışı", xlabel="p", ylabel="y")
    ax[1].legend(fontsize=8)
    ax[2].plot(ep, r.r2, color="tab:green")
    ax[2].set(title="Epoch / R²", xlabel="Epoch", ylabel="R²", ylim=(min(-0.1, min(r.r2)), 1.02))
    fig.suptitle(f"{ad} - en iyi: {anahtar}={iyi} | RMSE={sonuc[iyi]['RMSE']:.4f}, R²={sonuc[iyi]['R2']:.4f}")
    for x in ax:
        x.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(f"{CIKTI}/grafikler/{ad}_en_iyi.png", dpi=130)
    plt.close(fig)

json.dump(dict(seed=SEED, epoch=EPOCHS, deneyler=ozet, nihai_ayar={k: str(v) for k, v in ayar.items()}),
          open(f"{CIKTI}/sonuclar/ozet.json", "w"), ensure_ascii=False, indent=2)
print("NIHAI:", ayar)
