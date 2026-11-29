# Ödev 1 – Gözlem notları (yorumları kendi cümlelerinle yazmak için ham veri)
Seed=12, 300 epoch, tam batch (81 nokta), MSE kaybı. Her deneyde önceki deneyin en iyisi sabit.

- Tablo 1 (lr 0.1, SGD, normal, 1x2): En iyi Hiperbolik Tanjant (RMSE 0.0147, R² 0.99957), sonra Sigmoid (0.0184). ReLU/LeakyReLU ~0.054, ELU 0.069, SiLU 0.079, Lineer 0.088 (R² 0.985). Sin eğrisi düzgün ve sınırlı olduğu için tanh/sigmoid uygun; 2 nöronlu ReLU parçalı doğrusal kalıyor. Lineer bile R²=0.98 verir çünkü aralık dar. Süreler (8.8–9.9 sn) neredeyse aynı.
- Tablo 2 (tanh): lr 0.1 → RMSE 0.0147; 0.01 → 0.0897; 0.001 → 0.455 (R² 0.59). 300 epoch'ta küçük lr yeterince ilerleyemedi (eğitim tamamlanmadı).
- Tablo 3: ADAM 0.0106 < SGD 0.0147 < RMSProp 0.110 (lr 0.1, RMSProp için büyük kalmış olabilir – salınım; grafiğe bakıp yorumla).
- Tablo 4: uniform 0.01012 vs normal 0.01058; fark çok küçük (tek tohum, tesadüfi olabilir).
- Tablo 5: 1 ve 2 katman ≈ 0.0101; 5 katman 0.0209; 10 ve 20 katmanda R²≈0 (ağ sabit değere/ortalamaya çöktü, RMSE ≈ 0.71 = hedefin std'si). Derin tanh + normal(σ=1) başlangıç + ADAM lr 0.1 → eğitim kararsız/doyma (gradyan sönmesi). Süre katman arttıkça arttı (10 → 14 sn, 20 → 19 sn).
- Tablo 6: 2 nöron 0.0101, 5 → 0.0105, 10 → 0.0158, 20 → 0.0167, 50 → 0.0751. Daha fazla nöron bu problemde iyileşme getirmedi; lr 0.1 geniş katmanda fazla büyük kalıyor olabilir (grafiklerden doğrula).
- Nihai en iyi: tanh, lr 0.1, ADAM, uniform, 1 gizli katman, 2 nöron (RMSE 0.0101, R² 0.9998).
- Dikkat: Sonuçlar tek tohumla (12) alındı; küçük farklar (özellikle Tablo 4) kesin kanıt değildir. Süre ölçümü her koşuda geri-çağırma (callback) yükünü de içerir.
