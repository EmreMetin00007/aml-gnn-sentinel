# Sentinel · Bitcoin işlem ağı incelemesi

![Elliptic verisiyle GraphSAGE işlem haritası ve yerel STR / SAR taslağı](docs/network-review.png)

Sentinel, bir Bitcoin işleminin risk skorunu, iki adımlık komşuluğunu ve işlem yönlerini birlikte gösterir. İncelemeyi yapan kişi risk eşiğini ve dönemi değiştirir, bağlantıları araştırır ve gerekirse Türkçe bir **STR / SAR ön inceleme taslağı** indirir. [Akış görünümü](docs/network-flow.png) · [Mobil görünüm](docs/network-mobile.png) · [Colab defteri](notebooks/train_gnn_colab.ipynb) · [Ölçümler](models/metrics.json)

## Haritada işlem inceleme

- **Ağ** görünümü ortak komşuları gruplar. **Akış** görünümü işlemleri ok yönünde soldan sağa, dar ve dikey haritalarda yukarıdan aşağıya sıralar. Oklar her iki görünümde de aynı veri setindeki yönlü bağlantılardır.
- Bir düğümün üzerinde durun veya düğüme dokunun. Merkeze giden yol ve doğrudan bağlantılar vurgulanır. İşlem profilinde tüm gelen ve giden bağlantıların sayıları gösterilir. Komşu listesi yalnızca haritadaki işlemleri içerir.
- **Merkeze al**, eşik üstü bir komşuyu yeni inceleme ve rapor hedefi yapar. **Merkeze dön** geçici seçimi kaldırır. Rapor başlığındaki TX kimliğini kontrol edebilirsiniz.
- Haritayı sürükleyebilir, tam ekran açabilir, **+** ve **−** ile büyütüp küçültebilir veya hedef simgesiyle başlangıç görünümüne dönebilirsiniz. Klavyede yön tuşları haritayı kaydırır, `0` görünümü sıfırlar. `Tab` ile düğüm seçip `Enter` ile profili açabilirsiniz.
- Üstteki çubuklar 35–49. dönemlerdeki test işlemlerini ve eşik üstü işlem sayılarını gösterir. ROC ve PR eğrileri etiketli test işlemlerinin tamamından hesaplanır. Dönem ve risk filtresi bu iki performans ölçümünü değiştirmez.

## Bir işlemin skorunu açıklama

Panelde **İşlem kimliği** alanında `69393254` aratın. Filtrelerin yanındaki **Skoru açıkla** seçeneğini açın. Altın renkli oklar [GNNExplainer](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.explain.algorithm.GNNExplainer.html) tarafından öne çıkarılan yönlü bağlantıları gösterir. Bir adımlı haritada görünmeyen bağlantılar için iki adımı seçin. **Açıklamayı indir** düğmesi işlem, model ve veri kimliklerini, hesaplanan ağırlıkları ve tek tek ölçülen skor değişimlerini JSON olarak verir.

![GNNExplainer bağlantı ve özellik ağırlıkları ile değişim testi](docs/network-explanation.png)

Bu örnekte kayıtlı GraphSAGE skoru **0,8761**. F91 sütunu incelenen 11 işlemin tamamında eğitim ortalamasına çekildiğinde skor **0,7851** oldu. F03 aynı şekilde tek başına değiştirildiğinde skor **0,7425** oldu. F91 daha yüksek maske ağırlığı almasına rağmen F03 değişimi skoru daha çok düşürdü. İki ölçü farklı soruları yanıtlar.

- **Maske** modelin 0,50 kesimindeki sınıf kararını korumak için öğrendiği 0–1 arası ağırlıktır. Her biri 100 adımlık üç çalışmanın (17, 42 ve 73) ortanca ağırlıkları sıralanır. Bağlantılar ve ortak özellikler için en yüksek beş pozitif değer gösterilir. F01–F93 anonim girdi sütunlarıdır. Ağırlıklar yüzdesel katkı, işaretli etki veya suç olasılığı vermez.
- **Δ skor** her seferinde tek bir değişiklikle yeniden hesaplanan skor eksi ilk skordur. Bir bağlantı çıkarıldığında GraphSAGE komşu ortalamasını tekrar hesaplar. Bir özellik incelendiğinde modelin gördüğü bütün işlemlerde o sütun standartlaştırılmış sıfıra çekilir. Değişimler toplanamaz ve nedensellik göstermez.
- **Kapsam** iki katmanın seçilen işleme doğru izlediği en fazla iki adımlık yollardır. İnceleme haritası giden işlemleri de gösterir. Model bu işlemlerin özelliklerini seçilen skora taşımaz. Gelen bağlantısı olmayan işlemlerde yalnızca özellik maskesi hesaplanır. Eşik, görüntü sınırı ve etiketler açıklamanın girdisi değildir.

Çalışma yerel CPU'da, kayıtlı modelin dondurulmuş bir kopyasıyla yapılır. Yeniden eğitim, GPU, Gemini veya internet gerekmez. `models/gnn_aml_model.pt` ve `models/inference_snapshot.pt` aynı eğitimden gelmelidir. Seçilen skor yeniden hesaplanıp doğrulanamazsa açıklama gösterilmez. Ağırlık dosyası yoksa panelin diğer araçları çalışmayı sürdürür.

```powershell
.\.venv\Scripts\python.exe -m src.explain 69393254
```

## Sonuç

**XGBoost, bu zaman ayrımında GraphSAGE'den daha iyi sonuç verdi.** Aşağıdaki değerler Google Colab'da Tesla T4 üzerinde çalıştırılan deneyden gelir. GraphSAGE, 100 epoch boyunca eğitildi. En yüksek doğrulama AP değerine 100. epoch'ta ulaştı. Aynı yerel özellikleri kullanan XGBoost karşılaştırması CPU üzerinde çalıştı.

| Model | Karar eşiği | ROC-AUC | PR-AUC | F1 | Kesinlik | Duyarlılık | Yanlış alarm | Kaçırılan |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GraphSAGE | 0,94252 | 0,8796 | 0,6624 | 0,6501 | 0,7602 | 0,5679 | 194 | 468 |
| XGBoost | 0,68863 | 0,9233 | 0,7775 | 0,7013 | 0,6800 | 0,7239 | 369 | 299 |
| GraphSAGE · panel başlangıcı | 0,80 | 0,8796 | 0,6624 | 0,5075 | 0,4129 | 0,6584 | 1.014 | 370 |

İlk iki eşik doğrulama F1 değerini en yüksek yapan kesimlerdir. Tablo eşikleri yuvarlar. Yazılım tam değerleri ve katı `skor > eşik` kuralını kullanır. PR-AUC, kesinlik–duyarlılık eğrisinin trapez alanıdır. Basamaklı ortalama kesinlik (AP) ayrıca kaydedilir. Testte pozitif oranı %6,50'dir.

**Paneldeki 13.345 uyarının anlamı** — 0,80 eşiğiyle 67.504 test işleminden 13.345'i işaretlendi. Bunların 11.618'inin etiketi bilinmiyor. Etiketi olan 1.727 uyarının 713'ü pozitif, 1.014'ü yanlış alarm. Etiketsiz işlemlerin gerçek sonuçları hakkında çıkarım yapılamaz. Doğrulamada GraphSAGE PR-AUC 0,9248 iken testte 0,6624'e düştü. Pozitif oranı ve döneme bağlı örüntüler değişebildiği için tek bir deneyi gelecekteki performans garantisi olarak yorumlamayın.

## Yerel çalıştırma

Python 3.12 ve `uv` ile Windows PowerShell'de proje dizininden çalıştırın. `models/inference_snapshot.pt` ve `models/metrics.json` zaten varsa eğitim adımını atlayın.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe -m src.gnn_model --device auto --epochs 100
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Tarayıcıda [yerel paneli açın](http://127.0.0.1:8501). Kod CPU üzerinde de çalışır. CUDA kullanacaksanız [PyTorch kurulum sayfasından](https://pytorch.org/get-started/locally/) sisteminize uygun dağıtımı önce aynı ortama kurun. `--device cuda` CUDA yoksa eğitim başlatmadan durur. Yerel kurulumda Python 3.12 ve PyTorch 2.8.0+cu126 doğrulandı. Tekrar eğitimde mevcut çıktıları korumak için `--output models/new_run` kullanın.

## Colab ile eğitim

1. [Bağımsız defteri](notebooks/train_gnn_colab.ipynb) Colab'a yükleyin. Çalışma zamanı türünden T4 GPU seçin. İlk hücre CUDA'yı ve aygıt adını denetler.
2. Hücreleri sırayla çalıştırın. Eğitim kaynakları deftere gömülüdür. Veriler doğrudan Kaggle'dan indirilir. Doğrulama ölçümleri ilk epoch'ta ve her 10 epoch'ta gösterilir.
3. Son hücre `/content/aml-gnn-sentinel/sentinel-private.zip` oluşturur. Özel kullanım için indirin ve içindeki `models/` dizinini proje dizinine alın. Model ile tahmin dosyalarının aynı eğitimden gelmesi gerekir.
4. Kaynakları değiştirdiğinizde `python scripts/build_notebook.py` ile dağıtım defterini güncelleyin. Bu komut proje defterini yeniden üretir, çalışılmış kişisel kopyayı ayrı saklayın.

## Veri ve değerlendirme

[Elliptic tarafından yayımlanan Bitcoin grafı](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) 203.769 işlem, 234.355 yönlü bağlantı ve 49 dönem içerir. İndirme engellenirse yayıncının v1 arşivini `data/raw/elliptic.zip` olarak kaydedin. Doğrulanan SHA-256 değeri `70ed052c52002392720615a03261039b62d1ad594f6081ad021cb174a8ad5717`.

| Dönem | Toplam | Etiketli | Pozitif |
|---|---:|---:|---:|
| Eğitim · 1–29 | 120.804 | 26.381 | 2.871 |
| Doğrulama · 30–34 | 15.461 | 3.513 | 591 |
| Test · 35–49 | 67.504 | 16.670 | 1.083 |

- **Birim** — Her düğüm bir Bitcoin işlemidir. Yönlü kenar işlemden işleme BTC akışını gösterir. Hesap kimliği, kesin tutar veya doğrulanmış aklama yöntemi çıkarılamaz.
- **Etiketler** — Kaynaktaki 1 → pozitif, 2 → negatif, unknown → −1. Bilinmeyen 157.205 işlem komşulukta kalır, eğitim kaybına ve başarı ölçümlerine girmez.
- **Zaman ayrımı** — Kimlikler anahtarla eşleştirilir. Dönemler arası kenarlar reddedilir. Zaman sütunu ve sonraki işlemlerden bilgi taşıyabilecek 72 toplu özellik girdiye alınmaz. Kullanılan 93 yerel özellik yalnızca eğitim dönemlerinden elde edilen ortalama ve standart sapmayla dönüştürülür. Kaynak özellikler anonim olduğu için yayıncının önceki dönüşümlerini bütünüyle denetlemek mümkün değildir.
- **Model** — İki SAGEConv katmanı, 64 gizli kanal, LayerNorm, ReLU ve %30 dropout. Yönlü mesajlar öncüllerden alıcılara gider. BCEWithLogitsLoss pozitif ağırlığı yalnızca etiketli eğitim örneklerinden hesaplanır. Tohum 42. GPU toplama işlemleri ve paket sürümleri küçük farklar yaratabilir.
- **Harita** — Bağlantılar iki yönde taranır ve özgün yönleri korunur. Beyaz baklava işaretli kırmızı düğümler eşik üstü, mavi düğümler diğer işlemlerdir. Çift halkalı düğüm merkezi gösterir. Haritada en fazla 54 işlem gösterilir. Açıklama açıksa altın renkli bağlantıların uçlarına öncelik verilir. Kalan yerler yakınlığa ve skora göre doldurulur. Varsayılan seçim 5–15 doğrudan bağlantısı olan en yüksek skorlu işlemdir. Tam iki adımlık ağ, profil ve kayıt tablosunda korunur.
- **Yorum** — Fan-in ve fan-out en az dört gelen veya giden bağlantıdan türetilen betimleyici kurallardır. İşlem tutarı ve sahip bilgisi olmadan bunlar parçalama ya da aklama kanıtı oluşturmaz. Sınıf ağırlıklı çıktı kalibre edilmiş suç olasılığı olarak kullanılmamalıdır.

## Raporlama ve gizlilik

Başlangıçta raporlar yerel şablon ile üretilir. Uygulama gerçek bir bildirim göndermez. Bir uzmanın incelemesi gerekir. Yalnızca hem seçilen eşiği hem 0,80 sınırını aşan bir işlem için taslak hazırlanır.

Gemini kullanmak için `.env.example` dosyasını `.env` adıyla kopyalayın ve `GEMINI_API_KEY` değerini burada belirleyin. Model adı `GEMINI_MODEL` ile değiştirilebilir. Panelde **Gemini ile hazırla** kutusunu seçin ve rapor düğmesine basın. Bu seçim, en fazla 30 yeniden adlandırılmış işlem skoru ile özet ağ istatistiklerini Google'a gönderir. Ham özellikler, özgün kimlikler, etiketler ve anahtar rapora girmez. Anahtar yoksa veya yapılandırılmış yanıt doğrulanamazsa yerel taslağa geçilir. İndirilecek JSON'da özgün anonim Elliptic işlem kimlikleri bulunur.

## Dosyalar ve test

| Yol | İşlev |
|---|---|
| `src/data_generator.py` | Kaynak arşivi indirme, kimlik denetimi ve zaman maskeleri |
| `src/gnn_model.py` | GraphSAGE ve XGBoost eğitimi, eşik seçimi ve değerlendirme |
| `src/graph_viz.py` | İki adımlık yönlü alt ağ, harita verisi ve Python için Plotly görünümü |
| `src/network.js`, `src/network.css` | Streamlit içinde yerel SVG harita, akış görünümü ve etkileşimli profil |
| `src/explain.py` | Skor doğrulaması, GNNExplainer maskeleri ve tek tek değişim testleri |
| `src/explanation_panel.py` | Açıklama görünümü, önbellek ve JSON indirme |
| `src/llm_analyst.py` | JSON özeti, Gemini ve yerel taslak |
| `models/gnn_aml_model.pt` | GraphSAGE ağırlıkları, ölçekleme parametreleri ve eşik |
| `models/inference_snapshot.pt` | İşlem kimlikleri, girdiler, kenarlar, etiketler ve skorlar |
| `models/xgboost.ubj` | Karşılaştırma modeli |
| `models/metrics.json` | Deney ayarları, eğitim geçmişi ve test hataları |

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Kaydedilmiş modeller mevcutsa testler graf skorlarını ve XGBoost ölçümlerini tekrar hesaplar, arayüzde eşik ve rapor akışını sınar. Ağırlık yoksa bu entegrasyon testleri atlanır. Testler canlı API çağrısı yapmaz.

Ekran görüntülerini yeniden üretmek için isteğe bağlı olarak Playwright kurun. Bu test yerel bir sunucu başlatır ve bitince kapatır.

```powershell
uv pip install --python .venv\Scripts\python.exe playwright
.\.venv\Scripts\python.exe -m playwright install chromium
.\.venv\Scripts\python.exe scripts\capture.py
.\.venv\Scripts\python.exe scripts\capture.py --explain 69393254
```

## Atıf

Veri sağlayıcısı [Elliptic](https://www.elliptic.co/). Veri lisansı [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). Araştırma ve eğitim amaçlı bu portföyde ham veri, dönüştürülmüş graf ve model dosyaları Git kapsamı dışında tutulur. Veri kullanımında yayıncı koşullarını inceleyin.

Weber, M. ve diğerleri (2019). [Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics](https://arxiv.org/abs/1908.02591). KDD Workshop on Anomaly Detection in Finance.
