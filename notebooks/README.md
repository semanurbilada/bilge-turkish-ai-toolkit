# Bilge modellerini Colab ve Jupyter'da deneyin

Her notebook tek başına çalışır. Repoyu klonlamak veya `bilge` komutunu kurmak gerekmez. Hazır sürümü çalıştırmak için **main**, değişiklik yapmak için **experiments** sütununu kullanın.

| Notebook | main | experiments |
|---|---|---|
| 01 · Embedding 1B | [![1B main](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/semanurbilada/bilge-turkish-ai-toolkit/blob/main/notebooks/01_bilge_embedding_1b.ipynb) | [![1B experiments](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/semanurbilada/bilge-turkish-ai-toolkit/blob/experiments/notebooks/01_bilge_embedding_1b.ipynb) |
| 02 · 9B Base | [![9B main](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/semanurbilada/bilge-turkish-ai-toolkit/blob/main/notebooks/02_bilge_9b_base.ipynb) | [![9B experiments](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/semanurbilada/bilge-turkish-ai-toolkit/blob/experiments/notebooks/02_bilge_9b_base.ipynb) |
| 03 · Gemma 3 27B Translate | [![27B main](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/semanurbilada/bilge-turkish-ai-toolkit/blob/main/notebooks/03_bilge_gemma3_27b_translate.ipynb) | [![27B experiments](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/semanurbilada/bilge-turkish-ai-toolkit/blob/experiments/notebooks/03_bilge_gemma3_27b_translate.ipynb) |

**Tek T4 ile önce 1B’yi, sonra yeni bir oturumda 9B’yi deneyin.** Çeviri için daha büyük GPU ayırın.

| Notebook | Canlı deneme | Hızlı ölçüm | İsteğe bağlı test |
|---|---|---|---|
| [01 · Embedding 1B](01_bilge_embedding_1b.ipynb) | Belge arama, iki cümlenin benzerliği | İsabet@1, Recall@3, MRR, belge/sn, sorgu gecikmesi | [Türkçe STS-B](https://huggingface.co/datasets/trmteb/stsb-tr) ile Spearman ve Pearson |
| [02 · 9B Base](02_bilge_9b_base.ipynb) | Yazdığınız metnin devamını izleme | Perplexity, iki olası devamı puanlama | [XCOPA](https://github.com/cambridgeltl/xcopa) Türkçe test bölümünden 100 soru |
| [03 · Gemma 3 27B Translate](03_bilge_gemma3_27b_translate.ipynb) | Türkçeden İngilizceye ve İngilizceden Türkçeye çeviri | Her yön için BLEU ve chrF++ | [WMT18](https://www.statmt.org/wmt18/translation-task.html) haber çevirisi, yön başına 3.000 cümle |

9B ve 27B ayrıca ilk token gecikmesini, üretim süresini ve token/sn değerini ölçer. Üçü de GPU'da PyTorch'un kullandığı tepe belleği raporlar. 1B eşleşen belgeleri getirir. 9B metin tamamlar. 27B iki dil arasında çeviri yapar. Üçünün de kullanım alanı genel amaçlı sohbetten farklıdır.

## Donanım seçimi

| Resmî model | Yaklaşık ağırlık boyutu | Önerilen boş disk¹ | [Üreticinin BF16 alt sınırı](https://www.bilge.gov.tr/acik-modellerimiz/) | Notebookta ilk deneme |
|---|---:|---:|---:|---|
| [1B](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) | 2,36 GiB | 6 GiB | 4 GB | T4'te FP16 veya yeterli RAM ile CPU'da FP32 |
| [9B](https://huggingface.co/BILGEM-AI/Bilge-9B-base) | 16,82 GiB | 21 GiB | 24 GB | T4'te 4 bit NF4, tek kısa girdi |
| [27B](https://huggingface.co/BILGEM-AI/Bilge-gemma3-27b-translate) | 51,10 GiB | 55 GiB | 80 GB | 24 GB sınıfında NF4 denemesi, daha geniş bellek payı için 40 GB |

¹ Paketler kurulduktan sonra her modelin önbelleği için ayrı ayrı önerilen alan. [NF4](https://huggingface.co/docs/transformers/quantization/bitsandbytes) yükleme sırasında uygulanır. Kaynak ağırlıkların tamamı önce diske iner. [T4'ün 16 GB belleği](https://www.nvidia.com/en-us/data-center/tesla-t4/) 27B için belirlenen 20 GiB boş VRAM eşiğinin altında kalır. Bu notebook o durumda modeli indirmeden durur.

**Colab'da doğrulanan yapılandırma** · Bilge-embedding-1B, Tesla T4 üzerinde FP16 ile çalıştı. [1.379 cümle çiftinin sonuçları, hız ölçümleri ve ham raporlar](../docs/sonuclar/colab-t4/README.md)

9B ve 27B için NF4 önerileri kısa girdilere dayalı tahminlerdir. Colab'da henüz doğrulanmadılar. Modelin belleğe sığması sürücü, paket sürümleri, boş VRAM ve girdi uzunluğuna bağlıdır.

## İlk çalıştırma

1. Tablodaki resmî model bağlantısını açın. Hugging Face hesabınızla koşulları inceleyip erişim alın. [Okuma anahtarınızın](https://huggingface.co/settings/tokens) onayladığınız depoya erişebildiğini kontrol edin.
2. Colab'da **Çalışma zamanı → Çalışma zamanı türünü değiştir** menüsünden GPU seçin. Yerel Jupyter için ayrı bir Python 3.11 veya 3.12 ortamı ve [uygun PyTorch](https://pytorch.org/get-started/locally/) 2.6+ kullanın. Notebooklar farklı Transformers sürümleri kurduğundan model değiştirirken temiz bir çalışma ortamı açın.
3. Hücreleri yukarıdan aşağıya çalıştırın. Anahtarı yalnızca gizli kutuya girin. 1B için ayrıca sabit sürümdeki özel Python kodunu inceleyin. Çalıştırmayı kabul ediyorsanız `KODU_INCELEDIM_VE_ONAYLIYORUM = True` yapın.
4. Örnek çalışınca `ETKILESIM = True` seçip o hücreyi tekrar başlatın. 1B'de örneğin `Kitabımı nasıl iade ederim?` veya `Tren gecikti. || Tren vaktinde gelmedi.` yazın. 9B'de `Sabah pencereyi açtığımda` gibi bir başlangıç verin. 27B'de önce hedef dili (`tr` veya `en`), sonra çevrilecek metni girin. Boş satırla çıkın.
5. Hızlı testleri çalıştırın. Kapsamı büyütmek için aşağıdan bir ayar seçip ilgili hücreyi çalıştırın. Son hücredeki `COLAB_INDIR = True` ile JSON ve CSV dosyalarını indirebilirsiniz. Oturum silinmeden önce çıktıları saklayın.

| Notebook | Kısa deneme | Daha geniş ölçüm |
|---|---|---|
| 1B | `STS_ADEDI = 100` | `STS_ADEDI = 1379` ile tüm test çiftleri |
| 9B | Yerleşik Türkçe metinler | `XCOPA_CALISTIR = True` ve isteğe bağlı olarak perplexity için `METIN_DOSYASI` |
| 27B | `WMT_ADEDI = 25`, `YONLER = ["tr-en"]` | `WMT_ADEDI = 3000`, `YONLER = ["tr-en", "en-tr"]` ile 6.000 üretim |

Kısa örnekler işlev kontrolü içindir. XCOPA ölçümü uyarlanmış 200–299 alt kümesini kullanır. Sonuçları yorumlarken aynı model sürümünü, veri bölümünü, sayısal hassasiyeti ve test ayarlarını karşılaştırın. Nicemleme kaliteyi değiştirebilir. Buradaki ölçümler model kartlarındaki puanları yeniden üretme iddiası taşımaz.

## Colab'dan değişiklik gönderme

Colab'da çalıştırmak veya düzenlemek GitHub'ı otomatik güncellemez. **İki dal da herkese açıktır.** Kişisel bir deneme için **Dosya → Drive'a bir kopya kaydet** seçeneğini kullanın. JSON ve CSV raporlarını ayrıca indirip özel bir klasörde saklayın. Notebooku kaydetmek çalışma ortamındaki dosyaları saklamaz.

1. Yukarıdan `experiments` sürümünü açın. Eski bir Drive kopyasıyla çalışıyorsanız son değişikliklerin üzerine yazmamak için önce [güncel dosyayı](https://github.com/semanurbilada/bilge-turkish-ai-toolkit/tree/experiments/notebooks) kontrol edin.
2. Değişikliği deneyin. Paylaşmadan önce tüm hücre çıktılarını temizleyin, kod ve metin hücrelerindeki kişisel verileri kaldırın. 1B'de özel kod onayını tekrar `False` yapın.
3. **Dosya → GitHub'a bir kopya kaydet** seçeneğini kullanın. Gerekirse Colab'a GitHub yazma izni verin. Depo olarak `semanurbilada/bilge-turkish-ai-toolkit`, dal olarak **`experiments`** seçin. Dosya yolunu koruyun, örneğin `notebooks/01_bilge_embedding_1b.ipynb`. Commit mesajını yazıp kaydedin.
4. [GitHub Actions](https://github.com/semanurbilada/bilge-turkish-ai-toolkit/actions) sonucuna ve [main ile farklara](https://github.com/semanurbilada/bilge-turkish-ai-toolkit/compare/main...experiments) bakın. Hazır olduğunda bu karşılaştırmadan `experiments` → `main` için pull request açın.

Notebooklarda Colab'ın hücre çıktılarını kaydetmeme ayarı açıktır. Diğer editörler bu ayarı yok sayabilir. GitHub denetimi commit gönderildikten sonra çalışır. Gizli bilgileri hücrelere yazmayın. Yerel Git, `results/` ve `notebooks/results/` içindeki ham raporları yok sayar. Yayımlanacak ölçümleri inceleyip yalnızca seçilen dosyaları `docs/sonuclar/` altına ekleyin.

[Google'ın Colab ve GitHub rehberi](https://colab.research.google.com/github/googlecolab/colabtools/blob/main/notebooks/colab-github-demo.ipynb)

**Gizlilik ve lisanslar** · Girdiler açık olan çalışma ortamında işlenir. Colab kullanıyorsanız bu ortam uzaktaki bir sunucudur. Raporlara canlı girdiler eklenmez. Bağımsız topluluk çalışmasının kodu Apache 2.0 kapsamındadır. Modeller ve veri kümeleri kendi kullanım koşullarına tabidir. [Bilge ile geliştirilmiştir](https://bilge.gov.tr/license/).
