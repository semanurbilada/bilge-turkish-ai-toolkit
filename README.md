# Turkish AI Toolkit

### Bilge Modelleri için Bağımsız Türkçe Yapay Zekâ Araç Takımı

![Version](https://img.shields.io/badge/version-0.1.0--alpha-orange)
![License](https://img.shields.io/badge/license-Apache%202.0-blue)
![Python](https://img.shields.io/badge/Python-3.10%20--%203.14-3776AB?logo=python&logoColor=white)
![Platform](https://img.shields.io/badge/platform-macOS%20%7C%20Windows-blue)
![Language](https://img.shields.io/badge/language-Türkçe-red)
![Status](https://img.shields.io/badge/status-active%20development-orange)

TÜBİTAK BİLGEM tarafından yayımlanan Bilge Türkçe yapay zekâ modelleri için donanım farkındalığına sahip, platform bağımsız, otomatik kurulum, yerel kullanım ve performans değerlendirme araç seti.

**[Bilge ile geliştirilmiştir.](https://bilge.gov.tr/license/)**

> [!WARNING]
> **Erken Erişim — Aktif Geliştirme**
>
> Proje alfa aşamasındadır. Temel CLI işlevleri, donanım tespiti ve model öneri mekanizması üzerinde doğrulama çalışmaları yürütülmektedir. Farklı fiziksel cihazlarda model kurulumu, inference ve performans testleri devam etmektedir.
>
> Hata bildirimleri ve topluluk katkıları memnuniyetle karşılanmaktadır.

> [!NOTE]
> Bu proje bağımsız bir açık kaynak topluluk çalışmasıdır.
> TÜBİTAK veya BİLGEM'in resmî bir ürünü değildir.
> Model ağırlıkları kendi lisans koşullarına tabidir.

**Ölçüm sonuçları** · [Colab Tesla T4](docs/sonuclar/colab-t4/README.md) · [Windows RTX 3060](docs/sonuclar/windows-rtx3060/) · [Linux CPU](docs/sonuclar/README.md)

## Google Colab'da deneyin

Yerel kurulum gerekmez. Aşağıdaki bağlantılar `main` dalındaki bağımsız notebookları açar. Her resmî model için Hugging Face erişimi gerekir.

| Model | Canlı deneme ve ölçüm | Colab |
| --- | --- | --- |
| Bilge-embedding-1B | Belge arama, cümle benzerliği ve Türkçe STS-B | [![1B modelini Colab'da aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/semanurbilada/bilge-turkish-ai-toolkit/blob/main/notebooks/01_bilge_embedding_1b.ipynb) |
| Bilge-9B-base | Metin tamamlama, perplexity ve Türkçe XCOPA alt kümesi | [![9B modelini Colab'da aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/semanurbilada/bilge-turkish-ai-toolkit/blob/main/notebooks/02_bilge_9b_base.ipynb) |
| Bilge-gemma3-27b-translate | Türkçe ↔ İngilizce çeviri, BLEU ve chrF++ | [![27B modelini Colab'da aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/semanurbilada/bilge-turkish-ai-toolkit/blob/main/notebooks/03_bilge_gemma3_27b_translate.ipynb) |

Tek T4 üzerinde Bilge-embedding-1B, FP16 ile Türkçe STS-B testindeki 1.379 cümle çiftini işledi. 9B için 4 bit yükleme seçeneği var. 27B daha büyük bir GPU gerektirir. [Kurulum, testler ve `experiments` bağlantıları](notebooks/README.md)

## Özellikler

- Otomatik CPU, GPU, RAM, VRAM ve disk analizi
- Donanıma ve kullanım amacına göre model önerisi
- Açıklanabilir model seçim mekanizması
- macOS ve Windows kurulum betikleri
- Hesapsız GGUF kurulumu ve erişim onaylı resmî Hugging Face modelleri
- Yerel ve kurum içi model kurulumu
- Ollama entegrasyonu
- Chatbox AI ve LM Studio bağlantı desteği
- Türkçe komut satırı arayüzü
- Performans ölçümü ve CSV/JSON raporlama

## Hedef Platformlar

| Platform | Mimari | Doğrulama durumu |
| --- | --- | --- |
| macOS 14+ | Apple Silicon | İlk CLI testleri başarılı |
| macOS 14+ | Intel x64 | Fiziksel cihaz testi bekliyor |
| Windows 10 | x64 | RTX 3060 ile 9B metin üretimi ve 1B embedding [testleri tamamlandı](docs/sonuclar/windows-rtx3060/) |
| Windows 11 | x64 | Fiziksel cihaz testi bekliyor |

## 1. Başlangıç

Repository'yi klonlayın:

```bash
git clone https://github.com/semanurbilada/bilge-turkish-ai-toolkit.git
cd bilge-turkish-ai-toolkit
```

Alternatif olarak repository'yi ZIP formatında indirip çıkarabilirsiniz.

### İlk kurulum

[Kurulum kılavuzu](docs/kurulum.md) Windows PowerShell, CMD ve macOS için sıralı komutlar içerir. Mevcut depoyu güncellemek için yerel değişikliklerinizi kaydettikten sonra `git pull --ff-only` çalıştırın.

### macOS

```bash
bash install.sh --auto --context 512
.venv/bin/bilge run "Türkçenin zengin söz varlığı" --model 9b-base
.venv/bin/bilge benchmark --model 9b-base --repetitions 2
.venv/bin/bilge report
```

### Windows PowerShell

```powershell
.\install.ps1 --auto --context 512
.\.venv\Scripts\bilge.exe run "Türkçenin zengin söz varlığı" --model 9b-base
.\.venv\Scripts\bilge.exe benchmark --model 9b-base --repetitions 2
.\.venv\Scripts\bilge.exe report
```

PowerShell betiği engellenirse sistem ilkesini değiştirmeden [Python ile kurulum adımlarını](docs/kurulum.md#windows-1011-x64-ve-rtx-3060) uygulayın. Yalnızca araç takımını kurmak için betiğe `--bootstrap-only` verin. Parametresiz başlatırsanız araç kullanım amacınızı sorar.

**Model kurulumu için** planı inceleyin, [model koşullarını](docs/kaynaklar.md) okuyun ve kabul ediyorsanız onaylayın. Yetersiz kaynak bildirimi alırsanız çalıştırma adımlarına geçmeden önce `doctor` çıktısını kontrol edin. Q4_K_M için yaklaşık 11,30 GiB, küçük embedding modeli için 2,55 GiB boş disk ve uygulamalar için ek alan gerekir.

## 2. Sistem ve Model Analizi

Aşağıdaki örneklerde `bilge` yerine macOS'ta `.venv/bin/bilge`, Windows'ta `.\.venv\Scripts\bilge.exe` kullanabilirsiniz. Ortamı etkinleştirmek isteğe bağlıdır.

```bash
bilge --help
bilge doctor
bilge models
```

Embedding modeli için donanım analizi:

```bash
bilge recommend --purpose embedding --context 1024
```

Herhangi bir model indirmeden kurulum simülasyonu:

```bash
bilge setup --auto --dry-run
```

Hesapsız Q4_K_M sürümünün kaynak tahmini

```bash
bilge setup --model 9b-base --quantization Q4_K_M --dry-run
```

> [!TIP]
> Dry-run seçeneği model indirmeden veya kurulum gerçekleştirmeden önce donanım uyumluluğunu ve tahmini kaynak gereksinimlerini değerlendirmek için kullanılabilir.

## 3. Model Kurulumu

Donanıma uygun otomatik model kurulumu:

```bash
bilge setup --auto
```

Metin için önce AKYWorks Q4_K_M, daha düşük kaynaklar için risorc Q3_K_M ve Q3_K_S değerlendirilir. Bu topluluk dağıtımları Hugging Face hesabı gerektirmez. Araç sabit bir revizyondan kişisel token göndermeden indirir, dosya boyutunu, GGUF başlığını ve SHA-256 özetini denetler. Ollama ile gerçek çıktı alındığında kurulum kaydedilir. Bu sürümlerin `llama-bpe` kuralı kesme işaretli bazı sözcükleri farklı bölebilir.

Hesapsız embedding kurulumu ve denemesi

```bash
bilge setup --auto --purpose embedding --context 512
bilge run "Ankara bir başkenttir." --model embedding-1b --quantization Q4_K_M
bilge benchmark --model embedding-1b --quantization Q4_K_M
```

Bu seçenek Ollama ile vektör üretir. `--model embedding-1b` veya `--model 9b-base` tek başına erişim onaylı resmî BF16 sürümünü seçer. Resmî embedding için özel Python kodunu incelemek ve `--trust-model-code` ile izin vermek gerekir. Hesapsız çeviri ve sohbet kurulumu henüz sağlanmıyor. [Kaynak denetimi ve dağıtım farkları](docs/kaynaklar.md)

Uygun model bulunamadığında kurulum yapılmaz ve kullanıcıya gerekçeleri gösterilir.

### Model Ailesi

| Model | Kullanım amacı | Resmî ağırlıklar (TÜBİTAK BİLGEM) | Topluluk GGUF |
| --- | --- | --- | --- |
| Bilge-1B-base | Temel dil modeli | Henüz erişilebilir değil | — |
| Bilge-embedding-1B | Embedding ve anlamsal arama | ✅ [BF16](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) | ✅ Q4_K_M |
| Bilge-9B-base | Temel dil modeli ve metin üretimi | ✅ [BF16](https://huggingface.co/BILGEM-AI/Bilge-9B-base) | ✅ Q3_K_S, Q3_K_M, Q4_K_M, Q5_K_M, Q6_K, Q8_0 |
| Bilge-gemma3-27B-translate | Çeviri | ✅ [BF16](https://huggingface.co/BILGEM-AI/Bilge-gemma3-27b-translate) | — |
| Bilge-gemma3-27B-it | Komut tabanlı metin üretimi | Henüz erişilebilir değil | — |

- **Resmî ağırlıklar:** TÜBİTAK BİLGEM tarafından yayımlanan model ağırlıklarıdır. Hugging Face erişim onayı gerektirir.
- **Topluluk GGUF:** Resmî modeller temel alınarak bağımsız geliştiriciler tarafından dönüştürülmüş ve nicemlenmiş, resmî olmayan ağırlık dağıtımlarıdır.
- **—:** Araç takımının kataloğunda doğrulanmış bir dağıtım bulunmamaktadır.

Modellerin listelenmesi, ağırlıklarının erişilebilir veya mevcut cihazla uyumlu olduğu anlamına gelmez.

Güncel model erişim durumunu görmek için:

```bash
bilge models
```

[Model bilgileri ve lisans koşulları](docs/modeller.md)

### Donanım Gereksinimleri

8 GB ve 16 GB RAM'e sahip bilgisayarlarda, kullanılabilir bellek ve disk kapasitesine bağlı olarak embedding modelleri veya uyumlu quantized GGUF dosyaları değerlendirilebilir.

9B ve 27B parametreli resmî BF16 model ağırlıkları daha yüksek donanım kaynakları gerektirir.

Base modeller, instruction-tuned sohbet modelleriyle aynı kullanım özelliklerine sahip değildir.

## 4. Yerel ve Kurum İçi Model Kurulumu

Lisans koşullarına uygun olarak önceden edinilmiş, uyumlu GGUF model dosyaları Ollama üzerinden kullanılabilir.

Kurulum simülasyonu:

```bash
bilge setup --local --file "model.gguf" --model 9b-base --context 1024 --dry-run
```

Model kurulumu ve Chatbox AI bağlantısı:

```bash
bilge setup --local --file "model.gguf" --model 9b-base --context 1024 --ui chatbox
```

Modeli çalıştırmak için:

```bash
bilge run "Türkiye'nin başkenti" --model 9b-base
```

Kurum içindeki ortak klasör veya NAS üzerinden kurulum için, model lisansı ve erişim koşulları doğrulandıktan sonra `--local` yerine `--corporate` seçeneği kullanılabilir.

Sağlayıcı tarafından yayımlanan SHA-256 özeti mevcutsa `--sha256` seçeneği ile dosya doğrulaması yapılabilir.

Yerel dosya kullanımında Hugging Face hesabı teknik olarak gerekli değildir. Modelin lisans ve erişim koşulları geçerliliğini korur.

Ollama, model dosyasının ek bir yerel kopyasını oluşturabileceğinden yeterli disk alanı ayrılmalıdır.

[Çevrimdışı ve kurum içi kurulum kılavuzu](docs/kurulum.md)

## 5. Grafik Arayüz Entegrasyonu

Araç takımı aşağıdaki uygulamalarla yerel model kullanımını desteklemeyi hedefler:

- Ollama
- Chatbox AI
- LM Studio

Uygulamaların mevcut kurulumları donanım analizi sırasında tespit edilir.

Grafik arayüz kullanımı isteğe bağlıdır. Otomatik yapılandırmanın desteklenmediği durumlarda bağlantı adımları kullanıcıya sunulur.

[Grafik arayüz bağlantı kılavuzu](docs/kurulum.md)

## 6. Benchmark ve Performans Değerlendirmesi

Kurulmuş ve çalışır durumdaki bir model için:

```bash
bilge benchmark --model 9b-base --quantization Q4_K_M --repetitions 2
```

Kaydedilen sonuçları özetlemek için:

```bash
bilge report
```

Benchmark kapsamında model türüne ve inference backend'ine bağlı olarak aşağıdaki metrikler değerlendirilebilir:

- Model yükleme süresi
- İlk token üretim süresi (TTFT)
- Token üretim hızı (tokens/s)
- Prompt işleme süresi
- Toplam inference süresi
- RAM tüketimi
- VRAM tüketimi
- Embedding üretim süresi
- Embedding throughput
- Cosine similarity

Sonuçlar JSON ve UTF-8 CSV dosyalarına kaydedilir. Soğuk ve sıcak istekler, kısa ve orta girdiler ayrı özetlenir. İsteğe bağlı `--warmup 1` bir ölçüm dışı tur ekler. Bu kısa testler yerel çıkarım hızını ve çalışabilirliği değerlendirir. Dil kalitesi veya MLPerf sertifikası ölçülmez.

[Ölçüm arşivi](docs/sonuclar/README.md) · [Q3–Q8 karşılaştırma komutları](docs/kurulum.md#9b-sürümlerini-karşılaştırma)

Ölçülemeyen değerler gerçek ölçüm gibi raporlanmaz.

[Benchmark metodolojisi](docs/olcum.md)

## 7. Doğrulama ve Test Sonuçları

### Google Colab · Bilge-embedding-1B

14 Aralık 2026'da resmî model, Tesla T4 üzerinde FP16 ile çalıştı. Türkçe STS-B testindeki **1.379 cümle çifti** için modelin benzerlik puanları ile referans puanlar arasındaki Spearman korelasyonu **0,8406**, Pearson korelasyonu **0,8271** oldu.

![Türkçe STS-B korelasyonları ve beş hız ölçümü. 12 belgenin medyan kodlama süresi 48,25 ms, hazır dizinde tek sorgunun medyan arama süresi 20,86 ms.](docs/sonuclar/colab-t4/embedding-1b-fp16.svg)

Ayrı bir arama testinde model 12 sorunun tamamında doğru belgeyi ilk sıraya yerleştirdi. Bu 12 kısa belge için medyan kodlama hızı **248,70 belge/sn** oldu. Hazır dizinde aynı soruyu beş kez aradığımızda medyan gecikme **20,86 ms** ölçüldü.

[Deney koşulları ve sonuçların yorumu](docs/sonuclar/colab-t4/README.md) · [JSON](docs/sonuclar/colab-t4/embedding-1b-fp16.json) · [CSV](docs/sonuclar/colab-t4/embedding-1b-fp16.csv)

### İlk Fiziksel Cihaz Doğrulaması

**Test tarihi:** 12 Aralık 2026

| Donanım | Özellik |
| --- | --- |
| İşletim sistemi | macOS 14.6 |
| İşlemci | Apple M1 |
| Mimari | ARM64 |
| CPU çekirdek sayısı | 8 |
| Unified Memory | 16 GiB |
| GPU hızlandırma | Metal |
| Python | 3.13.12 |

| Test | Sonuç |
| --- | --- |
| CLI başlatma | Başarılı |
| Donanım tespiti | Başarılı |
| Apple Silicon tespiti | Başarılı |
| Metal tespiti | Başarılı |
| Ollama tespiti | Başarılı |
| Chatbox AI tespiti | Başarılı |
| Model listeleme | Başarılı |
| Kurulum simülasyonu | Başarılı |
| Yetersiz kaynak kontrolü | Başarılı |
| Gerçek model kurulumu | Test bekliyor |
| Model inference | Test bekliyor |
| Performans benchmark | Test bekliyor |

Kurulum simülasyonunda yetersiz kullanılabilir RAM ve disk alanı nedeniyle uygun olmayan BF16 model kurulumu önerilmemiştir.

### Windows ve birim testleri

Windows 10 x64 build 19045, Ryzen 5 5600, RTX 3060 12 GiB ve 15,92 GiB RAM üzerinde Python 3.12.8 sanal ortamı, öneri ve donanım kontrolleri çalıştı. İlk testte yanlış görünen platform desteği için Windows 10 ve 11 regresyon testleri eklendi.

İlk fiziksel cihaz denemelerinde macOS ve Windows üzerinde 14 test geçti. 13 Aralık 2026'da Linux geliştirme ortamında genişletilmiş 33 hızlı test geçti. Otomatik testler gerçek model indirmez.

### Model Performans Sonuçları

Linux CPU üzerinde Ollama 0.40.22 ile 512 token bağlamda alınan ilk sonuçlar aşağıdadır. 9B hızları orta uzunlukta iki sıcak isteğin, embedding hızı üç metinlik iki sıcak grubun medyanıdır. Farklı dağıtımlar, önbellek ve bellek baskısı süreleri etkiler.

| Topluluk modeli | Sıcak hız | Örneklenen en yüksek RSS | Rapor |
| --- | ---: | ---: | --- |
| AKYWorks 9B Q4_K_M | 1,15 token/sn | 5,20 GiB | [JSON](docs/sonuclar/9b-base-q4_k_m.json) |
| risorc 9B Q3_K_S | 1,73 token/sn | 4,02 GiB | [JSON](docs/sonuclar/9b-base-q3_k_s.json) |
| risorc embedding 1B Q4_K_M | 3,63 metin/sn | 1,31 GiB | [JSON](docs/sonuclar/embedding-1b-q4_k_m.json) |

Fiziksel cihazlarda doğrulama durumu

| Cihaz | RAM | Model | Quantization | Backend | Tokens/s |
| --- | --- | --- | --- | --- | --- |
| Apple M1 | 16 GiB | — | — | — | Test bekliyor |
| Windows PC | 8 GiB | — | — | — | Test bekliyor |
| Windows PC · RTX 3060 | 16 GiB | [Bilge-9B-base](docs/sonuclar/windows-rtx3060/9b-base-q4_k_m.json) | Q4_K_M | Ollama | Kısa 56,45 · Orta 53,97 |


## Fiziksel Cihaz Doğrulaması — Windows

Test tarihi: 13–14 Aralık 2026

### Deney Ortamı

| Bileşen | Konfigürasyon |
| --- | --- |
| İşletim sistemi | Windows 10 x64 |
| CPU | AMD Ryzen 5 5600 |
| RAM | 16 GiB |
| GPU | NVIDIA RTX 3060 |
| VRAM | 12 GiB |
| Python | 3.12.8 |
| Ollama | 0.40.22 |
| PyTorch | 2.11.0+cu128 |
| Sentence Transformers | 5.7.0 |
| Context length | 512 |
| Warm-up | 1 |
| Ölçüm tekrarı | Profil başına 5 |

### Metin Üretimi Performansı

| Model | Nicemleme | Profil | Medyan token/s | TTFT |
| --- | --- | --- | ---: | ---: |
| Bilge-9B-base | Q4_K_M | Kısa | 56.453 | 32 ms |
| Bilge-9B-base | Q4_K_M | Orta | 53.971 | 26 ms |

### Embedding Performansı

| Metrik | Q4_K_M GGUF | Orijinal BF16 |
| --- | ---: | ---: |
| Backend | Ollama | Sentence Transformers |
| Medyan metin/s | 123.390 | 171.104 |
| Medyan embedding süresi | 0.024 s | 0.018 s |
| Örneklenen maksimum RAM | 1.30 GiB | 3.06 GiB |
| Embedding boyutu | 2048 | 2048 |
| Benzer metin kosinüsü | 0.924 | 0.922 |
| Farklı metin kosinüsü | 0.231 | 0.222 |

### Model Kaynakları

- Bilge-9B-base Q4_K_M: AKYWorks topluluk dağıtımı.
- Bilge-embedding-1B Q4_K_M: risorc topluluk dağıtımı.
- Bilge-embedding-1B BF16: TÜBİTAK BİLGEM resmî ağırlıkları.

Orijinal embedding model revizyonu:

fe3d333f21dca7dc28d62bffc9d9a8660f2efd16

### Doğrulanan İşlevler

- [x] Donanıma göre otomatik model seçimi
- [x] Hesapsız topluluk GGUF indirme ve kurulum
- [x] SHA-256 dosya bütünlüğü denetimi
- [x] Model önbelleğinin yeniden kullanılması
- [x] Bilge-9B-base Q4_K_M GPU inference
- [x] Bilge-embedding-1B Q4_K_M GPU inference
- [x] Orijinal Bilge-embedding-1B BF16 GPU inference
- [x] Orijinal modelin yerel Safetensors klasöründen kurulumu
- [x] Hugging Face çevrimdışı modunda orijinal model inference
- [x] JSON ve CSV benchmark çıktıları
- [ ] Temiz cihazda tam otomatik Ollama kurulumu
- [ ] macOS uçtan uca inference doğrulaması
- [ ] Orijinal Bilge-9B-base BF16 inference
- [ ] Kapsamlı model kalitesi benchmark'ları

### Deneysel Sınırlamalar

Bu sonuçlar sıcak inference koşullarında gerçekleştirilen ön performans ölçümleridir.

Embedding karşılaştırmasında backend ve model formatı farklılıkları bulunduğundan hız farkı yalnızca nicemleme etkisi olarak yorumlanmamalıdır.

Windows WDDM altında süreç bazlı maksimum VRAM ölçülememiştir.

Orijinal BF16 model yerel dosyalardan çalıştırılmıştır.

Farklı bilgisayarlara dağıtım, modelin lisans ve paylaşım koşullarına tabidir.

Ham deney sonuçları:
[Windows RTX 3060](docs/sonuclar/windows-rtx3060/)

## 8. Sık Karşılaşılan Sorunlar

### bilge: command not found

Bu hata genellikle Python sanal ortamının etkinleştirilmemesi veya araç takımının henüz kurulmaması nedeniyle oluşur.

macOS:

```bash
source .venv/bin/activate
bilge --help
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
bilge --help
```

Sanal ortamı etkinleştirmeden de doğrudan çalıştırabilirsiniz.

macOS:

```bash
.venv/bin/bilge doctor
```

Windows:

```powershell
.\.venv\Scripts\bilge.exe doctor
```

Paket henüz kurulmadıysa sanal ortamı etkinleştirdikten sonra:

```bash
python -m pip install -e .
```

### Uygun model bulunamadı

Bilgisayarınızın kullanılabilir RAM, VRAM veya disk kapasitesi seçilen model için yetersiz olabilir.

```bash
bilge doctor
bilge models
```

Mevcut donanım kaynaklarını ve model erişim durumunu kontrol edin.

### Hugging Face erişim hatası

Erişim kısıtlı modeller için ilgili Hugging Face model sayfasından erişim izni alınması gerekebilir.

Model lisanslarını ve erişim koşullarını kontrol edin.

## 9. Geliştirici Kurulumu

### macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
python -m pytest -q
```

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
python -m pytest -q
```

## 10. Geliştirme Yol Haritası

- [x] Modüler CLI altyapısı
- [x] Donanım tespit mekanizması
- [x] Model kayıt ve öneri sistemi
- [x] macOS ve Windows kurulum betikleri
- [x] Yerel ve kurum içi kurulum altyapısı
- [x] Benchmark ve raporlama altyapısı
- [x] İlk Apple Silicon CLI doğrulaması
- [x] Windows üzerinde izole Python ortamı doğrulaması
- [x] Linux CPU üzerinde 9B ve embedding 1B topluluk sürümlerinin gerçek çıkarım testleri
- [x] Google Colab Tesla T4 üzerinde resmî Bilge-embedding-1B ile Türkçe STS-B, arama ve hız testleri
- [x] Windows 10 üzerinde 16 GiB RAM ve RTX 3060 ile model çalıştırma ve hız ölçümü
- [ ] 8 GiB RAM'li Windows cihazda ve macOS üzerinde model çalıştırma ve hız ölçümü
- [ ] Q3_K_M, Q5_K_M, Q6_K ve Q8_0 ile ek çalışma testleri
- [ ] Chatbox AI ve LM Studio uçtan uca testleri
- [ ] Karşılaştırmalı benchmark sonuçları
- [ ] İlk kararlı sürüm

## 11. Katkıda Bulunma

Hata bildirimleri, donanım uyumluluk sonuçları, performans ölçümleri ve geliştirme önerileri memnuniyetle karşılanmaktadır.

Hata bildirimlerinde işletim sistemi, donanım özellikleri, Python sürümü, model adı ve ilgili terminal çıktılarının paylaşılması önerilir.

Erişim token'larını, kişisel bilgileri veya hassas sistem bilgilerini paylaşmayın.

## 12. Lisans ve Güvenlik

Araç takımının kaynak kodu [Apache 2.0](LICENSE) lisansı kapsamındadır.

Bilge model ağırlıkları kendi lisans ve kullanım koşullarına tabidir.

Telemetri varsayılan olarak kapalıdır. Ollama bağlantısı yerel adres üzerinden gerçekleştirilir.

- [Bilge model lisansı](https://bilge.gov.tr/license/)
- [Model koşulları](docs/modeller.md)
- [Performans ölçümü](docs/olcum.md)
- [Sürüm notları](CHANGELOG.md)

## 13. Kaynaklar

- [TÜBİTAK BİLGEM Bilge](https://www.bilge.gov.tr/)
- [Bilge Açık Modeller](https://www.bilge.gov.tr/acik-modellerimiz/)
- [BILGEM-AI Hugging Face](https://huggingface.co/BILGEM-AI)
- [Ollama](https://ollama.com/)
- [Chatbox AI](https://chatboxai.app/)
- [LM Studio](https://lmstudio.ai/)

## 14. Geliştirici ve Yapay Zekâ Desteği

Projenin geliştirilmesi ve bakımı [Semanur BİLADA](https://github.com/semanurbilada) tarafından yürütülmektedir.

Projenin CLI altyapısı, kurulum betikleri, testleri ve dokümantasyonu geliştirilirken OpenAI Codex'ten destek alınmıştır.