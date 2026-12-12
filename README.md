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

## Özellikler

- Otomatik CPU, GPU, RAM, VRAM ve disk analizi
- Donanıma ve kullanım amacına göre model önerisi
- Açıklanabilir model seçim mekanizması
- macOS ve Windows kurulum betikleri
- Hugging Face model erişimi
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
| Windows 10 | x64 | Fiziksel cihaz testi bekliyor |
| Windows 11 | x64 | Fiziksel cihaz testi bekliyor |

## 1. Başlangıç

Repository'yi klonlayın:

```bash
git clone https://github.com/semanurbilada/bilge-turkish-ai-toolkit.git
cd bilge-turkish-ai-toolkit
```

Alternatif olarak repository'yi ZIP formatında indirip çıkarabilirsiniz.

### macOS

Etkileşimli kurulum:

```bash
bash install.sh
```

Yalnızca araç takımını kurmak için:

```bash
bash install.sh --bootstrap-only
```

Python sanal ortamını etkinleştirin:

```bash
source .venv/bin/activate
```

### Windows PowerShell

Etkileşimli kurulum:

```powershell
powershell -NoProfile -File .\install.ps1
```

Yalnızca araç takımını kurmak için:

```powershell
powershell -NoProfile -File .\install.ps1 --bootstrap-only
```

Python sanal ortamını etkinleştirin:

```powershell
.\.venv\Scripts\Activate.ps1
```

Kurulum aracı izole bir Python ortamı oluşturur, bilgisayarın donanım özelliklerini inceler ve kullanım amacına uygun modelleri değerlendirir.

Model indirme, kurulum ve gerekli ilave uygulamalar için kullanıcı onayı alınır.

[Detaylı kurulum kılavuzu](docs/kurulum.md)

## 2. Sistem ve Model Analizi

Kurulum tamamlandıktan ve sanal ortam etkinleştirildikten sonra:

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

Belirli bir model için kurulum simülasyonu:

```bash
bilge setup --model 9b-base --purpose metin --dry-run
```

> [!TIP]
> Dry-run seçeneği model indirmeden veya kurulum gerçekleştirmeden önce donanım uyumluluğunu ve tahmini kaynak gereksinimlerini değerlendirmek için kullanılabilir.

## 3. Model Kurulumu

Donanıma uygun otomatik model kurulumu:

```bash
bilge setup --auto
```

Araç takımı model seçiminde kullanılabilir RAM, VRAM, disk alanı, model formatı ve kullanım amacını dikkate alır.

Uygun model bulunamadığında kurulum yapılmaz ve kullanıcıya gerekçeleri gösterilir.

### Model Ailesi

| Model | Kullanım amacı |
| --- | --- |
| Bilge-1B-base | Temel dil modeli |
| Bilge-embedding-1B | Embedding ve anlamsal arama |
| Bilge-9B-base | Temel dil modeli ve metin üretimi |
| Bilge-gemma3-27B-translate | Çeviri |
| Bilge-gemma3-27B-it | Komut tabanlı metin üretimi |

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
bilge benchmark --model 9b-base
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

Sonuçlar JSON ve CSV formatlarında kaydedilir.

Ölçülemeyen değerler gerçek ölçüm gibi raporlanmaz.

[Benchmark metodolojisi](docs/olcum.md)

## 7. Doğrulama ve Test Sonuçları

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

### Birim Testleri

| Metrik | Sonuç |
| --- | --- |
| Toplam test | 14 |
| Başarılı | 14 |
| Başarısız | 0 |
| Bağımlılık uyarısı | 2 |
| Test süresi | 0.44 saniye |

İlk testler Python 3.13.12 kullanılan Miniconda ortamında gerçekleştirilmiştir. İzole sanal ortam doğrulaması ayrıca yapılacaktır.

Bu sonuçlar CLI ve birim testlerini temsil etmektedir. Gerçek model inference veya performans benchmark sonuçları değildir.

### Model Performans Sonuçları

| Cihaz | RAM | Model | Quantization | Backend | Tokens/s |
| --- | --- | --- | --- | --- | --- |
| Apple M1 | 16 GiB | — | — | — | Test bekliyor |
| Windows PC | 8 GiB | — | — | — | Test bekliyor |
| Windows PC | 16 GiB | — | — | — | Test bekliyor |

Fiziksel cihaz testleri tamamlandıkça gerçek performans ölçümleri paylaşılacaktır.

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
- [ ] İzole Python ortamı doğrulaması
- [ ] Gerçek Bilge model inference testleri
- [ ] Windows fiziksel cihaz testleri
- [ ] Quantized model uyumluluk doğrulaması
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