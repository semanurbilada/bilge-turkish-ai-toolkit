# Bilge Turkish AI Toolkit

### Bilge Türkçe Yapay Zekâ Model Araç Takımı

![Version](https://img.shields.io/badge/sürüm-v0.1.0--alpha-orange)
![License](https://img.shields.io/badge/lisans-Apache%202.0-blue)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![macOS](https://img.shields.io/badge/macOS-destekleniyor-000000?logo=apple&logoColor=white)
![Windows](https://img.shields.io/badge/Windows-destekleniyor-0078D4)
![Language](https://img.shields.io/badge/dil-Türkçe-red)
[![CI](https://github.com/semanurbilada/bilge-turkish-ai-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/semanurbilada/bilge-turkish-ai-toolkit/actions)

TÜBİTAK BİLGEM tarafından yayımlanan Bilge Türkçe yapay zekâ
modelleri için donanım farkındalığına sahip, platform bağımsız,
otomatik kurulum, yerel kullanım ve performans değerlendirme
araç seti.

> [!WARNING]
> **Erken Erişim — v0.1.0-alpha**
>
> Proje aktif geliştirme aşamasındadır. Farklı donanım ve işletim
> sistemi konfigürasyonlarında fiziksel cihaz doğrulama çalışmaları
> devam etmektedir. Hata bildirimleri ve topluluk katkıları
> memnuniyetle karşılanmaktadır.

> [!NOTE]
> Bu proje bağımsız bir açık kaynak topluluk çalışmasıdır.
> TÜBİTAK veya BİLGEM'in resmî bir ürünü değildir ve bu kurumlar
> tarafından desteklendiği veya onaylandığı iddiasında bulunmaz.
> Araç setinin kaynak kodu Apache 2.0 lisansına, model ağırlıkları
> ise kendi model lisanslarına tabidir.

---

## Başlangıç

Depoyu [GitHub’dan](https://github.com/semanurbilada/bilge-turkish-ai-toolkit) klonlayın veya ZIP olarak indirip çıkarın. Terminali depo klasöründe açın.

| Sistem | Kurulum |
| --- | --- |
| macOS 14+ Apple Silicon veya Intel | `bash install.sh` |
| Windows 10 veya 11 x64 | `powershell -NoProfile -File .\install.ps1` |

Kurucu Python 3.10–3.14 ile izole bir ortam oluşturur ve bir kullanım amacı sorar. Modeli, tahmini indirme miktarını ve disk ihtiyacını gösterir. Kurulum ve varsa ilave uygulama kurulumu için onay ister. Intel Mac’te Ollama CPU ile çalışır. İsteğe bağlı Python model ortamları Apple Silicon ve Windows x64 içindir. [Kurulum ve çevrimdışı hazırlık kılavuzu](docs/kurulum.md) · [Ollama platform gereksinimleri](https://docs.ollama.com/macos)

İlk olarak yalnızca araç takımını kurmak için komuta `--bootstrap-only` ekleyin. Komutlar macOS’ta `.venv/bin/bilge`, Windows’ta `.\.venv\Scripts\bilge.exe` yolundadır. Aşağıdaki örneklerde `bilge` yerine bu yolu kullanabilir veya sanal ortamı etkinleştirebilirsiniz.

Etkileşimli kurulumda seçtiğiniz amaç için uygun model yoksa başka bir amaç deneyebilir veya araç takımını modelsiz bırakabilirsiniz. Disk ve RAM gereksinimleri yalnızca seçtiğiniz amaca uygun model adayları için hesaplanır.

```bash
bilge doctor
bilge models
bilge recommend --purpose embedding --context 1024
bilge setup --auto --dry-run
bilge setup --model 9b-base --purpose metin --dry-run
```

8 ve 16 GB ofis bilgisayarlarında boş RAM’e göre Bilge-embedding-1B veya lisansa uygun, küçük bir GGUF dosyası değerlendirilebilir. 9B ve 27B resmî BF16 ağırlıkları daha yüksek kaynak ister. Sohbet için erişilebilir bir Bilge komut modeli doğrulanmadı. [Doğrulanan model ve lisans bilgileri](docs/modeller.md)

## Yerel ya da kurum içi dosya

Önceden uygun şekilde edinilmiş tek dosyalı bir GGUF için Ollama’yı hazır bulundurun. Örnek dosya adını gerçek yol ve model anahtarıyla değiştirin.

```bash
bilge setup --local --file "model.gguf" --model 9b-base --context 1024 --dry-run
bilge setup --local --file "model.gguf" --model 9b-base --context 1024 --ui chatbox
bilge run "Türkiye’nin başkenti" --model 9b-base
bilge benchmark --model 9b-base
bilge report
```

Ağ sürücüsü veya NAS için kuruluşunuz erişim koşullarını doğruladıktan sonra `--local` yerine `--corporate` seçeneğini kullanın. Sağlayıcı SHA-256 veriyorsa `--sha256 ÖZET` ekleyin. İki yöntem de Hugging Face hesabı gerektirmeden çalışır. Ollama bir yerel model kopyası oluşturabilir. Chatbox ve LM Studio isteğe bağlıdır. [Paylaşım, disk ve bağlantı adımları](docs/kurulum.md)

## Geliştirme ve lisans

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

Kaynak kodu [Apache 2.0](LICENSE) kapsamındadır. Ağırlıklar kendi model koşullarına tabidir. Telemetri kapalıdır ve Ollama istemcisi yalnızca yerel adrese bağlanır. [Model koşulları](docs/modeller.md) · [Performans ölçümü](docs/olcum.md) · [Sürüm notları](CHANGELOG.md)

## Yapay zekâ desteği

Projenin CLI, kurulum betikleri, testleri ve dokümantasyonu geliştirilirken OpenAI Codex’ten destek alınmıştır. Projenin bakımını `@semanurbilada` yürütür.
