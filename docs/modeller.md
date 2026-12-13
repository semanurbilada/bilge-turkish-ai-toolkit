# Model kayıtları ve lisanslar

Doğrulama 13 Aralık 2026 tarihinde TÜBİTAK model sayfası, Hugging Face kuruluş listesi ve model kartları üzerinden yapıldı. TÜBİTAK sayfasındaki duyuru ve ağırlık erişim durumları farklı zamanlarda güncellenebilir. Kurulum için modelin kendi ağırlık deposu ve erişim ekranı esas alınır. [TÜBİTAK açık model kataloğu](https://bilge.gov.tr/acik-modellerimiz/) · [BİLGEM Hugging Face koleksiyonu](https://huggingface.co/collections/BILGEM-AI/bilge)

| Model | Parametre ve mimari | Tür ve kullanım | Resmî ağırlık, erişim ve motor | BF16 asgari / önerilen GPU VRAM |
| --- | --- | --- | --- | --- |
| Bilge-1B-base | ~1 milyar, Llama | Temel model, ham metin ve araştırma | Ağırlık deposu doğrulanmadı. Kurulabilir seçenekler arasında yer almaz. | 4 / 8 GB |
| Bilge-embedding-1B | ~1,3 milyar, Llama tabanlı çift yönlü kodlayıcı | Embedding, anlamsal arama ve kümeleme | [Resmî HF deposu](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B), erişim onaylı BF16 Safetensors. Model kartı Sentence Transformers ve Transformers kullanır. | 4 / 8 GB |
| Bilge-9B-base | ~9 milyar, Qwen3 tabanlı Transformer | Temel model, metin tamamlama ve araştırma | [Resmî HF deposu](https://huggingface.co/BILGEM-AI/Bilge-9B-base), erişim onaylı BF16 Safetensors. Model kartı Transformers 5+ ile ham metin tamamlama gösterir. | 24 / 48 GB |
| Bilge-gemma3-27B-translate | ~27 milyar, Gemma 3 | İngilizce–Türkçe ve Türkçe–İngilizce çeviri | [Resmî HF deposu](https://huggingface.co/BILGEM-AI/Bilge-gemma3-27b-translate), erişim onaylı BF16 Safetensors. Model kartı Transformers gösterir. | 80 / 96+ GB |
| Bilge-gemma3-27B-it | ~27 milyar, Gemma 3 | Komut takibi ve sohbet | Ağırlık deposu doğrulanmadı. Kurulabilir seçenekler arasında yer almaz. | 80 / 96+ GB |

GPU VRAM sütunu üreticinin BF16 değerleridir. CPU, Apple birleşik bellek ve GGUF için CLI, ağırlık ve bağlama göre ayrı tahmin yapar. Üç resmî ağırlık deposunda Safetensors BF16 doğrulandı. [Topluluk kataloğunda](kaynaklar.md) Ollama için hesapsız 9B metin ve 1B embedding GGUF türevleri bulunuyor. Resmî BF16 modelleri açıkça seçmek için `--model` kullanın. Topluluk sürümünü seçmek için `--auto` veya `--model` ile birlikte `--quantization` kullanın. Yerel GGUF kullanıcı kaynağı olarak gösterilir. Dosya başlığı biçim ve mimariyi, beklenen SHA-256 ise dosya bütünlüğünü doğrular. Dosyanın kökeni dağıtımcı belgeleriyle doğrulanır.

## Bellek ve disk tahminleri

9B için varsayılan 2048 token bağlamda KV önbelleği yaklaşık 0,28 GiB'dir. Dosyadaki 36 katman, 8 KV başı, başına 128 boyut ve iki baytlık anahtar ve değerler üzerinden token başına 144 KiB hesaplanır. GGUF bütçesi bu değere dosya boyutunu ve 1 GiB çalışma payını ekler. NVIDIA kartında tam yükleme veya bellek elveriyorsa kısmi aktarım tahmin edilir. Gerçek dağılımı Ollama belirler. Apple Silicon'da aynı bellek CPU ve GPU için bir kez sayılır.

| Model | İndirme | İlk kurulumda disk | CPU veya birleşik bellek |
| --- | ---: | ---: | ---: |
| 9B Q4_K_M | 5,15 GiB | 11,30 GiB | 6,43 GiB |
| 9B Q3_K_S | 3,84 GiB | 8,67 GiB | 5,12 GiB |
| Embedding 1B Q4_K_M | 0,77 GiB | 2,55 GiB | 1,92 GiB |

Bunlar planlama tahminleridir. Disk hesabı indirmeyi, Ollama kopyasını ve 1 GiB payı içerir. Python ortamı, uygulama kurulumu ve LM Studio kopyası ek yer gerektirebilir. Önbellekteki aynı boyutlu dosya yeniden indirme hesabından çıkarılır ve çalıştırmadan önce özeti tekrar denetlenir. 8 GiB toplam RAM tek başına yeterlilik göstermez.

Resmî 9B için görülen yaklaşık 37,08 GiB, CPU üzerinde FP32 yükleme tahminidir. BF16 GPU hesabında üreticinin alt sınırı ve bağlama göre bellek bütçesinin büyük olanı kullanılır. NVIDIA sürücüsü bulunması, PyTorch'un CUDA ve BF16 desteğini kanıtlamaz. RTX 3060 için ilk denemede 9B GGUF önerilir.

## Lisans, nicemleme ve kurum içi kullanım

- 1B-base, 9B-base ve embedding ağırlıkları, Apache 2.0 taban hükümleri ve ek şartlardan oluşan **Bilge Community License 1.0** kapsamındadır. Lisans, koşullara bağlı kullanım, değişiklik ve dağıtım hakları düzenler. Dağıtılan nicemlenmiş sürüm için türev model adlandırmasını, atıf bildirimini, geçerli lisans belgelerini ve değişiklik bildirimlerini uygulayın. Üçüncü taraf bir dönüştürmenin lisans uyumunu dosya uzantısından çıkaramazsınız. [Bilge lisans metni](https://bilge.gov.tr/license/)
- 27B modelleri için Gemma Kullanım Koşulları, Gemma Yasaklı Kullanım Politikası ve Bilge Ek Koşulları birlikte uygulanır. Ek koşullar nicemlemeyi açıkça türev model kapsamında sayar. Paylaşımda alıcılara ilgili lisansları, kullanım kısıtlamalarını ve dağıtım biçimine göre gerekli NOTICE bildirimini sağlayın. [Gemma koşulları](https://ai.google.dev/gemma/terms) · [Gemma kullanım politikası](https://ai.google.dev/gemma/prohibited_use_policy) · [Bilge ek koşulları](https://bilge.gov.tr/license/)
- Kurum içi NAS veya ortak klasörde, erişecek kullanıcıların model koşullarına ve kuruluş politikasına tabi olduğunu doğrulayın. Bağlı şirket, yüklenici veya üçüncü kişiyle paylaşım ayrı dağıtım yükümlülükleri doğurabilir. Koşulların somut kullanımı kapsadığı belirsizse hak sahibinden yazılı doğrulama alın. Toolkit, ekiplerin izinli bir dosya yolundan yerel okuma yapmasını sağlar. Dağıtım için ağırlık sunucusu veya kişisel token paylaşımı içermez. [TÜBİTAK model kullanım şartları](https://bilge.gov.tr/kullanici-bilgilendirme-ve-sorumluluk-metni/)
- Kamuya açık kullanımlarda atfı ve bağımsız proje kimliğini görünür tutun. Model adları burada modelin kökenini belirtmek için kullanılır. [Bilge marka politikası ve atıf](https://bilge.gov.tr/license/)
