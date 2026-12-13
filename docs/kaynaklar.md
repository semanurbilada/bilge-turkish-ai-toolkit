# Hesapsız model kaynaklarının denetimi

**[Bilge ile geliştirilmiştir](https://bilge.gov.tr/license)** · 13 Aralık 2026

[TÜBİTAK kataloğunda](https://www.bilge.gov.tr/acik-modellerimiz/) duyurulan modellerden üçünün [BİLGEM hesabında](https://huggingface.co/BILGEM-AI) ağırlık deposu var. Üçü de erişim onayı istiyor. **Bilge-1B-base** için yayımlanmış resmî ağırlık doğrulanamadı. **Bilge-embedding-1B** metni vektöre dönüştürür.

Aşağıdaki bağlantılar bağımsız dağıtıcıların incelenen revizyonlarına gider. Belirtilen dosyaların başlıklarını Hugging Face'e token göndermeden okuduk (HTTP 206). GGUF v3 mimarisini, nicemlemeyi ve toplam bayt sayısını kontrol ettik. Dağıtıcının SHA-256 yayımladığı yerlerde bu değeri Hub dosya kaydıyla karşılaştırdık. Başlık kontrolü tek başına dosyanın tamamının bütünlüğünü, özgün ağırlıklarla eşdeğerliğini veya cihazınızda çalışacağını göstermez. Kurulabilir seçenekleri `bilge models` ile kontrol edin.

## Metin tamamlama

Üç aday da [Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base/tree/80a1afcddd45b33cebad7924d3233316d33dde88) kaynaklı Qwen3 temel modelleri. Üçünün de `LICENSE`, `NOTICE` ve `TRADEMARK.md` dosyalarının Git nesne kimlikleri bu resmî revizyonla eşleşti. Her dağıtıcı kendi adını öne alıyor, atıf yapıyor ve dönüşümünü açıklıyor.

| Dağıtım ve revizyon | Başlığı kontrol edilen sürümler | Kaynak ve değişiklikler |
| --- | --- | --- |
| [Kaiwen · 9049911](https://huggingface.co/kaiwen-technologies/Kaiwen-Bilge-9B-base-GGUF/tree/90499117cd385a76c4d8c6a1e3a1369bb4e1e3a6) | Q3_K_S, Q3_K_M, Q4_K_M, Q5_K_M, Q6_K, Q8_0 | [Değişiklik bildirimi](https://huggingface.co/kaiwen-technologies/Kaiwen-Bilge-9B-base-GGUF/blob/90499117cd385a76c4d8c6a1e3a1369bb4e1e3a6/MODIFICATIONS.md) ve model kartı, yukarıdaki resmî revizyonu ve BF16 dönüşümünü belirtiyor. [SHA-256 listesi](https://huggingface.co/kaiwen-technologies/Kaiwen-Bilge-9B-base-GGUF/blob/90499117cd385a76c4d8c6a1e3a1369bb4e1e3a6/SHA256SUMS) |
| [Orkhon · 1d401ad](https://huggingface.co/OrkhonAI/Orkhon-Bilge-9B-base-GGUF/tree/1d401ad369f8e29086590246c175fc41a1d8557f) | Q4_K_M, Q8_0 | [Model kartı](https://huggingface.co/OrkhonAI/Orkhon-Bilge-9B-base-GGUF/blob/1d401ad369f8e29086590246c175fc41a1d8557f/README.md) aynı resmî revizyondan dönüşümü ve özgün metin bölme kuralını belgeliyor. [SHA-256 listesi](https://huggingface.co/OrkhonAI/Orkhon-Bilge-9B-base-GGUF/blob/1d401ad369f8e29086590246c175fc41a1d8557f/SHA256SUMS) |
| [AKYWorks · 8ebf78f](https://huggingface.co/AKYWorks/AKYWorks-Bilge-9B-Base-GGUF/tree/8ebf78f5033c1a563fe2bb769931ec675eda01b7) | Q4_K_M | [Model kartı](https://huggingface.co/AKYWorks/AKYWorks-Bilge-9B-Base-GGUF/blob/8ebf78f5033c1a563fe2bb769931ec675eda01b7/README.md) kaynak depoyu, SHA-256'yı, `llama-bpe` eşlemesini ve eklenen sohbet şablonunu belirtiyor. Dönüştürülen resmî ağırlığın tam revizyonu belirtilmemiş. |

Kaiwen ve Orkhon dosyalarındaki `tokenizer.ggml.pre=bilge` kuralı [llama.cpp'ye 11 Aralık'ta eklendi](https://github.com/ggml-org/llama.cpp/pull/34408). Ollama ve LM Studio'nun kullandığınız sürümünde de bu özellik gerekir. `unknown pre-tokenizer type: 'bilge'` hatasında motoru güncelleyin. Dosya etiketini elle değiştirmek token sayılarını ve çıktıyı etkiler. `llama-bpe`, `Ankara'da` gibi kesme işaretli sözcükleri farklı bölebilir. Sohbet şablonu eklemek modele komut takibi eğitimi kazandırmaz.

## İndirme kataloğuna giren dosyalar

Varsayılan 9B dosyası AKYWorks Q4_K_M. Daha az bellek için [risorc stock · 751efc0](https://huggingface.co/risorc/risorc-Bilge-9B-GGUF-stock/tree/751efc0fa8949e2f5178e8644cfe67422c0b5868) Q3_K_M ve Q3_K_S sırasıyla değerlendirilir. Aynı dağıtıcının Q5_K_M, Q6_K ve Q8_0 seçenekleri elle seçilebilir. risorc, dönüşümünü ve değişen bölümleme kuralını [model kartında](https://huggingface.co/risorc/risorc-Bilge-9B-GGUF-stock/blob/751efc0fa8949e2f5178e8644cfe67422c0b5868/README.md) açıklıyor. Üç lisans ve marka belgesi resmî kaynakla eşleşti.

AKYWorks ve risorc için dağıtıcının tam Git revizyonu, dosya adı, bayt sayısı ve Hub SHA-256 değeri [katalogda](../src/bilge_toolkit/models.json) sabittir. İkisi de özgün BİLGEM deposunu bildiriyor. Dönüştürdükleri ilk ağırlığın tam Git revizyonunu belirtmiyorlar. Bu nedenle kaynak kontrolünü dosya içeriğiyle de yaptık.

- 9B dosyalarında Qwen3 mimarisi, 399 tensör, sözlük, birleştirme ve token türü tabloları Kaiwen'in kaynak revizyonu belirtilmiş örneğiyle uyuştu. Nicemlenmemiş normalizasyon ağırlıklarını bayt düzeyinde karşılaştırdık. AKYWorks'te 145 tensörün tamamı, risorc'ta her dosyadan örneklenen dört tensör eşleşti. Bu kontrol, özgün dönüşüm işleminin bire bir yeniden üretildiğini kanıtlamaz.
- [Linux CPU denemesinde](sonuclar/README.md) AKYWorks Q4_K_M ve risorc Q3_K_S ile gerçek metin üretildi. Q3_K_M, Q5_K_M, Q6_K ve Q8_0 için anonim erişim, dosya kayıtları ve başlıklar kontrol edildi. Bu dört sürüm için henüz çalışma ölçümü yok. Her indirmede tam dosya özeti, boyut, mimari, bölümleme kuralı ve nicemleme sınanır. Çalıştırma testi geçmeden kurulum kaydedilmez.
- Kaiwen Q4_K_M, Ollama 0.40.22 ile kodlayıcı hatası verdi. Aynı kuralı gerektiren Orkhon ve Kaiwen sürümleri otomatik indirmeye dahil edilmedi. Daha yeni ve uyumlu bir motorla izinli dosyalar yerel olarak denenebilir.

## Embedding ve çeviri

- [BTX24 Q4_0](https://huggingface.co/BTX24/BTX24-Bilge-Embedding-1B-INT4-G128-GGUF/tree/46e43a05f852e886457376145f663225c560d4af) 719.123.936 bayt. Kaynak olarak [resmî embedding revizyonunu](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B/tree/fe3d333f21dca7dc28d62bffc9d9a8660f2efd16) gösteriyor. Motorun `llama-embed` mimarisini ve `bilge` kuralını desteklemesi gerekiyor.
- [risorc Q4_K_M](https://huggingface.co/risorc/risorc-Bilge-embedding-1B-GGUF-stock/tree/ff258ec2554a69f86fba9317958f9a91bff3db0e) ve [rabitrabi uyumlu Q8_0](https://huggingface.co/rabitrabi/rabitrabi-Bilge-embedding-1B-GGUF/tree/1151332151281167dee229c3ee97a0806974dfad) `llama-bpe` kullanıyor. Kartlarda özgün ağırlığın tam revizyonu yok. Üç embedding adayında da çift yönlü dikkat, ortalama havuzlama ve 2048 boyut kaydı var. Üçünün lisans, atıf ve marka dosyaları resmî embedding deposuyla eşleşti.
- [Orkhon çeviri](https://huggingface.co/OrkhonAI/Orkhon-Bilge-gemma3-27b-translate-GGUF/tree/ecc5d5e6c2405e0bbda95e341365155e53d9608e) [resmî e9e6fcf sürümünden](https://huggingface.co/BILGEM-AI/Bilge-gemma3-27b-translate/tree/e9e6fcf101e386ae7d7c8f7b82dffa9afcb0a103) yalnızca metin için dönüştürülmüş. Gemma 3 dosyaları Q4_K_M için 15,42 GiB, Q8_0 için 26,74 GiB. Dağıtıcı llama.cpp üzerinde test bildirmiş. `NOTICE` dönüşümü açıklıyor. [Gemma koşulları](https://ai.google.dev/gemma/terms), [yasaklı kullanım politikası](https://ai.google.dev/gemma/prohibited_use_policy) ve [Bilge ek koşulları](https://www.bilge.gov.tr/license/) geçerli.

Hesapsız embedding için risorc Q4_K_M seçildi. [Dağıtım kartı](https://huggingface.co/risorc/risorc-Bilge-embedding-1B-GGUF-stock/blob/ff258ec2554a69f86fba9317958f9a91bff3db0e/README.md) dönüşümü ve bölümleme farkını açıklıyor. Dosya SHA-256 denetiminden geçti ve Ollama 0.40.22 ile üç metin için 2048 boyutlu vektörler üretti. Bu yol Python model kodu indirmez. Çeviri adayında Ollama ile gerçek üretim ve doğru dil yönü sınanamadığı için hesapsız otomatik çeviri henüz sunulmuyor.

## Kullanım ve paylaşım

Araç takımının Apache 2.0 lisansı kodu kapsar. 9B ve embedding modellerinin [Bilge Community License 1.0 metninde](https://huggingface.co/kaiwen-technologies/Kaiwen-Bilge-9B-base-GGUF/blob/90499117cd385a76c4d8c6a1e3a1369bb4e1e3a6/LICENSE) kullanım ve dağıtım koşullarını inceleyin. Hesapsız erişimde de [kabul edilebilir kullanım, marka, atıf](https://www.bilge.gov.tr/license/) ve [kullanıcı bilgilendirme koşulları](https://www.bilge.gov.tr/kullanici-bilgilendirme-ve-sorumluluk-metni/) geçerlidir. Yeniden dağıtımda lisans ve bildirimleri dosyayla birlikte sağlayın, değişiklikleri belirtin ve resmî onay izlenimi vermeyin. Kurum içinde paylaşmadan önce [ilgili modelin koşullarını](modeller.md) ve alıcıların yetkilerini doğrulayın.
