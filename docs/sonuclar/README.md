# Bilge ölçüm arşivi

[Bilge ile geliştirilmiştir](https://bilge.gov.tr/license/)

| Ortam | Tarih | Kapsam |
| --- | --- | --- |
| [Google Colab · Tesla T4](colab-t4/README.md) | 14 Aralık 2026 | Resmî embedding 1B, FP16. Türkçe STS-B, belge arama, hız ve bellek |
| [Windows · RTX 3060](windows-rtx3060/) | 13–14 Aralık 2026 | 9B ve embedding 1B için GGUF, embedding 1B için BF16 |
| [Linux · CPU](#linux-cpu) | 13 Aralık 2026 | 9B ve embedding 1B topluluk sürümleriyle Ollama |

Model sürümü, girdi uzunluğu, grup boyutu ve ölçüm yöntemi ortamlar arasında değişiyor. Hızları doğrudan karşılaştırmak için aynı testi aynı ayarlarla tekrarlayın.

## Linux CPU

Tek bir Linux x86_64 geliştirme ortamında CPU ile çalıştırıldı. Intel Xeon Platinum 8370C, 2 mantıksal işlemci, 7,76 GiB RAM, Python 3.14.2 ve Ollama 0.40.22 kullanıldı. GPU yoktu. İlk iki raporda işlemci adı yerine mimari kaydedildi. Sonraki ölçümde Linux işlemci adı tespiti düzeltildi.

### Metin tamamlama

Her model için profil 2, 512 token bağlam, 48 çıktı tokenı, 2 tur ve 0 ısınma turu kullanıldı. İlk kısa istek soğuk, diğer üç istek sıcak. Hızlar sunucunun bildirdiği üretim süresine göre hesaplandı.

| Bağımsız 9B türevi | İlk yükleme | İlk token, soğuk | Sıcak kısa, 1 örnek | Sıcak orta, 2 örneğin medyanı | Örneklenen en yüksek RSS | Ham rapor |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| AKYWorks Q4_K_M | 61,18 sn | 65,94 sn | 0,84 token/sn | 1,15 token/sn | 5,20 GiB | [JSON](9b-base-q4_k_m.json) · [CSV](9b-base-q4_k_m.csv) |
| risorc Q3_K_S | 4,21 sn | 6,07 sn | 1,72 token/sn | 1,73 token/sn | 4,02 GiB | [JSON](9b-base-q3_k_s.json) · [CSV](9b-base-q3_k_s.csv) |

İki model de 4 ve 41 tokenlık girdileri işledi. Önbellekteki token sayısı isteğe göre değişti. İlk istek öncesi model Ollama’dan boşaltıldı. İşletim sisteminin dosya önbelleği temizlenmedi. Başlangıçtaki boş RAM ölçümü boşaltma öncesine aittir. Bellek baskısı, farklı dağıtıcılar, işlem yükü ve az sayıdaki örnek nedeniyle hız farkını yalnızca nicemlemeye bağlamayın.

- Kaiwen Q4_K_M indirildi ve SHA-256 doğrulandı. Ollama içe aktardı ancak `bilge` bölümleme kuralını tanımadığı için metin üretmedi. Bu denemeden hız sonucu çıkarılmadı.
- AKYWorks Q4_K_M modelinde ilk yükleme işlemi sonlandı. Önceden içe aktarılan dosya, belleğe eşleme ve 64 tokenlık işleme grubu ile metin üretti. SHA-256 eşleşmesi ve gerçek çalışma testi sonrası geçici kayıt üzerinden `bilge benchmark` çalıştırıldı. Bu cihazın boş RAM’i otomatik Q4 öneri eşiğinin altındaydı.
- Q3_K_S, `bilge setup --auto --quantization Q3_K_S --context 512` ile yeni veri klasörüne indirildi. Bütünlük denetimi, içe aktarma, metin üretimi, kayıt, `bilge run` ve `bilge benchmark` başarılı oldu.

### Embedding

[risorc Q4_K_M JSON](embedding-1b-q4_k_m.json) · [CSV](embedding-1b-q4_k_m.csv)

`bilge setup --auto --purpose embedding --context 512` ile temiz bir araç takımı veri dizininde hesapsız indirme, bütünlük kontrolü, mevcut Ollama aktarımının doğrulanması ve çalışma testi tamamlandı. İlk içe aktarma ayrıca sınandı. Üç metinlik grupta her vektör 2048 boyutluydu. Üç turun ilkinde model 1,345 saniyede yüklendi. İki sıcak turun medyanı 3,63 metin/sn, örneklenen en yüksek RSS 1,31 GiB oldu. Kosinüs benzerlikleri benzer cümlelerde 0,923 ve farklı cümlelerde 0,230 çıktı. Bunlar yalnızca bu üç metnin sonuçlarıdır.

Her iki model için [kaynak denetimini](../kaynaklar.md), [ölçüm yöntemini](../olcum.md) ve [cihazda tekrar etme adımlarını](../kurulum.md) inceleyin.
