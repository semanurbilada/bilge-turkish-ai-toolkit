# Yerel performans ölçümü

`bilge benchmark` sabit Türkçe girdilerle modelin yanıt ürettiğini ve bu cihazdaki çıkarım hızını sınar. Bu kısa çalışma testi, dil kalitesini kapsamlı biçimde değerlendirmez ve MLPerf sertifikası sağlamaz.

## Çalıştırma

Yalnız bir model kuruluysa `--model` seçeneğini atlayabilirsiniz. Birden fazla kurulumda `bilge models` çıktısındaki tam kurulum adını kullanın. Ollama üzerinden GGUF embedding ölçümü Python model kodu çalıştırmaz. Resmî embedding modelini Sentence Transformers üzerinden ölçmek için sabit revizyondaki özel Python kodunu inceleyin. Güveniyorsanız komuta `--trust-model-code` ekleyin.

```text
bilge benchmark --model KURULUM_ADI --repetitions 3
bilge report
bilge benchmark --model KURULUM_ADI --warmup 1 --repetitions 5 --out results
bilge report results/ÖLÇÜM_DOSYASI.json
```

Varsayılan çıktı yeri kullanıcı veri dizinindeki `results` klasörüdür. `bilge report` dosya adı verilmezse buradaki en son JSON raporunu açar. `--out` kullandıysanız komutun yazdırdığı JSON yolunu verin.

- Profil 2, üretim için her turda önce kısa, sonra orta uzunlukta bir girdi kullanır. Çeviri yönü Türkçeden İngilizceye doğrudur. Her istekte çıktı sınırı en çok 48 token ve bağlamın en fazla dörtte biridir.
- Varsayılan `--warmup 0` ile ilk istek **soğuk**, sonraki istekler **sıcak** etiketlenir. Ollama’ya önce modeli bellekten bırakma isteği gönderilir. Python arka uçları modeli bir kez yükler. İşletim sisteminin dosya önbelleği temizlenmez. Soğuk etiketinin kapsamı bu oturumun ilk isteğidir.
- `--warmup 1` önce bir tam turu istatistikler dışında çalıştırır. Sonraki tüm ölçümler sıcak olarak kaydedilir. `--repetitions` ölçülen tur sayısıdır. İlk yükleme süresi ısınma kullanıldığında da JSON’daki `ilk_yükleme_s` alanında bulunur.
- Karşılaştırma için aynı cihazda aynı profil sürümünü, bağlamı, arka ucu, ısınma ve tekrar sayılarını kullanın. Arka plandaki uygulamalar, önbellek ve güç ayarları sonucu etkiler.

## Metrikler

| Ölçüm | Ollama | Transformers |
| --- | --- | --- |
| Girdi ve çıktı token sayıları | Sunucunun `prompt_eval_count` ve `eval_count` değerleri. Varsa `prompt_eval_cached_count` ayrıca `önbellekteki_token` alanında tutulur. | Modele gönderilen token kimliklerinin sayısı ve akışa gelen yeni token sayısı. Özel tokenlar sayılabilir. |
| İlk token süresi (TTFT) | İsteğin başından ilk boş olmayan yanıt veya düşünme parçasına kadar. İlk isteğin yükleme süresini de içerebilir. | Girdi hazırlığının başından ilk üretilen tokenın akış nesnesine ulaşmasına kadar. Model önceden yüklenir. |
| Üretim hızı | `eval_count / eval_duration` (saniyeye çevrilerek) | İlk ve son yeni token arasındaki süreye bölünmüş `çıktı_token - 1`. Tek tokenda hesaplanamaz. |
| Girdi işleme | `prompt_eval_duration` | Modelin ilk geçişi ayrı ölçülemez. `girdi_hazırlama_s` şablon, tokenleştirme ve cihaza aktarımı kapsar. |
| Toplam çalıştırma | Sunucunun `total_duration` değeri | `model.generate` çağrısının süresi |
| İstemci toplamı | İstekten akışın sonuna kadar | Girdi hazırlığından akış ve üretim iş parçacığının sonuna kadar |

Süreler saniyedir. [Ollama üretim API’si](https://docs.ollama.com/api/generate) ve [Transformers akış arayüzü](https://huggingface.co/docs/transformers/main/en/internal/generation_utils#transformers.TextIteratorStreamer) farklı noktalarda ölçüm verir. İki arka ucun TTFT ve token/s değerlerini doğrudan karşılaştırmayın. Ollama’da metin üretimi için sıcaklık 0, tohum 42 ve `num_batch=64` seçilir. Hem metin hem embedding için belleğe eşleme (`use_mmap`) istenir. Transformers örnekleme yapmaz, ayrıca tohum atanmaz. Parti boyutu aynı çağrıda işlenen metin sayısını belirtir.

## Embedding

Her turda üç metin birlikte kodlanır. `metin_saniye` değeri üç metnin `embedding_s` süresine bölünmesiyle hesaplanır. Vektör boyutu, ilk iki metnin ve birinci ile üçüncü metinlerin kosinüs benzerlikleri kaydedilir. Normu sıfır olan vektörler için kosinüs hesaplanmaz.

- [Ollama embedding API’si](https://docs.ollama.com/api/embed) üç metni kırpmadan işler. `toplam_çalıştırma_s` sunucunun bildirdiği toplam süredir ve model yüklemesini içerir. `embedding_s` için yükleme süresi toplamdan çıkarılır. Bu sürelerden biri eksikse embedding süresi ve hızı boş kalır. İstemci süresi isteğin başlangıcından yanıtın okunmasına kadar ölçülür. Sunucunun bildirdiği girdi token sayısı üç metnin toplamıdır.
- Sentence Transformers modeli önceden yükler. `embedding_s` normalleştirme ve sonucun NumPy dizisine dönüştürülmesi dahil kodlama süresidir.

## Raporu okuma

JSON, her aşama ve girdi profili için geçerli ölçüm sayısını, medyanı, ortalamayı ve gözlenen grubun standart sapmasını içerir. Tek örneğin standart sapması sıfırdır ve tekrarlanabilirlik göstermez. UTF-8 BOM’lu CSV, ayrı ölçüm satırlarını ve koşullarını içerir. Modelin kaynağı, SHA-256 özeti, revizyonu, yazılım sürümleri, bağlam ve donanım kaydedilir. Rapor yalnızca sabit test metinlerini içerir. Kullanıcı istemleri ve üretilen metinler kaydedilmez.

İlk hatada ölçüm durur. Önceki başarılı satırlar korunur. Başarısız veya kaynak yetersizliği görülen deneme ve atlanan girdiler istatistiklerden çıkarılır. Kurulum kaydı bulunmadığında ölçüm başlamaz. Model yüklenemediğinde rapordaki genel duruma ve hata açıklamasına bakın.

RAM, ilgili süreçlerin RSS değerlerinin yaklaşık 250 ms aralıkla örneklenen en yüksek toplamıdır. Yükleme ve ısınma da örneklenir. Paylaşımlı sayfalar birden fazla süreçte görünebilir. Kısa tepe değerleri kaçabilir. NVIDIA sürücüsü işlem başına değer sunuyorsa örneklenen en yüksek VRAM de kaydedilir. Windows WDDM bu bilgiyi vermeyebilir. Apple birleşik belleğinde ayrı VRAM alanı boş kalır. Ölçülemeyen değerler JSON’da `null`, CSV’de boş görünür.

Python arka uçlarında cihaz, yüklenen modelden okunur. [Ollama’nın çalışma kaydı](https://docs.ollama.com/api/ps) bulunursa `gpu_oranı` model belleğinin GPU’ya ayrılan payını gösterir. GPU’nun hesaplama yükü bu değerden anlaşılamaz. Ollama’nın bildirdiği bellek ile süreçlerin örneklenen VRAM değerleri ayrı tutulur.

## Notebook ölçümleri

[Bağımsız notebooklar](../notebooks/README.md) kendi testlerini ve JSON/CSV biçimini kullanır. [Colab T4 raporunda](sonuclar/colab-t4/README.md) Türkçe STS-B korelasyonları, 12 belgede arama başarısı ve iki ayrı hız ölçümü bulunur. Notebookta grup boyutu en fazla 8, CLI'da 3 metindir. Bu yüzden iki rapordaki metin/sn değerlerini karşılaştırırken aynı girdiler ve grup boyutuyla tekrar ölçüm yapın.

## İleride

CLI için Türkçe bilgi ve anlama görevlerinde TurkishMMLU ve Cetvel, embedding için TR-TEB veya TR-MTEB, çeviride SacreBLEU değerlendirilebilir. Şu an CLI bu araçları kurmaz.
