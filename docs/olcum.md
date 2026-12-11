# Performans ölçümü

`bilge benchmark --model KURULUM_ADI --repetitions 3` sabit Türkçe girdileri çalıştırır ve CSV ile JSON dosyalarını kullanıcı veri dizinine yazar. Başka dizin seçmek için `--out results` ekleyin. `bilge report` varsayılan dizindeki en yeni raporu, `bilge report DOSYA.json` ise belirtilen raporu özetler.

İlk Ollama girdisinden önce model bellekten bırakılır. İlk ve sonraki isteklerdeki yükleme süreleri ayrı satırlardadır. İlk token süresi, istemcinin isteği başlatmasından ilk akış içeriğini almasına kadar geçen süredir. Ollama girdi işleme, yükleme ve üretim sürelerini API’den bildirir. Transformers için model yükleme ve ilk token ayrı ölçülür. Arka uç girdi işleme süresini ayrı ölçmüyorsa bu alan boş kalır. Çeviri benchmark’ı sabit Türkçe girdileri İngilizceye çevirir.

RAM, ilgili süreçlerin RSS değerlerinin 250 ms hedef aralıkla örneklenen en yüksek toplamıdır. Paylaşımlı sayfalar birden fazla süreçte görünebilir. NVIDIA sürücüsü işlem başına değer sunuyorsa örneklenen en yüksek VRAM de kaydedilir. Ollama’nın model için ayırdığını bildirdiği VRAM, ayrı bir ölçümdür. Apple birleşik belleğinde ayrı VRAM alanı boş kalır. Ölçülemeyen alanlar JSON’da `null`, CSV’de boş ve CLI özetinde “ölçülemedi” olarak görünür.

Embedding ölçümü, süreyi, saniye başına metin sayısını, vektör boyutunu ve benzer/farklı metin çiftlerindeki kosinüs değerlerini içerir. Raporlara kullanıcı istemi, token veya model dosyası eklenmez.
