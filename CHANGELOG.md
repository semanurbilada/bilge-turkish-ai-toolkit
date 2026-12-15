# Değişiklik günlüğü

## 15 Aralık 2026 · Colab doğrulaması

- Bilge-embedding-1B notebooku artık Git LFS üzerinden indirilen `tokenizer.json` dosyasının içerik SHA-256 özetini denetliyor.
- [Tesla T4 üzerinde FP16 ölçümleri](docs/sonuclar/colab-t4/README.md) yayımlandı. Rapor Türkçe STS-B testindeki 1.379 çifti, 12 soruluk arama testini ve beş tekrarlı hız ölçümlerini kapsıyor.

## 13 Aralık 2026 · Alfa güncellemesi

- Windows 10/11 sürüm ve x64 mimari denetimi düzeltildi. Kurucular UTF-8, PATH dışı Python konumları ve etkinleştirmesiz komutlar için güncellendi.
- Ollama için anonim 9B metin ve 1B embedding türevleri eklendi. Kurulum sabit revizyon, gerçek dosya boyutu, SHA-256, GGUF başlığı, Ollama aktarımı ve çalışma testini denetliyor. Resmî modeller için hesap ve özel kod onayları korundu.
- Kaynak planı KV önbelleği, CPU FP32, GPU BF16, birleşik bellek, kısmi GPU aktarımı, önbellek ve farklı diskleri hesaba katıyor.
- Ölçüm profili 2 gerçek token sayılarını, cihazı, soğuk ve sıcak istekleri, ısınma turlarını, özet istatistikleri ve başarısız denemeleri kaydediyor.
- [Linux CPU sonuçları](docs/sonuclar/README.md) ve [hesapsız dağıtım incelemesi](docs/kaynaklar.md) yayımlandı. 33 hızlı test geçti. Windows, macOS ve masaüstü arayüzlerinde gerçek model testleri bekleniyor.

## 0.1.0 sürüm adayı

- Türkçe CLI, macOS ve Windows başlatıcıları ve donanım envanteri.
- Doğrulanmış model kataloğu, kaynak bütçesi, kullanım amacına göre öneriler ve kurulum önizlemesi.
- Sabit Hugging Face revizyonu, yerel ve kurum içi dosya kurulumu, Ollama ve isteğe bağlı Python arka uçları.
- Chatbox AI ve LM Studio bağlantı adımları, Türkçe benchmark girdileri, CSV ve JSON raporları.
- Platform CI ve otomatik akış testleri. Sürüm kabulü için lisanslı Bilge ağırlığıyla gerçek inference testi gerekir.

İleri NLP değerlendirmeleri, dayanıklılık, açıklanabilirlik ve gösterge paneli sonraki sürümlere bırakıldı.
