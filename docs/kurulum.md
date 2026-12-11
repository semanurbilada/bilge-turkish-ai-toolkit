# Kurulum ve kullanım

## Çevrimiçi

1. `bilge doctor` ile donanımı, `bilge models` ile model erişim durumunu kontrol edin.
2. `bilge recommend --purpose embedding --context 1024` ile boş RAM, VRAM, bağlam ve disk açısından seçenekleri inceleyin.
3. [Model kartında](modeller.md) Hugging Face hesabınızla koşulları kabul edin. Kurucu mevcut Hugging Face kimlik doğrulamasını algılar. Gerekiyorsa sadece okuma yetkili token’ı etkileşimli gizli istemde girin veya resmi `hf auth login` aracını kullanın. Token’ı komut argümanına ya da paylaşılacak dosyaya koymayın.
4. Embedding modelinin özel Python kodunu çalıştırmadan önce sabit revizyonu indirin ve kodu inceleyin.

```bash
bilge setup --model embedding-1b --context 1024 --download-only
```

Komut dosya yolunu, sabit Git revizyonunu ve SHA-256 özetini gösterir. İncelediğiniz dosya kümesini yerel olarak aynı özetle kullanabilirsiniz. Başka erişim onaylı model eklenirse aynı akış resmî kayıt ve revizyona uygulanır.

### İsteğe bağlı Python ortamı

macOS Apple Silicon’da `BILGE_EXTRA=embedding bash install.sh --bootstrap-only` komutunu kullanın. Windows PowerShell’de önce `$env:BILGE_EXTRA = 'embedding'`, sonra `.\install.ps1 --bootstrap-only` çalıştırın. Komut yolları macOS’ta `.venv-embedding/bin/bilge`, Windows’ta `.\.venv-embedding\Scripts\bilge.exe` olur. Resmî 9B ve 27B Transformers ağırlıkları için aynı adımlarda `research` kullanın. CUDA için [donanım ve işletim sisteminize uygun PyTorch derlemesi](https://pytorch.org/get-started/locally/) gerekir.

```bash
bilge setup --local --file "incelenen-klasor" --model embedding-1b --context 1024 --trust-model-code --sha256 BEKLENEN_OZET
bilge run "Kütüphane hangi günler açık?" --model embedding-1b --trust-model-code
bilge benchmark --model embedding-1b --trust-model-code
```

Sabit uzak revizyonu doğrudan kullanmak için `--file` yerine `--revision 40_KARAKTERLI_REVIZYON` seçeneğini kullanın. `--trust-model-code` dosyadaki Python koduna çalışma izni verir. Kurulumdaki özet, sonraki çalıştırma ve benchmark öncesinde tekrar kontrol edilir. [Embedding model kartı ve özel kod gereksinimi](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B)

## Kurum içi veya tamamen çevrimdışı

1. İzinli GGUF veya doğrulanmış Safetensors klasörünü cihazda, NAS’ta veya ağ sürücüsünde hazır bulundurun. Beklenen SHA-256 ve model koşulları da ekipte erişilebilir olsun.
2. Ağsız bir başlangıç için Python, varsa Ollama ve gerekli uygulamaları önceden kurun. Python paketleri için aynı işletim sistemi, Python sürümü ve mimariye uygun wheel deposu hazırlanmışsa `BILGE_WHEELHOUSE` ile konumunu seçin. Depo, paket bağımlılıklarına ek olarak setuptools derleme bağımlılığını da içermelidir.
3. Komut satırında `--local --file YOL --model 9b-base` veya kurum paylaşımı için `--corporate --file YOL --model 9b-base` kullanın. Windows ağ yolunu tırnak içine alın, örneğin `"\\sunucu\modeller\kurum-modeli.gguf"`. Gerekirse önce `--dry-run` ekleyin.
4. Ollama’nın model dizini için GGUF boyutu kadar ek boş alan ve çalışma payı bırakın. Safetensors motoru ağırlıkları doğrudan verilen klasörden okur. Model dosyasını değiştirirseniz yeni özetle yeniden kurun.

İzinli otomasyonda `--yes --accept-model-license` iki onayı ayrı ayrı belirtir. Yeni masaüstü uygulaması yükleme ve LM Studio’ya kopyalama ayrı etkileşimli onay ister. İnternet olan bir yerel kurulumda uygulama kurmaya izin vermek için `--install-apps` ekleyin.

## Chatbox AI ve LM Studio

- **Chatbox AI.** Ollama çalışırken Chatbox’ta **Ayarlar → Yapay zekâ sağlayıcısı → Ollama** yolunu açın. API adresine `http://127.0.0.1:11434` yazın ve Toolkit’in gösterdiği kurulum adını seçin. 9B-base ham metin tamamlama modelidir ve sohbet davranışı garanti edilmez. [Chatbox Ollama kılavuzu](https://beta.chatboxai.app/en/guide/byok/ollama)
- **LM Studio.** Bir kopya oluşturmak için `lms import "model.gguf" --copy` çalıştırın veya Toolkit’in onay istemini kullanın. Ardından LM Studio’nun Sohbet ekranından modeli yükleyin. API gerekiyorsa Geliştirici sekmesinde yerel sunucuyu başlatın. Varsayılan adres `http://127.0.0.1:1234/v1`. Intel Mac için Ollama kullanın. [LM Studio içe aktarma](https://lmstudio.ai/docs/cli/local-models/import) · [Sistem gereksinimleri](https://lmstudio.ai/docs/app/system-requirements)
