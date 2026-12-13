# Kurulum ve kullanım

Komutları depo klasöründe çalıştırın. Mevcut kopyanızda önce değişikliklerinizi kaydedin ve `git pull --ff-only` çalıştırın. İlk kurulumda şu iki komutla başlayabilirsiniz.

```text
git clone https://github.com/semanurbilada/bilge-turkish-ai-toolkit.git
cd bilge-turkish-ai-toolkit
```

[Kaynak ve lisans denetimini](kaynaklar.md) inceleyin. Kurulumda `e` onaylar, `h` veya Enter iptal eder. Model lisansı ve uygulama kurulumu için ayrı onay istenir. İlk deneme için Chatbox AI, LM Studio, PyTorch veya Hugging Face hesabı gerekmez.

## Windows 10/11 x64 ve RTX 3060

[Ollama Windows gereksinimlerine](https://docs.ollama.com/windows) göre Windows 10 22H2 veya daha yeni bir sistem kullanın. PowerShell betiklerine izin veriliyorsa doğrudan `.\install.ps1 --auto --context 512` çalıştırabilirsiniz. Betik engelleniyorsa 64 bit [Python 3.12](https://www.python.org/downloads/windows/) kurulu ve Python çalıştırmaya izin verilen bir bilgisayarda aşağıdaki komutlar hem PowerShell hem CMD içinde çalışır. Mevcut bir `.venv` varsa ilk satırı atlayın.

```powershell
py -3.12 -X utf8 -m venv .venv
.\.venv\Scripts\python.exe -X utf8 -m pip install -e .
.\.venv\Scripts\bilge.exe doctor
.\.venv\Scripts\bilge.exe setup --auto --context 512 --quantization Q4_K_M
.\.venv\Scripts\bilge.exe run "Türkçenin zengin söz varlığı" --model 9b-base --quantization Q4_K_M --tokens 32
.\.venv\Scripts\bilge.exe benchmark --model 9b-base --quantization Q4_K_M --repetitions 2
.\.venv\Scripts\bilge.exe report
```

- `py` bulunamazsa `python --version` ile 64 bit Python kurulumunu kontrol edip ilk satırda `py -3.12` yerine `python` kullanın. Windows uygulama mağazası açılırsa `Get-Command python.exe` ile seçilen yolu kontrol edin. Türkçe karakter ve boşluk içeren bir konumda PowerShell için `Set-Location -LiteralPath 'C:\Users\Çağrı\OneDrive - Öğrenci\bilge-turkish-ai-toolkit'`, CMD için `cd /d "C:\Users\Çağrı\OneDrive - Öğrenci\bilge-turkish-ai-toolkit"` biçimini kullanın.
- [Yürütme ilkesini](https://learn.microsoft.com/powershell/module/microsoft.powershell.core/about/about_execution_policies) görmek için PowerShell'de `Get-ExecutionPolicy -List` çalıştırabilirsiniz. Sistem ilkesini değiştirmeyin. Kurumsal kısıt varsa BT biriminden izinli yöntemi öğrenin.
- Sanal ortam etkinleştirmesi isteğe bağlıdır. PowerShell için `.\.venv\Scripts\Activate.ps1`, CMD için `.venv\Scripts\activate.bat` kullanılır. Yeni terminalde doğrudan yukarıdaki `bilge.exe` yolunu kullanabilirsiniz. Başlatıcı bulunamazsa `.\.venv\Scripts\python.exe -X utf8 -m bilge_toolkit.cli doctor` çalıştırın. Modül eksikse paket kurma adımını yineleyin.
- Türkçe karakterler bozuluyorsa Windows Terminal'de Türkçe karakterleri destekleyen bir yazı tipi seçin. Betik yalnız işlem süresince UTF-8 kullanır. CSV çıktıları UTF-8 BOM içerir.
- Yerel API'yi PowerShell'de `Invoke-RestMethod http://127.0.0.1:11434/api/version` ile denetleyin. Model çalıştıktan hemen sonra `(Invoke-RestMethod http://127.0.0.1:11434/api/ps).models` ile cihazın bellek atamasını kontrol edin. `bilge report` cihazı gösterir. NVIDIA sürücü bilgisi tek başına GPU kullanıldığını göstermez.

## macOS 14+ ve Apple Silicon

[Ollama macOS gereksinimlerini](https://docs.ollama.com/macos) kontrol edin. 9B Q4_K_M için araç takımı ve Ollama kurulduktan sonra yaklaşık 11,30 GiB boş disk ve 512 token bağlamda yaklaşık 6,22 GiB kullanılabilir birleşik bellek planlanır. 2,88 GiB boş diskle 9B'yi başlatmayın. 1B embedding için bile 2,55 GiB tahmininin üzerinde sistem ve kurulum payı bırakın.

```bash
bash install.sh --bootstrap-only
.venv/bin/bilge doctor
.venv/bin/bilge setup --auto --context 512
.venv/bin/bilge run "Türkçenin zengin söz varlığı" --model 9b-base --tokens 32
.venv/bin/bilge benchmark --model 9b-base --repetitions 2
.venv/bin/bilge report
```

Yeni terminalde `.venv/bin/bilge` doğrudan çalışır. İsterseniz `source .venv/bin/activate` çalıştırıp aşağıdaki örneklerdeki gibi `bilge` yazın. Birden çok kurulum varsa `--model` ile kurulum sonunda verilen tam adı kullanın.

## Hesapsız seçenekler

`bilge setup --auto` metin tamamlama için önce Q4_K_M, sığmazsa Q3_K_M ve Q3_K_S seçeneklerini değerlendirir. İlk kez kurulacak 9B için toplam boş disk ihtiyacı seçilen dosyanın yaklaşık iki katı ve 1 GiB çalışma payıdır. `--dry-run` indirme yapmaz. Ollama bulunmazsa WinGet veya Homebrew kurulumu için onay istenir. Bunlar kullanılamıyorsa [resmî kurucuyu](https://ollama.com/download) kullanıp aynı komutu yeniden çalıştırın. Araç, PATH dışında bilinen uygulama konumlarını da denetler.

```text
bilge setup --auto --purpose embedding --context 512
bilge run "Ankara bir başkenttir." --model embedding-1b --quantization Q4_K_M
bilge benchmark --model embedding-1b --quantization Q4_K_M --repetitions 3
bilge report
```

Bu seçenek, risorc GGUF üzerinden vektör üretir. Özel Python kodu çalıştırmaz. Metin üreten 1B-base için doğrulanmış ağırlık henüz yok. Çeviri için hesapsız otomatik kurulum henüz etkin değil.

### 9B sürümlerini karşılaştırma

Kurulu Q4_K_M ile başlayın. Her ek sürüm disk alanı kullanır. Deneyeceğiniz satır çiftlerini seçin. Bağlam, profil, ısınma ve tekrar sayılarını aynı tutun. `bilge report` en son raporu, `bilge report DOSYA.json` seçtiğiniz raporu açar. Tam dosya adı ve özet [katalogda](../src/bilge_toolkit/models.json) yer alır.

```text
bilge benchmark --model 9b-base --quantization Q4_K_M --warmup 1 --repetitions 3
bilge setup --model 9b-base --quantization Q3_K_S --context 512
bilge benchmark --model 9b-base --quantization Q3_K_S --warmup 1 --repetitions 3
bilge setup --model 9b-base --quantization Q3_K_M --context 512
bilge benchmark --model 9b-base --quantization Q3_K_M --warmup 1 --repetitions 3
bilge setup --model 9b-base --quantization Q5_K_M --context 512
bilge benchmark --model 9b-base --quantization Q5_K_M --warmup 1 --repetitions 3
bilge setup --model 9b-base --quantization Q6_K --context 512
bilge benchmark --model 9b-base --quantization Q6_K --warmup 1 --repetitions 3
bilge setup --model 9b-base --quantization Q8_0 --context 512
bilge benchmark --model 9b-base --quantization Q8_0 --warmup 1 --repetitions 3
```

## Erişim onaylı resmî modeller

`bilge setup --model 9b-base` veya `bilge setup --model embedding-1b` tek başına resmî BF16 sürümünü seçer. Aşağıdaki adımlar yalnızca bu yol içindir.

1. `bilge doctor` ile donanımı, `bilge models` ile model erişim durumunu kontrol edin.
2. `bilge recommend --purpose embedding --context 1024` ile boş RAM, VRAM, bağlam ve disk açısından seçenekleri inceleyin.
3. [Model kartında](modeller.md) Hugging Face hesabınızla koşulları kabul edin. Kurucu mevcut Hugging Face kimlik doğrulamasını algılar. Gerekiyorsa sadece okuma yetkili token’ı etkileşimli gizli istemde girin veya resmi `hf auth login` aracını kullanın. Token’ı komut argümanına ya da paylaşılacak dosyaya koymayın.
4. Embedding modelinin özel Python kodunu çalıştırmadan önce sabit revizyonu indirin ve kodu inceleyin.

```bash
bilge setup --model embedding-1b --context 1024 --download-only
```

Komut dosya yolunu, sabit Git revizyonunu ve SHA-256 özetini gösterir. İncelediğiniz dosya kümesini yerel olarak aynı özetle kullanabilirsiniz. Başka erişim onaylı model eklenirse aynı akış resmî kayıt ve revizyona uygulanır.

### İsteğe bağlı Python ortamı

macOS Apple Silicon’da `BILGE_EXTRA=embedding bash install.sh --bootstrap-only` komutunu kullanın. Windows PowerShell’de önce `$env:BILGE_EXTRA = 'embedding'`, sonra `.\install.ps1 --bootstrap-only` çalıştırın. Normal ortama dönmek için `Remove-Item Env:BILGE_EXTRA` kullanın. Komut yolları macOS’ta `.venv-embedding/bin/bilge`, Windows’ta `.\.venv-embedding\Scripts\bilge.exe` olur. Aşağıdaki örneklerde `bilge` yerine ilgili yolu kullanın. Resmî 9B ve 27B Transformers ağırlıkları için aynı adımlarda `research` kullanın.

RTX 3060 ile resmî embedding modelini çalıştırmak istiyorsanız [PyTorch seçicisinde](https://pytorch.org/get-started/locally/) Windows, Pip, Python ve sürücüyle uyumlu CUDA derlemesini seçin. Örneğin CUDA 12.8 seçildiğinde temiz bir ortamda aşağıdaki adımları kullanabilirsiniz. Sürücünün bildirdiği CUDA 13.0 tek başına yeterli değildir. İki desteği de doğrulamadan büyük ağırlıkları indirmeyin.

```powershell
py -3.12 -X utf8 -m venv .venv-embedding
.\.venv-embedding\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv-embedding\Scripts\python.exe -m pip install -e ".[embedding]"
.\.venv-embedding\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported()) if torch.cuda.is_available() else print('CUDA etkin değil')"
```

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

Önce 9B için `bilge run` ile kısa bir metin üretin. `bilge models` çıktısından kurulum adını alın. İki arayüzü ayrı ayrı sınayın. Bu adımlar fiziksel cihazlarda henüz doğrulanmadı.

- **Chatbox AI.** Ollama çalışırken Chatbox’ta **Ayarlar → Yapay zekâ sağlayıcısı → Ollama** yolunu açın. API adresine `http://127.0.0.1:11434` yazın ve Toolkit’in gösterdiği kurulum adını seçin. 9B-base ham metin tamamlama modelidir ve sohbet davranışı garanti edilmez. [Chatbox Ollama kılavuzu](https://beta.chatboxai.app/en/guide/byok/ollama)
- **LM Studio.** Bir kopya oluşturmak için `lms import "model.gguf" --copy` çalıştırın veya Toolkit’in onay istemini kullanın. Ardından LM Studio’nun Sohbet ekranından modeli yükleyin. API gerekiyorsa Geliştirici sekmesinde yerel sunucuyu başlatın. Varsayılan adres `http://127.0.0.1:1234/v1`. Intel Mac için Ollama kullanın. [LM Studio içe aktarma](https://lmstudio.ai/docs/cli/local-models/import) · [Sistem gereksinimleri](https://lmstudio.ai/docs/app/system-requirements)

Chatbox AI'da görünen model adını ve yerel sağlayıcıyı kontrol edin. LM Studio için dosyanın tam yolunu `bilge setup --model 9b-base --quantization Q4_K_M --download-only` ile alın. İki uygulamada da “Türkçenin zengin söz varlığı” girdisini deneyin. Yerel modelin yüklenmesini, boş olmayan Türkçe çıktıyı ve hata mesajlarını kaydedin. Arayüzlerin uyguladığı sohbet şablonları farklı sonuçlar verebilir. Embedding modelini sohbet için seçmeyin.
