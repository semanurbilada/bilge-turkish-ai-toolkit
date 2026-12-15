# Bilge-embedding-1B · Google Colab, Tesla T4

14 Aralık 2026 · FP16 · [JSON ve tekrar süreleri](embedding-1b-fp16.json) · [CSV özeti](embedding-1b-fp16.csv) · [Colab'da aç](https://colab.research.google.com/github/semanurbilada/bilge-turkish-ai-toolkit/blob/9a6afdf7373c75f41993f4fb77b7bdd512f6dcb5/notebooks/01_bilge_embedding_1b.ipynb)

Model, Türkçe STS-B testindeki 1.379 cümle çiftini işledi. Ayrı bir arama testinde 12 sorunun tamamında ilgili belgeyi ilk sırada buldu. Hız ölçümlerinde aynı 12 kısa belge kullanıldı.

![Türkçe STS-B sonuçları ve ısınmadan sonraki beş tekrarın süreleri. Spearman 0,8406, Pearson 0,8271. 12 belgenin medyan kodlama süresi 48,25 ms, tek sorgunun medyan arama süresi 20,86 ms.](embedding-1b-fp16.svg)

## Benzerlik puanları nasıl okunur?

Notebook, [Türkçe STS-B test kümesinin](https://huggingface.co/datasets/trmteb/stsb-tr/tree/3029c4edde39d5bbddb98cc5a967f3034b0b7acd/data) tamamında her çiftin iki cümlesini de `sts` yönergesiyle kodladı. Normalleştirilmiş vektörlerin kosinüs benzerliğini veri kümesindeki referans puanla karşılaştırdı.

| Ölçüm | Sonuç | Ne anlatıyor? |
| --- | ---: | --- |
| Spearman | 0,8406 | Model ve referans puanlar, çiftleri benzerliğe göre büyük ölçüde aynı sıraya koyuyor. |
| Pearson | 0,8271 | Referans puanlar arttıkça modelin benzerlik puanları da artma eğilimi gösteriyor. |

İki katsayı da −1 ile +1 arasındadır. Bunları doğruluk yüzdesi olarak yorumlamayın. Bu ölçüm yalnızca Türkçe STS-B'yi kapsar. [Model kartındaki TR-TEB sonuçları](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B#evaluation) daha geniş bir değerlendirmeye dayanır. Raporda çift başına tahminler bulunmadığından korelasyonları yeniden hesaplamak için notebooku çalıştırmak gerekir.

## Arama ve hız

Her soru için önceden belirlenmiş tek bir doğru belge vardı. Örneğin “Ödünç aldığım romanı daha uzun süre tutabilir miyim?” sorusunda model, kitapların ödünç süresini çevrim içi uzatmayı anlatan belgeyi ilk sırada buldu. **İsabet@1, Recall@3 ve MRR değerlerinin üçü de 1,00** oldu. Bu sonuç 12 soruluk küçük kontrol kümesiyle sınırlıdır.

Her hız testi bir ısınma turu ve ardından beş ölçüm içerir. Süreler tokenleştirmeyi de kapsar. Notebook süreyi kaydetmeden önce GPU işlemlerinin bitmesini bekler.

| İşlem | Medyan | En kısa – en uzun | PyTorch tepe belleği |
| --- | ---: | ---: | ---: |
| 12 belgeyi en fazla 8'li gruplarla kodlama | 48,25 ms | 42,55 – 48,96 ms | 2,376 GiB |
| Hazır dizinde aynı soruyu kodlayıp ilk üç sonucu getirme | 20,86 ms | 20,57 – 21,24 ms | 2,372 GiB |

12 belgenin medyan kodlama süresi 0,048251 saniyedir. Bu da **248,70 belge/sn** eder. Arama süresi dizini oluşturmayı kapsamaz. Belge uzunluğu ve dizin boyutu değiştiğinde hız yeniden ölçülmelidir.

Yükleme sırasında PyTorch'un etkin tensörleri en fazla 2,362 GiB yer kapladı. Tablodaki tepe değerleri de model ağırlıklarını içeren etkin tensör belleğini gösterir. Toplam GPU kullanımı ve STS-B aşamasının tepe belleği bu raporda ölçülmedi.

## Deneyi tekrarlama

1. [Modelin sabit sürümü](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B/tree/fe80faa4a8fbf0844916e9e6933da7984f9ec229) için erişim aldıktan sonra [01 notebookunu](../../../notebooks/01_bilge_embedding_1b.ipynb) bir T4 oturumunda açın. [Kurulum rehberindeki](../../../notebooks/README.md) özel kod inceleme adımını uygulayın.
2. 512 token giriş sınırını, `GRUP = 8` ve `TEKRAR = 5` ayarlarını koruyun. Yerleşik belgeleri ve soruları değiştirmeden arama testini çalıştırın. Türkçe STS-B hücresinde `STS_ADEDI = 1379` seçin.
3. Hız ve kayıt hücrelerini çalıştırın. JSON'daki `revision`, `veri_sha256` ve `dosya_sha256` alanlarını bu raporla karşılaştırın.

Bu oturumda Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.57.6 ve Sentence Transformers 5.1.2 kullanıldı. Vektör boyutu 2.048, rastgelelik tohumu 42 idi. [JSON dosyası](embedding-1b-fp16.json) ortam ayrıntılarını, sıraları ve ham süreleri içerir. [CSV dosyası](embedding-1b-fp16.csv) aynı oturumun 20 satırlık özetidir.

[Tüm ölçümler](../README.md) · [Bilge ile geliştirilmiştir](https://www.bilge.gov.tr/license/)
