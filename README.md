# Bilge-9B-base PyQt6 Arayüzü

`BILGEM-AI/Bilge-9B-base` gibi **base** (metin tamamlama) dil modellerini yerel ortamda test etmek, *few-shot* istemler denemek, *tokenizer* çıktılarını ve model yapılandırmasını incelemek için hazırlanmış **PyQt6** masaüstü arayüzü.

> **Not:** *Base* modeller sohbet (*instruct*) şablonu yerine metin tamamlama mantığıyla çalışır. En iyi sonuçlar yarım bırakılmış cümleler, *few-shot* örnekler ve tamamlama / özetleme / çeviri şablonlarıyla alınır.

---

## Araştırmacılar İçin Neden Base Model?

Türkçe açık ağırlıklı modellerde *base* modeller çoğu zaman sohbet (*instruct*) sürümlerinin gölgesinde kalır. Ancak şu alanlarda çalışan araştırmacılar için doğrudan başlangıç noktası sunar:

* **Metin tamamlama ve *few-shot* deneyleri:** Talimat/sohbet kalıpları olmadan modelin bağlamı nasıl sürdürdüğünü ve örneklerden nasıl genelleme yaptığını gözlemleme.
* **Alan uyarlama (*domain adaptation*) ve ön-eğitim/ince ayar çalışmaları:** Belirli bir teknik, bilimsel veya sektörel alana geçiş öncesinde ham model davranışını ölçme.
* ***Tokenizer* ve yapılandırma analizi:** Türkçe metinlerin token parçalanmasını, özel tokenları ve model mimarisi parametrelerini inceleme.
* **Kontrollü üretim parametreleri:** Sıcaklık (*temperature*), *top-p/top-k*, tekrar cezası ve durdurma dizileriyle çıktıyı adım adım yönetme.

---

## Gereksinimler

* **Python:** `3.10` – `3.13` (kurulum sırasında *Add Python to PATH* seçeneğinin işaretli olması önerilir)
* **Donanım:**
  * **GPU (CUDA):** Daha hızlı üretim ve 4-bit / 8-bit nicemleme desteği için NVIDIA ekran kartı ve uygun sürücüler.
  * **CPU:** GPU olmadan da çalıştırılabilir; ancak 9B parametreli modelde sistem belleği (RAM) kullanımı yüksektir ve üretim hızı daha yavaştır.

---

## Kurulum

### 1. Sanal ortam oluşturun ve etkinleştirin

```bash
python -m venv bilge_env

# Windows
bilge_env\Scripts\activate

# Linux / macOS
source bilge_env/bin/activate
```

### 2. Gerekli paketleri kurun

```bash
pip install PyQt6 torch transformers accelerate
```

### 3. İsteğe bağlı: CUDA GPU ile 4-bit / 8-bit nicemleme için

```bash
pip install bitsandbytes
```

### 4. Windows Notu (`triton`)

Windows'ta CUDA Toolkit kurulu değilse ve `triton` veya `triton-windows` kaynaklı derleme uyarısı/hatası alırsanız kaldırabilirsiniz:

```bash
pip uninstall -y triton triton-windows
```

---

## Çalıştırma

`bilge_arayuz.py` dosyasını kaydedin ve terminalden çalıştırın:

```bash
python bilge_arayuz.py
```

---

## İlk Kullanım İçin Önerilen Ayarlar

### Model Paneli

| Ayar | Öneri |
|------|-------|
| **Yol / HF adı** | `BILGEM-AI/Bilge-9B-base` (veya yerel model klasörü) |
| **Veri tipi** | `auto` veya `bfloat16` |
| **Nicemleme** | CUDA GPU yoksa **Yok**; VRAM sınırlıysa ve CUDA varsa **4-bit** veya **8-bit** |
| **Cihaz** | Otomatik, CUDA veya CPU |
| **trust_remote_code** | Gerekmedikçe **kapalı** bırakın |

### Üretim Ayarları (İlk Test)

| Ayar | Öneri |
|------|-------|
| **Maks. yeni token** | `64 – 128` (hızlı geri dönüş için) |
| **Sıcaklık** | `0.7` (deterministik test için `0.0`) |
| **Top-p** | `0.9` |
| **Top-k** | `50` |
| **Tekrar cezası** | `1.1` |
| **Durdurma dizisi** | İlk denemede erken kesmeyi önlemek için **boş** bırakılabilir |

---

## Arayüz Sekmeleri ve İş Akışı

### Üretim

İstem yazma, akışlı (*streaming*) çıktı izleme, üretimi durdurma ve üretilen devamı **Çıktıyı isteme ekle** ile birleştirerek adım adım ilerleme ve sonucu `.txt` olarak kaydetme.

### Model bilgisi

Mimari, parametre sayısı, cihaz, bellek kullanımı, `config` değerleri ve tokenizer özel tokenları.

### Tokenizer

Metinlerin token ID'lerine ve token parçalarına nasıl ayrıldığını inceleme. Sekme üzerinden:

* **Token ID dizisi** ve **token parçaları** yan yana görüntülenir.
* **Özel tokenlar** (`bos`, `eos`, `pad`, `unk` vb.) ve bunlara karşılık gelen ID'ler listelenir.
* **Sözlük boyutu** (`vocab_size`) ve tokenizer tipi (BPE / SentencePiece vb.) gösterilir.
* Türkçe karakter içeren örnek metinlerle **parçalanma farkları** karşılaştırılabilir (ör. ek alan kelimeler, `ğ/ş/ı/İ` gibi karakterler).

Bu adım, *domain adaptation* öncesi tokenizer uyumunu değerlendirmek ve modele verilen bağlamın token bütçesini doğru hesaplamak için kullanışlıdır.

---

## Sorun Giderme

| Belirti | Olası Neden / Çözüm |
|---------|---------------------|
| Model yüklenirken `OutOfMemoryError` (CUDA) | 4-bit veya 8-bit nicemleme açın; `Maks. yeni token` değerini düşürün; daha küçük `max_length` deneyin. |
| CPU'da çok yavaş üretim | Beklenen bir durumdur; 9B parametre CPU'da yavaştır. GPU + nicemleme önerilir. |
| `triton` derleme hatası (Windows) | `pip uninstall -y triton triton-windows` komutunu çalıştırın (bkz. Kurulum Adım 4). |
| `trust_remote_code` uyarısı | Gerekmedikçe kapalı bırakın; yalnızca model kartında açıkça isteniyorsa işaretleyin. |
| Model indirilemedi / 401 | HF hesabınızla `huggingface-cli login` yapın veya yerel model klasörü yolu verin. |
| Arayüz açılmıyor (Qt hatası) | `PyQt6` paketinin sanal ortamda kurulu olduğundan emin olun (`pip show PyQt6`). |

---

## Proje Yapısı

```
.
├── bilge_arayuz.py     # PyQt6 arayüz kodunu içeren ana dosya
└── README.md           # Bu dosya
```

> Arayüz tek dosyadan oluşur (`bilge_arayuz.py`). İsterseniz modüllere ayırıp (ör. `ui/`, `core/`) genişletebilirsiniz.

---

## Katkıda Bulunma

1. Bu depoyu *fork*'layın.
2. Yeni bir dal açın: `git checkout -b ozellik/yeni-sekme`
3. Değişikliklerinizi commit'leyin: `git commit -m "feat: tokenizer sekmesine örnek metin karşılaştırması"`
4. Dalınızı push'layın: `git push origin ozellik/yeni-sekme`
5. *Pull request* açın.

Lütfen commit mesajlarında [Conventional Commits](https://www.conventionalcommits.org/tr/) biçimini kullanmaya özen gösterin.

---

## Lisans

Bu proje için bir lisans belirtilmedi. Kullanmadan önce modelin kendi lisansını (`BILGEM-AI/Bilge-9B-base` model kartındaki lisans) ve bu arayüz için tercih ettiğiniz lisansı (ör. MIT, Apache-2.0) kontrol edin.

---

## İlgili Bağlantılar

* Model: [`BILGEM-AI/Bilge-9B-base`](https://huggingface.co/BILGEM-AI/Bilge-9B-base)
* PyQt6: <https://pypi.org/project/PyQt6/>
* Transformers: <https://huggingface.co/docs/transformers/>
* Accelerate: <https://huggingface.co/docs/accelerate/>
* BitsAndBytes: <https://github.com/TimDettmers/bitsandbytes>