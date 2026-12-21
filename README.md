# c3-models

ESP32-C3 SuperMini üzerinde çalışan üç ayrı model:

- satranç
- Türk daması
- küçük Türkçe model

Üçü de bilgisayarda eğitildi. Kart yalnızca çıkarım yapar. Wi-Fi kullanılmaz.

## Neden tek firmware

Kartın flash'ı 4 MB. Ağırlık dosyaları:

| Model | Dosya | Boyut |
| --- | --- | ---: |
| Satranç | `chess/model/weights.bin` | 3,090,588 bayt |
| Dama | `dama/model/weights.bin` | 3,004,188 bayt |
| Türkçe model | `moon/artifacts/model.bin` | 3,348,688 bayt |
| Toplam | | 9,443,464 bayt |

Toplam yaklaşık 9.4 MB. Üç model aynı anda 4 MB flash'a sığmaz. Karta tek firmware yazılır. Yeni model yüklenince önceki firmware ve ağırlık silinir.

## Modeller

Üçü de decoder-only Transformer.

| | Satranç | Dama | Türkçe model |
| --- | ---: | ---: | ---: |
| Parametre | 2,740,416 | 2,663,616 | 4,002,048 |
| Katman | 6 | 6 | 8 |
| `d_model` | 192 | 192 | 256 |
| Başlık | 6 sorgu / 2 KV | 6 sorgu / 2 KV | 8 sorgu / 2 KV |
| FFN | SwiGLU 512 | SwiGLU 512 | GELU 576 |
| Vocab | 1,972 | 1,572 | 1,280 BPE |
| Bağlam | 128 | 175 | 128 |
| Niceleme | Q8_0, grup 32 | Q8_0, grup 32 | Q8 dikkat ve gömme, Q4 FFN |

Satranç vocab'ı UCI hamleleridir. Dama vocab'ı `b3-b4` ve `c3xc5` gibi sıçramalardır. Dama ağırlığındaki bağlam 175'tir. Firmware tamponu 176 tutar.

Satranç ve dama arama yapmaz. Model bir hamle üretir. Yasal hamle maskesi geçersiz öneriyi eler. Kullanıcı beyaz oynar.

Türkçe model kapalı bir beceri setidir: kısa işlem, birkaç soru, kısa masal. Genel sohbet modeli değildir. Her işlemi doğru çözmez.

## Gereksinimler

- ESP32-C3 SuperMini, 4 MB flash
- PlatformIO
- Python 3
- Chrome veya Edge
- USB kablosu

Serial hızı 115200.

## Karta yazma

Kartta açık serial bağlantısı varsa önce kapat. Aynı anda tek model yüklenir.

Satranç:

```bash
pio run -d chess -e esp32-c3-devkitm-1 -t upload
```

Dama:

```bash
pio run -d dama/firmware -e esp32-c3-devkitm-1 -t upload
```

Türkçe model:

```bash
pio run -d moon/firmware -e esp32-c3-supermini -t upload
```

## Web arayüzü

Depo kökünden yerel sunucu aç:

```bash
python3 -m http.server 8080
```

- satranç: http://127.0.0.1:8080/chess/web/
- dama: http://127.0.0.1:8080/dama/web/
- Türkçe model: http://127.0.0.1:8080/moon/web/

Sayfalar Web Serial kullanır. Düğmenin adı **Kartı bağla**. Tahta ve soru kutusu kart bağlanınca açılır.

1. Kartı USB ile tak.
2. İlgili sayfayı Chrome veya Edge ile aç.
3. **Kartı bağla** ile portu seç.
4. Satranç veya damada hamle yap. Türkçe modelde soru yaz.

## Serial

Satranç JSON satırı kullanır:

```text
PING
NEW
MOVE e2e4
GEN
```

Dama düz metin kullanır:

```text
INFO
NEW
MOVE b3-b4
```

Türkçe model doğrudan soru bekler. Türkçe karakter gerekir.

```text
2+2 nedir
Türkiye'nin başkenti nedir
6*7 nedir
```

## Host test

Host test kart istemez. Bilgisayarda çalışır. Amaç, karta yazmadan önce kural motorunu ve dışa aktarılmış ağırlığı kontrol etmektir. Karttaki süre ölçülmez.

Satranç kural testi:

```bash
make -C chess/tools test
```

Başlangıç hamlelerini ve vocab'ı kontrol eder.

Satranç çıkarımı:

```bash
make -C chess/tools host_eval
./chess/tools/host_eval chess/model/weights.bin
```

Karttakiyle aynı C çıkarımını yükler. Ham tahminin yasal olup olmadığına bakar.

Dama kural testi:

```bash
cc -I dama/firmware/include -o /tmp/test_dama dama/firmware/test_dama.c dama/firmware/src/dama.c
/tmp/test_dama
```

Başlangıç hamlesini ve almayı kontrol eder. Bu test model çalıştırmaz.

Türkçe model testi:

```bash
make -C moon/firmware/test test
```

Tokenizer'ı, greedy cevabı ve kısa soru listesini karttakiyle aynı C çıkarımından geçirir. Örnek: `2+2 nedir`.

## Depo düzeni

```text
chess/              satranç firmware, ağırlık, web, host test
dama/               dama firmware, ağırlık, web, kural testi
moon/               Türkçe model firmware, ağırlık, web, host test
partitions_c3.csv   satranç ve dama flash bölümü
```

Satranç firmware dosyaları `chess/` altındadır. Dama firmware `dama/firmware/` içindedir. Türkçe model firmware `moon/firmware/` içindedir.

Eğitim betikleri bu depoda yoktur. Kart üzerinde eğitim yapılmaz.
