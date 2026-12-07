# Chaos Music Generator

**Kaotik ve Dinamik Sistemler Seslendirme & Analiz Stüdyosu / Chaotic & Dynamical Systems Sonification Studio**

Kaotik diferansiyel denklemleri (ODE), ayrık haritaları (discrete maps) ve zaman fonksiyonlarını gerçek zamanlı olarak hesaplayıp sese (Direct PCM / FM Sentez) dönüştüren, zaman serisi, faz portresi ve FFT spektrumu ile analiz etmeni sağlayan etkileşimli masaüstü uygulaması.

An interactive desktop studio for numerically solving chaotic ODEs, discrete maps, and 1D time functions and sonifying them in real time (Direct PCM & FM Synthesis) with live time-series, phase portrait, and FFT spectrum visualization.

---

## Özellikler / Features

* **Esnek Sistem Tipleri / Flexible System Types:**
  * `3d_ode` — 3D Sürekli Sistem / 3D Continuous ODE (RK4): Lorenz, Rössler, Chen, Thomas
  * `2d_ode` — 2D Sürekli Sistem / 2D Continuous ODE (RK4): Van der Pol
  * `1d_map` — 1D Ayrık Harita / 1D Discrete Map: Lojistik Harita, Sinüs Haritası
  * `2d_map` — 2D Ayrık Harita / 2D Discrete Map: Hénon Haritası
  * `1d_func` — 1D Zaman Fonksiyonu / 1D Time Function `x(t)`: Saf Sinüs, Harmonikli Sinüs vb.
* **Harici Sistem Dosyası (`sistemler.txt`):** Yeni denklemleri ve başlangıç şartlarını metin dosyasından kolayca ekleyip **Yenile / Reload** veya arayüzden **Kaydet / Save** ile saklayabilirsin.
* **Yüksek Performans / High Performance:** Büyük adım sayılarında önbellekli **Numba JIT (`nogil=True`)**, 1D fonksiyonlarda vektörel **NumPy**, arka planda çalışan ses sentezi (`QThread`) ve FFT hesaplama.
* **Ses Sentezi & Stereo Mikser:** Doğrudan Dalga Formu (Direct PCM) ve FM Sentez, DC offset temizleme, otomatik normalizasyon, kanal bazlı aç/kapa, ses seviyesi, stereo pan ve **WAV** dışa aktarma.
* **Canlı Grafikler / Interactive Plots:** Seçilebilir çalma bölgesi, oynatma imleci, kanal filtrelemeli zaman serisi, 2D / 1D gecikmeli faz portresi ve FFT spektrumu.
* **Çift Dil Desteği / Bilingual UI:** Arayüz içinden tek tıkla **Türkçe / English** geçişi.

---

## Kurulum / Installation

```bash
pip install -r requirements.txt
```

*(PyQt6 yerine PyQt5 kuruluysa uygulama otomatik olarak PyQt5 ile de çalışır. `numba` opsiyoneldir ancak yüksek adım sayılarında ~30× hızlanma sağlar.)*

## Çalıştırma / Usage

```bash
python chaos_music_generator.py
```

---

## `sistemler.txt` ile Yeni Sistem Ekleme / Adding Custom Systems

`sistemler.txt` dosyasına aşağıdaki formatta yeni bir bölüm ekleyip arayüzdeki **Yenile (Reload)** butonuna basman yeterlidir:

```ini
[Benim Sistemim]
tip = 3d_ode
dx = a * (y - x)
dy = x * (b - z) - y
dz = x * y - c * z
params = a=10, b=28, c=8/3
x0 = 0.1
y0 = 0.0
z0 = 0.0
dt = 0.005
steps = 15000
```

Tek boyutlu bir zaman fonksiyonu örneği (`1d_func`):

```ini
[440 Hz Sinus]
tip = 1d_func
fx = sin(2 * pi * f * t)
params = f=440
dt = 0.0002
steps = 15000
```

> **İpucu (FFT Frekans Eşleştirme):** Doğrudan Dalga Formu (Direct PCM) modunda `Veri Hızı = 1 / dt` seçildiğinde denklemdeki frekans `f` doğrudan FFT spektrumunda birebir aynı Hz değerinde görünür.
