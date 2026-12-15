# SinyalYağmur 2.0

Ticari mikrodalga bağlantılarındaki sinyal kesintileriyle yağış arasındaki ilişkiyi inceleyen fizibilite deneyleri. Kod, sinyal kayıtlarını yağış ölçer ve radar verileriyle karşılaştırır. Olay etiketleri olası nedenleri gösterir.

- [kod](kod) içinde dokuz Python betiği bulunur.
- [sonuc](sonuc) içinde deneylerin 23 çıktısı bulunur. [OpenRainER özeti](sonuc/openrainer_ozet.json) ile başlayabilirsiniz.
- [Veri arşivleri](https://github.com/MehmetHalilKILIC/sinyal-yagmur/releases/tag/veri-v1) 82 veri dosyasını geri yüklemek için gereken 26 ZIP dosyasını içerir. Git klonu bu arşivleri içermez.

## Projenin tamamını indirme

Python 3.11 veya üzeri ve yaklaşık 45 GB boş alan gerekir. GitHub CLI ile depoya erişimi olan hesapta oturum açtıktan sonra aşağıdaki komutları çalıştırın.

~~~sh
gh repo clone MehmetHalilKILIC/sinyal-yagmur
cd sinyal-yagmur
gh release download veri-v1 --pattern "*.zip" --dir arsiv
python veri_kur.py
~~~

Tarayıcıdan indirmek için depo içeriğini açıp proje kökünde bir **arsiv** klasörü oluşturun. Sürümün 26 ZIP dosyasını açmadan bu klasöre kaydedin. GitHub’ın otomatik oluşturduğu kaynak kodu paketleri gerekmez. Proje kökünde `python veri_kur.py` komutunu çalıştırın.

Betik veri klasörünü oluşturur ve [dosyalar.json](dosyalar.json) içindeki 114 dosyanın SHA-256 değerlerini denetler. Mevcut bir dosya farklıysa üzerine yazmadan durur. Kurulum bitince arsiv klasörünü kaldırabilirsiniz.

## İlk deneyi çalıştırma

Proje kökünde yeni bir çıktı klasörü kullanarak saklanan sonuçları koruyabilirsiniz.

~~~sh
python -m pip install numpy pandas xarray netCDF4
mkdir deneme
python kod/kesinti_sayimi_openrainer.py veri/openrainer/cml_nc veri/openrainer/aws_nc deneme
~~~

Standart yöntem karşılaştırması ayrıca pycomlink kullanır.

## Veri kaynakları

- [OpenRainER](https://zenodo.org/doi/10.5281/zenodo.10593848), Elia Covi ve Giacomo Roversi, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Aylık radar dosyaları ayrı ZIP arşivlerinde, diğer dosyalar istasyon.zip içindedir.
- [OpenMRG](https://doi.org/10.5281/zenodo.6673750), sürüm 1.1, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Özgün OpenMRG.zip arşivi korunur. Betik yalnızca proje klasöründe bulunan dosyaları açar.

Veri setlerinin kendi açıklamaları ve atıf bilgileri kurulumdan sonra veri/openrainer/README.txt ve veri/openmrg/readme.txt içinde bulunur.
