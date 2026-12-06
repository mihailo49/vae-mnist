# VAE na MNIST-u (Veštačka inteligencija sa primenama – domaći zadatak)

Generisanje rukom pisanih cifara pomoću varijacionog autoenkodera (VAE) u PyTorch-u. Projekat poredi šest konfiguracija kroz stratifikovanu cross-validaciju, beleži eksperimente u MLflow-u i evaluira najbolju konfiguraciju na odvojenom MNIST test skupu.

## Struktura projekta

| Fajl ili direktorijum | Namena |
|---|---|
| `notebooks/01_eda.ipynb` | Eksplorativna analiza MNIST-a sa tabelama i grafikonima |
| `src/data.py` | Učitavanje, validacija, normalizacija i podela podataka |
| `src/model.py` | MLP i konvoluciona VAE arhitektura |
| `src/train.py` | Funkcija gubitka, treniranje, evaluacija i merenje resursa |
| `src/reporting.py` | Agregiranje i rangiranje rezultata |
| `src/viz.py` | Vizualizacija rekonstrukcija, novih uzoraka i latentnog prostora |
| `configs/` | Hiperparametri šest konfiguracija |
| `run_experiments.py` | Cross-validacija i beleženje eksperimenata |
| `make_report.py` | Generisanje Excel izveštaja i grafikona |
| `final_eval.py` | Finalni trening, validacija, test evaluacija i vizualizacije |
| `tests/test_smoke.py` | Brzi test toka na probnim podacima |
| `results/` | CSV logovi, Excel izveštaj, grafikoni i finalni model |
| `mlflow.db` | SQLite baza sa parametrima i metrikama eksperimenata |

## Instalacija na Windows-u

Iz korena repozitorijuma, u PowerShell-u:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## Pokretanje

```powershell
python -m pytest -q tests
python run_experiments.py --subset 20000 --folds 5 --seed 42 --device cpu
python make_report.py
python final_eval.py --device cpu --seed 42
```

Prva komanda proverava projekat na probnim podacima. Druga trenira svih šest konfiguracija na MNIST-u. Treća pravi Excel izveštaj i grafikone, a četvrta bira najbolju konfiguraciju iz cross-validacije i pokreće finalnu evaluaciju. MNIST se pri prvom pokretanju koje ga koristi preuzima u `data/raw/`.

Za analizu podataka otvori [notebook](notebooks/01_eda.ipynb) i pokreni ćelije u Python okruženju projekta. Za prikaz eksperimenata u MLflow-u pokreni:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Interfejs je dostupan na `http://localhost:5000`. Verzije biblioteka korišćene u eksperimentima zapisane su u [environment.json](results/environment.json) i u MLflow-u.

## Metodologija

- **Podaci** — MNIST sadrži 60.000 trening i 10.000 test slika. Intenziteti piksela normalizovani su na opseg `[0, 1]`. Rezultati provera su u [data_report.json](results/data_report.json).
- **Model** — Enkoder procenjuje srednju vrednost i logaritam varijanse latentne raspodele. Dekoder rekonstruiše sliku iz uzorkovanog latentnog vektora. Gubitak tokom treninga je `BCE + β · KL`.
- **Cross-validacija** — Svih šest konfiguracija koristi isti stratifikovani podskup od 20.000 trening slika i iste podele na pet foldova. Svaki fold koristi 16.000 slika za trening i 4.000 za validaciju. Trening traje 20 epoha po foldu, uz osnovni seed 42.
- **Izbor modela** — Konfiguracije se rangiraju po prosečnom validacionom `−ELBO`, izračunatom kao `BCE + KL` za sve varijante. Niža vrednost je bolja.

## Rezultati cross-validacije

Prikazani su prosek i standardna devijacija validacionog `−ELBO` preko pet foldova, kao i prosečno vreme treninga po foldu na CPU-u.

| Konfiguracija | Arhitektura | Latentna dim. | β | Stopa učenja | Validacioni −ELBO | Trening po foldu (s) | Parametri (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| `conv_z16` | Konvoluciona | 16 | 1 | `0.001` | **105,80 ± 0,16** | 160,99 | 0,84 |
| `mlp_z16_base` | MLP | 16 | 1 | `0.001` | 109,43 ± 0,74 | 65,81 | 4,12 |
| `mlp_z32` | MLP | 32 | 1 | `0.001` | 109,78 ± 0,61 | 38,41 | 4,17 |
| `mlp_z16_lr3e-4` | MLP | 16 | 1 | `0.0003` | 115,50 ± 0,26 | 44,09 | 4,12 |
| `mlp_z16_beta4` | MLP | 16 | 4 | `0.001` | 128,32 ± 0,50 | 42,18 | 4,12 |
| `mlp_z2` | MLP | 2 | 1 | `0.001` | 149,42 ± 0,93 | 40,85 | 4,08 |

[Excel izveštaj sa rezultatima svih varijanti](results/rezultati.xlsx) sadrži metrike za svih 30 foldova, istoriju gubitaka po epohama, merenja vremena inferencije i potrošnje memorije, i podatke o okruženju.

[Rezultati po foldovima](results/figures/cv_val_neg_elbo.png) · [Krive učenja](results/figures/learning_curves.png) · [Vreme i veličina modela](results/figures/time_and_size.png)

## Finalna evaluacija

Izabrana konfiguracija `conv_z16` trenirana je 20 epoha na 54.000 slika, uz 6.000 slika za validaciju. Na odvojenom skupu od 10.000 test slika postigla je **`−ELBO` od 99,58**, uz `BCE` od 75,34 i `KL` od 24,24. Finalni trening je trajao približno 18 min 39 s. Izmereno prosečno vreme inferencije bilo je 0,292 ms po slici.

[Test metrike](results/final/conv_z16/test_metrics.json) · [Rekonstrukcije](results/final/conv_z16/reconstructions.png) · [Generisane cifre](results/final/conv_z16/samples.png) · [Interpolacija](results/final/conv_z16/interpolation_1_to_7.png) · [Latentni prostor](results/final/conv_z16/latent_space.png)

## Zaključak

Konvolucioni VAE ostvario je najniži prosečni validacioni `−ELBO`, za 3,63 niži od osnovnog MLP-a. Njegovi parametri zauzimaju 0,84 MiB prema 4,12 MiB za osnovni MLP. Na korišćenom CPU-u konvolucioni model je po foldu treniran približno 2,45 puta duže.

Među MLP varijantama, latentne dimenzije 16 i 32 dale su slične rezultate, dok je dimenzija 2 imala najveći gubitak rekonstrukcije. Povećanje `β` sa 1 na 4 smanjilo je prosečni validacioni KL sa 18,29 na 7,42, uz porast gubitka rekonstrukcije sa 91,14 na 120,90. Stopa učenja `0.0003` dala je viši validacioni `−ELBO` od `0.001` pri istih 20 epoha.