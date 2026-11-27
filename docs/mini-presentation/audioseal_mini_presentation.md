# AudioSeal: lokalne znakowanie wodne mowy syntetycznej

## Algorytm i trening krok po kroku

**Artykuł:** Robin San Roman, Pierre Fernandez, Hady Elsahar, Alexandre Défossez, Teddy Furon, Tuan Tran, *Proactive Detection of Voice Cloning with Localized Watermarking*, 2024.

**Konferencja:** ICML 2024 (Meta FAIR, Inria, Kyutai).

**Cel:** wstawić do generowanej mowy niesłyszalny znak wodny umożliwiający wykrywanie treści AI oraz lokalizację sfałszowanych fragmentów z dokładnością co do pojedynczej próbki ($1/16{,}000\text{ s}$) w jednym przebiegu detektora.

1. Proaktywna detekcja mowy AI i motywacja.
2. Potok treningowy, maskowanie lokalizacyjne i augmentacje.
3. Architektura generatora, detektora i kodowanie wielobitowe.
4. Funkcje straty i model maskowania słuchowego TF-Loudness.
5. Jakość audio, odporność na edycję i lokalizacja czasowa.
6. Atrybucja modeli, wydajność i ataki adwersarialne.

---

## 1. Proaktywna detekcja mowy AI i motywacja

![Schemat działania AudioSeal: oznaczanie mowy z modelu generatywnego i lokalna detekcja po edycji](/docs/assets/audioseal/01-overview.png)

*Rysunek 1 z artykułu. Znak wodny jest dodawany przed publikacją i wykrywany nawet po wycięciu lub wklejeniu fragmentów w dłuższe nagranie.*

**Dlaczego nie wystarczą pasywne klasyfikatory?**
- Pasywne detektory szukają artefaktów wokodera; gdy jakość modeli rośnie lub nagrania są kompresowane/resyntetyzowane, skuteczność spada (np. dokładność spada z `1,00` do `0,704` w porównaniu z resyntezą HiFi-GAN).

**Dlaczego wcześniejsze znaki wodne (np. WavMark) są wolne?**
- Kodują bity w stałych oknach (1 s) ze wzorcem synchronizacyjnym (31% pojemności).
- Wymagają przeszukiwania oknem przesuwnym co `0,05 s`, co jest bardzo kosztowne zwłaszcza na nieoznaczonych nagraniach i daje rozdzielczość zaledwie 1 sekundy.

**Rozwiązanie AudioSeal:** pojedynczy przebieg detektora zwraca prawdopodobieństwo znaku dla każdej próbki sygnału.

---

## 2. Potok treningowy i augmentacje

![Potok wspólnego treningu generatora i detektora ze stratami percepcyjnymi i lokalizacyjnymi](/docs/assets/audioseal/02-pipeline.png)

*Rysunek 2 z artykułu. Generator tworzy addytywny sygnał znaku, który przed podaniem do detektora przechodzi przez maskowanie okien i zniekształcenia audio.*

1. **Osadzanie addytywne:** generator przyjmuje przebieg czasowy $s \in \mathbb{R}^T$ i zwraca falę znaku $\delta \in \mathbb{R}^T$; wynikowy sygnał to $s_w = s + \delta$.
2. **Maskowanie lokalizacyjne:** w losowych $k = 5$ oknach o długości $0{,}1\text{ s}$ zmieniamy $s_w(t)$ (z prawd. `0,4` przywracamy oryginał $s(t)$, `0,2` wstawiamy ciszę `0`, `0,2` inne nagranie z batcha $s'(t)$, `0,2` bez zmian), ucząc detektor precyzyjnej granicy znaku.
3. **Augmentacje odpornościowe:** filtry pasmowe/górno-/dolnoprzepustowe, wzmocnienie i wyciszenie, echo, szum biały i różowy, wygładzanie, zmiana tempa, resampling oraz kompresja MP3/AAC (z estymatorem prostym STE dla operacji nieróżniczkowalnych).

![Przebieg sygnału z wstawionym znakiem między 5 a 7,5 s oraz wyjście detektora](/docs/assets/audioseal/03-localization.png)

*Rysunek 3 z artykułu. Prawdopodobieństwo detekcji skacze do 1,0 dokładnie w oznaczonym przedziale (5–7,5 s).*

---

## 3. Architektura sieci i kodowanie wielobitowe

![Architektury generatora i detektora AudioSeal oparte na EnCodec / SEANet](/docs/assets/audioseal/04-architecture.png)

*Rysunek 4 z artykułu. Generator i detektor wykorzystują splotowe bloki EnCodec (SEANet) z dwuwarstwowym LSTM.*

- **Generator:** enkoder 1D Conv + 4 bloki resztkowe ze zmniejszaniem próbkowania (kroki `2, 4, 5, 8`, aktywacja ELU) + 2-warstwowy LSTM; dekoder lustrzany z konwolucjami transponowanymi zwraca $\delta_w$.
- **Detektor:** niezależny enkoder o tej samej topologii, pojedyncza konwolucja transponowana (`stride=320`) przywracająca rozdzielczość $T$ oraz warstwa liniowa `1×1` zwracająca tensor w $\mathbb{R}^{T \times (2+b)}$.
- **Opcjonalna wiadomość $b$-bitowa ($b = 16$):** warstwa `MsgProcessor` mapuje każdy bit $m_i \in \{0, 1\}$ na wektor z tablicy $E \in \mathbb{R}^{2b \times h}$ ($h=128$):

$$
e = \sum_{i=0}^{b-1} E_{2i + m_i} \in \mathbb{R}^h
$$

Wektor $e$ jest powielany wzdłuż osi czasu i dodawany do ukrytej reprezentacji przed dekoderem generatora.

---

## 4. Funkcje straty i maskowanie słuchowe (TF-Loudness)

Generator i detektor są uczone wspólnie na zbiorze **VoxPopuli** (`4,5 tys. h`, próbkowanie `16 kHz`, okna `1 s`) przez balansowanie gradientów strat percepcyjnych i lokalizacyjnych:

1. **Straty percepcyjne EnCodec:** kara $\ell_1$ na amplitudę $\delta$ ($\lambda_{\ell_1}=0{,}1$), wieloskalowa strata spektrogramu Mel ($\lambda_{\mathrm{msspec}}=2{,}0$) oraz dyskryminatory STFT ($\lambda_{\mathrm{adv}}=4{,}0$).
2. **Strata głośności czasowo-częstotliwościowej TF-Loudness ($\lambda_{\mathrm{loud}}=10{,}0$):** wykorzystuje efekt maskowania słuchowego. Sygnały $s$ i $\delta$ dzielone są na pasma częstotliwościowe $b$ i okna czasowe $w$, a różnica głośności wg **ITU-R BS.1770-4** ważona jest funkcją softmax:

$$
l_b^w = \mathrm{Loudness}(\delta_b^w) - \mathrm{Loudness}(s_b^w),
\qquad
\mathcal{L}_{\mathrm{loud}} = \sum_{b,w} \left(\operatorname{softmax}(l)_b^w \cdot l_b^w\right)
$$

3. **Lokalizacyjna strata BCE ($\lambda_{\mathrm{loc}}=10{,}0$, dekodowanie $\lambda_{\mathrm{dec}}=1{,}0$):** uczy detektor rozróżniać oznaczone i czyste próbki:

$$
\mathcal{L}_{\mathrm{loc}} = \frac{1}{T}\sum_{t=1}^{T} \mathrm{BCE}\!\left(D(s')_t,\, y_t\right)
$$

**Efekt:** znak wodny koncentruje energię w pasmach o największej energii mowy (niższe częstotliwości), pozostając niesłyszalnym.

---

## 5. Jakość percepcyjna, odporność i lokalizacja

| Metoda | SI-SNR $\uparrow$ | PESQ $\uparrow$ | STOI $\uparrow$ | ViSQOL $\uparrow$ | MUSHRA $\uparrow$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| WavMark | **38,25** | 4,302 | 0,997 | 4,730 | 71,52 $\pm$ 7,18 |
| **AudioSeal** | 26,00 | **4,470** | **0,997** | **4,829** | **77,07 $\pm$ 6,35** |

*Tabela 1 z artykułu. Choć WavMark ma wyższy SI-SNR, AudioSeal uzyskuje lepszą jakość percepcyjną (PESQ, ViSQOL, MUSHRA — oryginał: 80,49).*

**Odporność na edycję audio (Tabela 3, średnia na 10 tys. próbek 10 s):**
- **Średnie AUC:** **0,97** dla AudioSeal vs `0,84` dla WavMark (`1,00` dla MP3, AAC, resamplingu, echa, wzmocnienia, wyciszenia i szumu różowego; `0,98` dla EnCodec; `0,99` dla przyspieszenia 1,25× i filtra dolnoprzepustowego).
- **Wniosek z filtracji:** filtr dolnoprzepustowy `1500 Hz` zachowuje zrozumiałość mowy (`PESQ = 2,93`) i znak AudioSeal (`1,0`), podczas gdy filtr górnoprzepustowy `1500 Hz` silnie degraduje mowę (`PESQ = 1,85`) i obniża skuteczność AudioSeal (`0,61–0,70`).

![Porównanie dokładności próbkowej i IoU lokalizacji AudioSeal vs WavMark](/docs/assets/audioseal/05-localization-iou.png)

*Rysunek 5 z artykułu. Dla 1 s mowy AI w 10-sekundowym nagraniu AudioSeal osiąga wysokie IoU (0,80 na wykresie dla 1 s; do 0,99 dla dłuższych lub czystych segmentów) względem 0,35 dla WavMark.*

---

## 6. Atrybucja, wydajność i bezpieczeństwo

**Atrybucja wersji modelu (Sekcja 3.5 i Tabela 4):**
- Dla fragmentów uznanych za oznaczone uśredniamy dekodowane prawdopodobieństwa 16 bitów i wybieramy identyfikator o najmniejszej **odległości Hamminga** spośród $N$ kluczy (`68,2%` przy $N=1$, `56,4%` przy $N=10^4$ po uśrednieniu ze wszystkimi atakami).

![Porównanie czasu generowania i detekcji AudioSeal oraz WavMark](/docs/assets/audioseal/06-runtime.png)

*Rysunek 6 z artykułu (Tabela 5). Detekcja w jednym przebiegu jest **485× szybsza** bez znaku (3,25 ms vs 1710,7 ms) oraz **35× szybsza** z znakiem (3,30 ms vs 106,2 ms); generowanie jest **14× szybsze** (7,41 ms vs 104,6 ms).*

![Skuteczność adwersarialnych ataków usuwania znaku wodnego w zależności od wiedzy atakującego](/docs/assets/audioseal/07-attacks.png)

*Rysunek 7 z artykułu. Atak white-box (ze znajomością wag detektora) podnosi błąd detekcji o ~80% przy PESQ > 4, podczas gdy ataki semi-black-box i black-box wymagają silnej degradacji jakości audio.*

**Główny wniosek bezpieczeństwa:** kod treningowy i sam generator można udostępniać publicznie, lecz **wagi detektora powinny pozostać poufne**, aby uniemożliwić łatwe ataki gradientowe white-box.
