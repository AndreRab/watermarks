# Znak wodny dla dużych modeli językowych (LLM Watermark)

## Algorytm miękkiej czerwonej listy, analiza i detekcja krok po kroku

**Artykuł:** John Kirchenbauer\*, Jonas Geiping\*, Yuxin Wen, Jonathan Katz, Ian Miers, Tom Goldstein, *A Watermark for Large Language Models*, 2023 (*równy wkład pierwszych autorów*).

**Konferencja:** ICML 2023 (*Proceedings of the 40th International Conference on Machine Learning*, PMLR 202, Honolulu, Hawaii, USA; University of Maryland).

**Cel:** osadzić w tekście generowanym przez LLM ukryty sygnał statystyczny niezauważalny dla człowieka, bez ponownego trenowania modelu i z minimalnym wpływem na jakość tekstu, tak aby można go było szybko i wiarygodnie wykryć nawet na krótkim fragmencie bez dostępu do wag ani API modelu.

1. Motywacja, wymagane własności i problem sekwencji o niskiej entropii.
2. Od twardej do miękkiej czerwonej listy (*Hard* vs *Soft Red List*).
3. Detekcja statystyczna (jednopróbkowy test $z$) bez uruchamiania LLM.
4. Analiza teoretyczna: entropia szpilkowa (*spike entropy*) i granice wykrywalności.
5. Wyniki eksperymentalne: kompromis jakość–siła znaku oraz synergia z *beam search*.
6. Bezpieczeństwo, ataki (w tym *T5 Span Attack*) i mechanizmy obronne.
7. Implementacja w repozytorium oraz wyniki demonstracji.

[Implementacja](../../api/transformers/llm_watermark.py) · [Notebook demonstracyjny](../../notebooks/llm_watermark_colab.ipynb)

---

## 1. Motywacja i wymagane własności

![Porównanie wyjścia OPT-6.7B bez znaku wodnego i ze znakiem wodnym z podświetlonymi tokenami zielonymi i czerwonymi](/docs/assets/llm-watermark/01-example-output.png)

*Rysunek 1 z artykułu (OPT-6.7B, próbkowanie wielomianowe, $\gamma = 0{,}25$, $\delta = 2$). Dla tekstu ze znakiem człowiek trafiłby średnio 9 zielonych tokenów na 36; model wygenerował ich 28 ($z = 7{,}4$, $p \approx 6\times 10^{-14}$).*

Autorzy formułują pięć kluczowych wymagań wobec praktycznego znaku wodnego dla LLM:

1. **Detekcja bez modelu:** wykrywanie nie wymaga dostępu do wag ani API LLM — detektor jest lekki, szybki i może być otwarty nawet dla zamkniętego modelu.
2. **Brak dotrenowywania:** znak nakładany jest wyłącznie na etapie dekodowania gotowego modelu.
3. **Wykrywalność na krótkich wycinkach:** wystarcza ciągły fragment tekstu (nawet ok. 25 tokenów), co działa również po wklejeniu fragmentu do większego dokumentu.
4. **Odporność na edycję:** usunięcie znaku wymaga zmiany istotnej części tokenów.
5. **Rygorystyczna miara pewności:** detektor zwraca interpretowalne *p-value* z jawnie kontrolowanym poziomem fałszywych alarmów.

**Fundamentalna trudność — niska entropia:** dla sekwencji niemal deterministycznych (np. `The quick brown fox jumps over the lazy dog` lub standardowa pętla `for(i=0;i<n;i++) sum+=array[i]`) zarówno człowiek, jak i model wybierają te same tokeny. Wymuszenie innych słów psuje jakość tekstu, a brak zmian uniemożliwia odróżnienie tekstu AI od ludzkiego.

---

## 2. Od twardej do miękkiej czerwonej listy

### Twarda czerwona lista (*Hard Red List*, Algorytm 1)

W kroku $t$ generowania, mając poprzedni token $s^{(t-1)}$:

1. Obliczamy skrót (hash) tokenu $s^{(t-1)}$ i używamy go jako ziarna generatora liczb pseudolosowych (PRNG).
2. Losowo dzielimy słownik $\mathcal{V}$ na równoliczną **zieloną listę** $G$ i **czerwoną listę** $R$ ($\gamma = 0{,}5$).
3. Próbkujemy kolejny token $s^{(t)}$ wyłącznie z $G$ — tokeny z $R$ są całkowicie zabronione.

**Wada twardej reguły:** niszczy fragmenty o niskiej entropii. Jeśli po tokenie `Barack` token `Obama` trafi losowo do czerwonej listy $R$, model nie może go wygenerować i musi wybrać nienaturalną kontynuację, co gwałtownie zwiększa perpleksję.

### Miękka czerwona lista (*Soft Red List*, Algorytm 2)

Zamiast blokować tokeny czerwone, modyfikujemy wektor logitów $l^{(t)}$ tuż przed funkcją softmax. Dla ustalonego udziału zielonej listy $\gamma \in (0,1)$ oraz parametru siły (twardości) $\delta > 0$:

1. Model oblicza wektor logitów $l^{(t)}$ na podstawie prefiksu $s^{(-N_p)},\ldots,s^{(t-1)}$.
2. Skrót tokenu $s^{(t-1)}$ inicjalizuje PRNG, który dzieli słownik $\mathcal{V}$ na zieloną listę $G$ o rozmiarze $\gamma|\mathcal{V}|$ oraz czerwoną listę $R$ o rozmiarze $(1-\gamma)|\mathcal{V}|$.
3. Do logitów wszystkich tokenów z $G$ dodajemy stałą premię $\delta$, a następnie stosujemy softmax:

$$
\hat{p}_k^{(t)} =
\begin{cases}
\dfrac{\exp\!\left(l_k^{(t)} + \delta\right)}{\sum_{i \in R}\exp\!\left(l_i^{(t)}\right) + \sum_{i \in G}\exp\!\left(l_i^{(t)} + \delta\right)}, & k \in G, \\[12pt]
\dfrac{\exp\!\left(l_k^{(t)}\right)}{\sum_{i \in R}\exp\!\left(l_i^{(t)}\right) + \sum_{i \in G}\exp\!\left(l_i^{(t)} + \delta\right)}, & k \in R.
\end{cases}
$$

4. Kolejny token $s^{(t)}$ próbkujemy ze zmodyfikowanego rozkładu $\hat{p}^{(t)}$.

**Dlaczego miękka reguła działa adaptacyjnie?**
- **Niska entropia:** gdy jeden token ma wyraźną przewagę ($p_k^{(t)} \approx 1$), jego logit znacznie przewyższa pozostałe — dodanie umiarkowanego $\delta$ do zielonych tokenów nie odbierze mu zwycięstwa, nawet jeśli trafił do $R$. Jakość i poprawność faktograficzna zostają zachowane.
- **Wysoka entropia:** gdy wiele słów jest równie prawdopodobnych (zbliżone logity), premia $+\delta$ silnie przesuwa masę prawdopodobieństwa na korzyść tokenów z $G$, osadzając znak bez odczuwalnego pogorszenia płynności.

---

## 3. Detekcja statystyczna bez dostępu do modelu

Detektor **nie potrzebuje wag modelu ani dostępu do jego API** — wystarczają mu tokenizator, rozmiar słownika, funkcja skrótu (klucz) oraz parametr $\gamma$. Dla każdego kolejnego tokenu $s^{(t)}$ odtwarza zieloną listę z poprzedniego tokenu $s^{(t-1)}$ i zlicza liczbę trafień $|s|_G$ w ciągu $T$ ocenianych tokenów.

Testujemy hipotezę zerową:

$$
H_0: \text{sekwencja tekstu została wygenerowana bez znajomości reguły czerwonej listy.}
$$

Przy prawdziwej $H_0$ każdy token wpada na zieloną listę niezależnie z prawdopodobieństwem $\gamma$, więc $|s|_G$ ma wartość oczekiwaną $\gamma T$ i wariancję $T\gamma(1-\gamma)$. Stosujemy jednostronny, jednopróbkowy **test $z$**:

$$
z = \frac{|s|_G - \gamma T}{\sqrt{T\,\gamma(1-\gamma)}},
\qquad
p = 1 - \Phi(z) = \frac{1}{2}\operatorname{erfc}\!\left(\frac{z}{\sqrt{2}}\right).
$$

- Odrzucamy $H_0$ i zgłaszamy wykrycie znaku, gdy $z$ przekracza ustalony próg (np. $z > 4$).
- Dla progu $z > 4$ teoretyczne prawdopodobieństwo **fałszywego alarmu (błąd I rodzaju)** wynosi ok. $3 \times 10^{-5}$.
- W wariancie twardym ($\gamma = 0{,}5$, wszystkie tokeny zielone) próg $z = 4$ osiągany jest już przy $T = 16$ tokenach. W wariancie miękkim wymagana długość zależy od entropii tekstu.
- **Ważna własność wdrożeniowa:** statystyka $z$ zależy wyłącznie od $\gamma$ oraz funkcji wyznaczającej zieloną listę — **nie zależy od $\delta$ ani od sposobu próbkowania**. Można więc dynamicznie zmieniać $\delta$ (np. inne dla prozy, inne dla kodu) przy użyciu tego samego detektora.

---

## 4. Analiza teoretyczna: entropia szpilkowa (*spike entropy*)

Aby powiązać wykrywalność miękkiego znaku z niepewnością modelu, autorzy definiują **entropię szpilkową** (*spike entropy*) rozkładu $p$ z modułem $z$ (Definicja 4.1):

$$
S(p, z) = \sum_k \frac{p_k}{1 + z p_k}.
$$

Przyjmuje ona minimum $\frac{1}{1+z}$ dla rozkładu skupionego w jednym tokenie i maksimum $\frac{N}{N+z}$ dla rozkładu jednostajnego na $N$ tokenach; dla dużych $z$ pełni rolę wygładzonej miary liczby tokenów o prawdopodobieństwie przekraczającym $1/z$.

**Twierdzenie 4.2:** niech $\alpha = \exp(\delta)$. Jeżeli średnia entropia szpilkowa w sekwencji długości $T$ spełnia

$$
\frac{1}{T}\sum_{t} S\!\left(p^{(t)},\, \frac{(1-\gamma)(\alpha-1)}{1+(\alpha-1)\gamma}\right) \ge S^\star,
$$

to liczba zielonych tokenów $|s|_G$ spełnia ograniczenia:

$$
\mathbb{E}|s|_G \ge \frac{\gamma\alpha T}{1 + (\alpha - 1)\gamma}\,S^\star,
\qquad
\operatorname{Var}|s|_G \le T\,\frac{\gamma\alpha S^\star}{1 + (\alpha - 1)\gamma}\left(1 - \frac{\gamma\alpha S^\star}{1 + (\alpha - 1)\gamma}\right).
$$

Dla $\gamma \ge 0{,}5$ zachodzi prostsze, luźniejsze ograniczenie $\operatorname{Var}|s|_G \le T\gamma(1-\gamma)$.

**Wpływ na jakość (perpleksję):**
- Przy entropii minimalnej (pewny wybór) i maksymalnej (rozkład jednostajny) znak nie pogarsza perpleksji; główny koszt przypada na tokeny o umiarkowanej entropii. Twierdzenie G.1 z dodatku ogranicza oczekiwaną perpleksję pojedynczego kroku przez $(1 + (\alpha - 1)\gamma)P^*$.
- **Skąd biorą się błędy II rodzaju (niewykryte znaki)?** Głównie z sekwencji o bardzo niskiej entropii, zwłaszcza gdy model odtwarza z pamięci fragment danych treningowych (Tabela 1 w artykule). Dla 375 z 500 generacji OPT-1.3B powyżej 25. percentyla entropii szpilkowej detekcja przy $z = 4$ wyniosła **100%**.

---

## 5. Wyniki eksperymentalne i kompromis jakość–siła znaku

Eksperymenty przeprowadzono na modelu **OPT-1.3B** z promptami ze zbioru **C4 (RealNewsLike)** ($\sim 500$ sekwencji długości $T = 200 \pm 5$ tokenów na ustawienie). Jakość tekstu oceniano perpleksją (PPL) większego modelu wyroczni **OPT-2.7B**.

![Kompromis między średnim wynikiem z-score a perpleksją modelu wyroczni dla próbkowania wielomianowego oraz beam search](/docs/assets/llm-watermark/02-quality-tradeoff.png)

*Rysunek 2 z artykułu ($T = 200 \pm 5$). Po lewej: próbkowanie wielomianowe dla różnych $\gamma$ i $\delta$ ($\gamma = 0{,}1$ okazuje się Pareto-optymalne). Po prawej: dekodowanie zachłanne i beam search (4 oraz 8 wiązek) dla $\gamma = 0{,}5$.*

- **„Wprasowywanie” znaku przez *beam search*:** przeszukiwanie wiązkowe współdziała z miękkim znakiem — wybierając spośród prawdopodobnych hipotez te o większym zagęszczeniu zielonych tokenów, daje wysoki $z$-score przy niemal zerowym wzroście perpleksji (prawie pionowa linia dla 8 wiązek na Rysunku 2 po prawej).

![Średni wynik z-score w funkcji długości wygenerowanego tekstu T dla różnych parametrów gamma, delta i beam search](/docs/assets/llm-watermark/03-zscore-vs-length.png)

*Rysunek 3 z artykułu. Wzrost średniego $z$-score wraz z liczbą tokenów $T$: (a) zależność od $\gamma$, (b) zależność od $\delta$ (próbkowanie wielomianowe), (c) dekodowanie z 8-wiązkowym beam search ($\gamma = 0{,}25$): już przy $\delta = 2$ średni $z > 5$ osiągany jest dla ok. 35 tokenów.*

**Wybrane wyniki detekcji dla progu $z = 4{,}0$ (Tabela 2 z artykułu, $T = 200 \pm 5$):**

| Próbkowanie | $\delta$ | $\gamma$ | FPR ↓ | TPR ↑ | FNR ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wielomianowe | 1,0 | 0,50 | 0,000 | 0,767 | 0,233 |
| Wielomianowe | 2,0 | 0,50 | 0,000 | 0,984 | 0,016 |
| Wielomianowe | 2,0 | 0,25 | 0,000 | 0,994 | 0,006 |
| Wielomianowe | 5,0 | 0,25 | 0,000 | 1,000 | 0,000 |
| 8-beam search | 2,0 | 0,25 | 0,000 | 0,994 | 0,006 |
| 8-beam search | 5,0 | 0,25 | 0,000 | 1,000 | 0,000 |

*W żadnym z powyższych przebiegów nie zaobserwowano fałszywego alarmu (`FPR = 0,0`). Dla $\delta = 2{,}0$ błąd II rodzaju nie przekracza 1,6%.*

---

## 6. Bezpieczeństwo, ataki i praktyczne zabezpieczenia

**Tryb publiczny vs prywatny (Sekcja 5):** algorytm może działać publicznie (każdy może uruchomić detektor) lub prywatnie — tajny klucz pozostaje za zabezpieczonym API z limitem zapytań, dzięki czemu atakujący nie wie, które tokeny należą do czerwonej listy.

**Koszt usunięcia znaku:** zmiana jednego tokenu $s^{(t)}$ może zepsuć maksymalnie dwie pozycje ($s^{(t)}$ oraz $s^{(t+1)}$, dla którego $s^{(t)}$ stanowi kontekst). Nawet przy pełnej znajomości algorytmu usunięcie znaku z długiego tekstu wymaga modyfikacji **ok. 25% tokenów lub więcej** (w trybie prywatnym jeszcze więcej).

![Krzywe ROC dla detekcji znaku wodnego poddanego atakowi podmiany fragmentów T5-Large dla różnych budżetów edycji](/docs/assets/llm-watermark/04-t5-attack.png)

*Rysunek 5 z artykułu. Atak podmiany fragmentów modelem T5-Large (Sekcja 7.1) na miękki znak ($\gamma = 0{,}5$, $\delta = 2{,}0$, próbkowanie wielomianowe). Przy budżecie $\varepsilon = 0{,}1$ AUC spada jedynie o 0,01; silniejsze osłabienie wymaga $\varepsilon \ge 0{,}3$ kosztem ponad 3-krotnego wzrostu perpleksji (z 6,3 do 21,2).*

**Inne analizowane ataki i obrona (Dodatek B.1):**
- **Parafrazowanie (ręczne lub przez inny LLM):** skuteczne przy dużym budżecie zmian, lecz wymaga silnego modelu lub pracy człowieka; już kilka niezmienionych zdań w dłuższym tekście może wystarczyć do wykrycia.
- **Ataki tokenizacyjne, homoglificzne i znaków zerowej szerokości:** podmiana liter na podobnie wyglądające znaki Unicode (np. cyrylicę) lub wstawienie niewidocznych znaków rozbija tokenizację BPE. Obrona: **kanonikalizacja i normalizacja wejścia** przed detekcją.
- **Ataki generatywne (np. *Emoji Attack* Goodside'a):** proszenie modelu o wstawianie emoji po każdym słowie i usunięcie ich po generacji randomizuje kontekst $s^{(t-1)}$. Obrona: uczenie modelu odmawiania takich instrukcji (RLHF / *instruction tuning*).
- **Problem powtarzalnego tekstu:** ponieważ zielona lista zależy deterministycznie od poprzedniego tokenu, wielokrotne powtórzenie tego samego bigramu (np. `Barack Obama`) zawsze daje ten sam wynik (zielony lub czerwony), co może zawyżać liczbę fałszywych alarmów w tekście ludzkim albo obniżać czułość. **Rozwiązanie z Dodatku B.1:** wydłużenie kontekstu $h$ albo **deduplikacja $n$-gramów** — zliczanie każdej unikalnej pary $(s^{(t-1)}, s^{(t)})$ tylko raz.

---

## 7. Implementacja w repozytorium i demonstracja

Implementacja w [llm_watermark.py](../../api/transformers/llm_watermark.py) realizuje miękki znak wodny z Algorytmu 2 w oparciu o `LogitsProcessor` z biblioteki Hugging Face `transformers`:

1. **`_GreenlistLogitsProcessor`:**
   - W każdym kroku dekodowania pobiera ostatni wygenerowany token (`input_ids[:, -1]`, czyli kontekst $h = 1$).
   - Wyznacza zieloną listę na CPU przez `torch.Generator` z ziarnem `key * previous_token % (2**64 - 1)` i wybiera pierwsze `greenlist_size = int(gamma * vocab_size)` indeksów z `torch.randperm(vocab_size)`.
   - Dodaje premię `delta` do logitów tokenów z zielonej listy przed próbkowaniem (`do_sample=True`).
2. **`LLMWatermarkTransformer`:**
   - Domyślne parametry: `watermark_key = 15485863`, `gamma = 0.5`, `delta = 2.0`, `z_threshold = 4.0`.
   - Rzeczywisty udział `self._gamma = greenlist_size / vocab_size` uwzględnia zaokrąglenie rozmiaru listy.
   - Metoda `detect(media)` **nie wymaga załadowanego modelu** (`model=None`, wystarczą `tokenizer` i `vocab_size`). Przyjmuje zarówno surowy tekst (`str`), jak i gotową sekwencję ID tokenów (`Sequence[int]`).
   - Zgodnie z zaleceniem z Dodatku B.1 detektor stosuje **deduplikację bigramów** (`pairs = set(zip(token_ids, token_ids[1:]))`), grupuje tokeny po kontekście `previous_token`, aby wyliczać każdą zieloną listę tylko raz, po czym zwraca `tokens_scored`, `green_tokens`, `green_fraction`, `z_score` i jednostronne `p_value = 0.5 * math.erfc(z_score / math.sqrt(2))`.

**Wyniki demonstracji z [llm_watermark_colab.ipynb](../../notebooks/llm_watermark_colab.ipynb)** (`Qwen/Qwen3-0.6B`, `gamma = 0.5`, `delta = 2.0`, `z_threshold = 4.0`, `max_new_tokens = 160`, ten sam prompt i seed `2026`; detektor utworzony bez wag modelu):

| Tryb generacji | Wykryto | Ocenione bigramy | Zielone | Udział zielonych | `z_score` | `p_value` |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| Bez watermarku | Nie | 119 | 57 | 0,479 | −0,46 | 0,677 |
| Z watermarkiem | **Tak** | 90 | 72 | **0,800** | **5,69** | **$6{,}27\times 10^{-9}$** |

**Uwaga praktyczna:** przy przekazywaniu samego zdekodowanego tekstu (`str`) detektor nie zna ostatniego tokenu promptu (pomija pierwszy wygenerowany token jako cel), a ponowna tokenizacja wklejonego tekstu może miejscami nieznacznie różnić się od ID z chwili generacji; przekazanie listy `token_ids` eliminuje różnice tokenizacji. W obecnej implementacji detektor nie wykonuje też osobnej kanonikalizacji homoglifów ani normalizacji białych znaków — w środowisku produkcyjnym warto dodać ją przed wywołaniem `detect()`.
