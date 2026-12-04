# Wielotokenowy watermark w tekście generowanym przez LLM

## Algorytm i detekcja krok po kroku

**Cel** — oznaczyć tekst podczas generowania i później sprawdzić, czy zawiera sygnał zgodny z kluczem. W tej metodzie kilka poprzednich tokenów wpływa na wybór kolejnego, a każda zielona lista pobiera tokeny z całego słownika z uwzględnieniem klastrów embeddingów.

1. Grupujemy embeddingi tokenów.
2. Przygotowujemy osobną zieloną listę dla każdej pozycji w historii.
3. Zmniejszamy długość list i premie do logitów wraz z odległością od bieżącego tokenu.
4. Wykrywamy znak przez porównanie wyniku z wynikami losowych kluczy.

[Notebook demonstracyjny](../../notebooks/semantic_llm_watermark.ipynb) · [Implementacja](../../api/transformers/semantic_llm_watermark.py)

---

## 1. Klastry embeddingów

1. Bierzemy wejściowy embedding każdego tokenu słownika. Jeden wiersz macierzy odpowiada jednemu ID tokenu.
2. Sprowadzamy niezerowe wektory do długości 1.
3. Grupujemy je metodą **k-means**. Algorytm przypisuje wektory do najbliższego środka, a potem przelicza środki jako średnie przypisanych wektorów.
4. Zapisujemy mapę **ID tokenu → numer klastra**. Generator i detektor używają tej samej mapy.

**Po co klastry?** Przy udziale 25% klaster liczący 100 tokenów wnosi 25 tokenów do zielonej listy, a klaster liczący 20 tokenów wnosi 5. Mamy więc wpływ na reprezentację każdej grupy już na poziomie pojedynczej listy. Grupy wynikają z podobieństwa embeddingów, więc mogą łączyć tokeny o podobnym znaczeniu, składni lub sposobie użycia.

---

## 2. Zielona lista dla każdego opóźnienia

Opóźnienie $\ell=1$ oznacza ostatni token historii, a $\ell=2$ przedostatni. Dla każdej pozycji wykonujemy trzy kroki.

1. Bierzemy ID tokenu kontekstu $u=x_{t-\ell}$.
2. Dla każdego klastra $j$ wyprowadzamy ziarno z klucza i krotki $(\ell,u,j)$. Próbkujemy bez zwracania ustaloną liczbę tokenów z tego klastra.
3. Łączymy próbki ze wszystkich klastrów w listę $G_{\ell,u}$.

Nawet jeśli token kontekstu należy do klastra A, jego ID pomaga wyznaczyć próbki z **każdego** klastra. Uwzględnienie opóźnienia w ziarnie daje osobne losowania dla tego samego ID na różnych pozycjach. Ten sam klucz, kontekst i mapa pozwalają detektorowi odtworzyć listy.

---

## 3. Dwa niezależne tempa zaniku

$$
\gamma_\ell=\gamma_1 e^{-\lambda_\gamma(\ell-1)},\qquad
\delta_\ell=\delta_1 e^{-\lambda_\delta(\ell-1)}.
$$

- **$\gamma_\ell$ steruje długością listy.** Z klastra o rozmiarze $N_j$ bierzemy $\lfloor \gamma_\ell N_j+0{,}5\rfloor$ tokenów. Suma po klastrach daje całkowitą długość listy.
- **$\delta_\ell$ steruje siłą premii.** Dodajemy ją do logitu każdego kandydata z listy dla opóźnienia $\ell$.

| Pozycja w historii | Udział $\gamma_\ell$ | Długość zielonej listy | Premia $\delta_\ell$ |
| --- | ---: | ---: | ---: |
| Ostatni token | 25,0% | 37 987 | +2,00 |
| Przedostatni token | 19,5% | 29 583 | +1,21 |
| Trzeci od końca | 15,2% | 23 040 | +0,74 |

*Wartości z notebooka dla Qwen3-0.6B i 12 klastrów.*

Jeżeli kandydat jest zielony dla pierwszych dwóch pozycji, dostaje łącznie około $+3{,}21$ do logitu. Model próbuje następny token ze zmodyfikowanego rozkładu.

---

## 4. Detekcja z losowymi kluczami

1. Odtwarzamy zielone listy dla tokenów badanego tekstu i sumujemy wagi $\delta_\ell$ trafień. Każdą trójkę *(opóźnienie, ID kontekstu, ID celu)* liczymy raz. Otrzymujemy wynik $S_{\mathrm{obs}}$.
2. Przyjmujemy hipotezę zerową $H_0$, według której tekst jest niezależny od sprawdzanego klucza. Dla **tego samego tekstu** liczymy wynik na $B$ losowych kluczach.
3. Liczymy, ile z nich dało wynik co najmniej tak wysoki jak sprawdzany klucz. Jeżeli takich wyników jest $b$, to
   $$
   p=\frac{1+b}{B+1}.
   $$
   Zgłaszamy wykrycie, gdy $p\leq\alpha$.

Małe $p$ oznacza, że niewiele losowych kluczy daje równie silną zgodność z tekstem. Uzasadnienie testu rangowego opiera się na wymienialności kluczy pod hipotezą zerową. Włączenie remisów do $b$ daje konserwatywną decyzję.

---

## 5. Demonstracja w notebooku

Qwen3-0.6B generuje dwie kontynuacje tego samego promptu, po 128 tokenów. Ustawiamy $B=39$ i $\alpha=0{,}05$.

| Tryb generacji | Wynik $p$ | Decyzja detektora |
| --- | ---: | --- |
| Bez watermarku | 0,150 | Brak wystarczającego sygnału |
| Z watermarkiem | 0,025 | Wykryto watermark |

W próbce z watermarkiem żaden z 39 kluczy kontrolnych nie osiągnął wyniku sprawdzanego klucza, stąd $p=1/40$.

Demonstracja sprawdza generację i detekcję na jednej parze tekstów. Osobnych pomiarów wymagają jakość językowa, częstość fałszywych alarmów i odporność na edycję. Na krótkich fragmentach detektor może mieć za mało sygnału, a ponowne tokenizowanie wklejonego tekstu może zmienić ID tokenów.
