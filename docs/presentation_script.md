# Presentation script: training, quantization, inference engine

About 4 minutes, roughly 2 per section. No slides: lines in [brackets] say what to write on the whiteboard or show on the board, and are not read. Notes in (parentheses) are for me.

## 1. Training and quantization (about 2 min)

[Whiteboard: draw 784 → 32 → 10]

**Our network is small on purpose**. It takes a 28 by 28 image, so 784 pixels, has one hidden layer of 32 neurons, and ten outputs, one per digit. We trained it in Python with PyTorch on MNIST, ten epochs, nothing exotic.

**The interesting part is what the Z80 cannot do**. It has no multiplication instruction, no floating point, and our board has only 32 KB of RAM. So we made two choices.

**The first is binarization**: every pixel becomes 0 or 1, on if it is brighter than half. Almost all the work is in the first layer, about 25,000 weights. With pixels that are 0 or 1, "pixel times weight" becomes "add the weight if the pixel is on". So the biggest layer needs no multiplications at all.

**The second is quantization**. A float takes 4 bytes, so layer 1 alone would be about 100 KB, three times our RAM. We store every weight as an 8-bit integer instead: in each layer the largest weight becomes 127, and all the others are scaled by the same factor and rounded. Now all the weights take about 25 KB, and they fit.

**Where do the weights go?**
Right after training, we save all of the quantized weights so that they can be used and loaded in the later steps.


(Se c'è tempo: qui la versione precisa alla lavagna, sezione 1b, al posto del paragrafo seguente. Sennò tienila per le domande, che quasi sicuramente farà.)

[Whiteboard: × 0.0488 ≈ × 204,643 / 2²²]

**There is one catch**. Layer 1 produces big sums, but layer 2 expects small values, so in between we have to scale them back to 0–127. That means multiplying by 0.0488, a decimal number. We replace it with an integer multiplication followed by a shift, which only moves bits. Same result, integers only.

**And the accuracy barely moved**: 96.01% for the float network, 95.96% for the integer one, and they give the same answer on 99.67% of the test images.

## 1b. On the whiteboard: how every number is scaled (2–3 min more)

[Whiteboard: write the float network first]

```
x ∈ {0,1}^784            the binarized image
h = ReLU(W1·x + b1)      W1: 32×784   b1: 32
y = W2·h + b2            W2: 10×32    b2: 10
digit = argmax(y)
```

The idea is always the same: every real number r is written as a scale times an integer, r ≈ s · q. The Z80 only stores and uses the integer q; the scale s stays in Python. (scrivi in grande: r ≈ s · q)

**Input x.** The pixels are already 0 or 1, so they are integers already. Nothing to do. (scala 1)

**W1.** s1 = max|W1| / 127 = 0.0101, and W1q = round(W1 / s1), an 8-bit integer between −127 and 127. The largest weight becomes ±127, all the others shrink in proportion. (Una sola scala per tutto il layer, "per-layer". Simmetrica: lo zero resta esattamente zero. −128 non si usa perché non ha un corrispondente positivo.)

**b1.** The bias is added to the sum of the W1q, which is counted in units of s1, so the bias must be in the same units: b1q = round(b1 / s1). (Si possono sommare solo numeri nella stessa "unità di misura".) The Z80 then computes acc1 = W1q·x + b1q, which is the true value W1·x + b1 divided by s1. b1q is stored in 32 bits because it is added to a 32-bit accumulator. (I valori veri di b1q stanno tra −27 e 45; a 32 bit costano 128 byte in tutto.)

**ReLU.** It works directly on the integer, max(acc1, 0), because dividing by a positive scale does not change the sign. (ReLU(a / s1) = ReLU(a) / s1 se s1 > 0.)

**Hidden values h.** The hidden values must be 8-bit too, but for a different reason than the weights. The weights are 8-bit to fit in memory. There are only 32 hidden values, so memory is not the issue: they are 8-bit so that layer 2 multiplies 8 bits by 8 bits, and every product fits in 16 bits, at most 127 × 127 = 16,129. (acc1 è già un intero, ma grande: fino a 6,965. Usarlo direttamente vorrebbe dire moltiplicazioni a 32 bit, molto più lente sullo Z80.)

To put h on 8 bits we need its scale, and for that we need its range. For the weights the range is easy: they are fixed numbers in the model, we just take the largest. The hidden values are not written anywhere: they depend on the image, so we can only see their range by running images through the network. That is calibration. We passed the whole training set through layer 1, forward only, and took the largest hidden value, h_max = 26.3. Its scale is s_h = h_max / 127 = 0.207. (Non è addestramento: nessun peso cambia, è solo una misura. Training set e non test set, così il test resta mai visto.)

(Se chiede perché non il massimo teorico: esiste, 6,965 × s1 ≈ 70.4, quando sono accesi tutti i pixel con peso positivo. Ma le cifre vere non ci arrivano mai: il passo sarebbe 0.55 invece di 0.207, circa 2.7 volte più grossolano, e gran parte dei valori 0–127 resterebbe inutilizzata.)

We want h_q = round(h / s_h). Since h = s1 · acc1, that is h_q = round(acc1 · s1 / s_h) = round(acc1 · M), with M = s1 / s_h = 0.0488. The result is capped at 127, in case a new image goes beyond h_max. (h_q è un byte senza segno, uint8, con valori 0–127: mai negativo per la ReLU. 127 e non 255 è una scelta, non un obbligo: stessa scala simmetrica dei pesi. Anche con 255 il prodotto starebbe in 16 bit, 127 × 255 = 32,385 < 32,767, e avremmo il doppio della risoluzione, ma non serviva.)

**M0 and shift.** 0.0488 is not an integer, so we write it as a fraction with a power of two at the bottom: M ≈ M0 / 2²², with M0 = 204,643. Dividing by 2²² just shifts the bits 22 places to the right, so the Z80 computes h_q = (acc1 · M0 + 2²¹) >> 22. (2²¹ è metà di 2²²: serve ad arrotondare invece di troncare. Errore relativo su M: circa 2 su un milione.) Why 22? A bigger shift gives a bigger M0, so more precision, but acc1 · M0 must fit in 32 bits, below 2³¹, about 2.1 billion. The largest acc1 possible is 6,965, when every pixel with a positive weight is lit: 6,965 × 204,643 is about 1.4 billion, so it fits. With 23 it would be 2.9 billion, an overflow. So 22 is the largest safe shift, and Python picks it automatically. (Uno dei 105 test case è proprio l'immagine che porta un neurone a 6,965.)

**W2.** Same as W1: s2 = max|W2| / 127 = 0.0111, W2q = round(W2 / s2), 8-bit.

**b2.** Now each term W2q · h_q has two scaled factors, so the sum is in units of s2 · s_h, and the bias goes into those units: b2q = round(b2 / (s2 · s_h)). Then acc2 is the true score y divided by s2 · s_h. (Stesso principio di b1: la stessa unità di misura della somma. b2q sta tra −101 e 99, anche lui a 32 bit.)

**Output.** acc2 is the true score multiplied by a positive constant, about 433, so the largest score is still the largest: argmax(acc2) = argmax(y). We never need to convert back to decimals. (Per questo dopo il layer 2 non serve un altro M0 e shift.)

[Whiteboard: leave this summary up]

```
W1q = round(W1 / s1)           s1  = max|W1| / 127 = 0.0101    int8
b1q = round(b1 / s1)                                           int32
h_q = min(127, (acc1·M0 + 2²¹) >> 22)     M = s1/s_h ≈ M0 / 2²² int8
W2q = round(W2 / s2)           s2  = max|W2| / 127 = 0.0111    int8
b2q = round(b2 / (s2·s_h))     s_h = h_max / 127   = 0.207     int32
digit = argmax(acc2)
```
**Summary: the two networks side by side**

| Step | Float network (training, PyTorch) | Integer network (Z80) | Link between them |
|---|---|---|---|
| Input | x ∈ {0,1}^784 | x ∈ {0,1}^784, the same | scale 1 |
| Layer 1 weights | W1, float32 | W1q = round(W1 / s1), int8 | W1 ≈ s1 · W1q |
| Layer 1 bias | b1, float32 | b1q = round(b1 / s1), int32 | b1 ≈ s1 · b1q |
| Layer 1 sum | acc1 = W1·x + b1 | acc1q = W1q·x + b1q, int32 | acc1 ≈ s1 · acc1q |
| ReLU | h = ReLU(acc1) | ReLU(acc1q) = max(acc1q, 0) | same sign, because s1 > 0 |
| Rescale | (none) | h_q = min(127, (ReLU(acc1q) · M0 + 2²¹) >> 22), uint8 | h ≈ s_h · h_q, with M = s1 / s_h ≈ M0 / 2²² |
| Layer 2 weights | W2, float32 | W2q = round(W2 / s2), int8 | W2 ≈ s2 · W2q |
| Layer 2 bias | b2, float32 | b2q = round(b2 / (s2 · s_h)), int32 | b2 ≈ s2 · s_h · b2q |
| Layer 2 sum | acc2 = W2·h + b2 | acc2q = W2q·h_q + b2q, int32 | acc2 ≈ s2 · s_h · acc2q |
| Output | digit = argmax(acc2) | digit = argmax(acc2q) | same winner, because s2 · s_h > 0 |

Scales: s1 = max|W1| / 127 = 0.0101, s2 = max|W2| / 127 = 0.0111, s_h = h_max / 127 = 0.207, M0 = 204,643, shift = 22.

(Regola unica: ogni intero è il valore reale diviso per la sua scala. Il suffisso q indica la versione intera; nel codice e nei test vector acc1q e acc2q si chiamano semplicemente acc1 e acc2.)

## 2. Inference engine (about 2 min)

[Point at the board: the EEPROM and the RAM chip]

**Now, how does the Z80 run this?** It has no operating system, and the 32KB of ROM and RAM can't fit the intepreters for python or pytorch. We wrote the engine in C and compiled it for the Z80 with z88dk, the z80 developer kit for C and assembly. The firmware is about 4 KB and sits in this ROM. The weights are not in the ROM: the laptop sends them into this RAM when the board starts (but federico will explain that later), so retraining does not mean reprogramming the chip.

The C engine never sees a decimal number. The weights it receives are the integer ones from the table: they were quantized once, in Python, right after training. The only thing the Z80 computes for each image is the rescaling of the hidden values, h_q. (Pipeline: train.py addestra in float → quantize.py quantizza una volta → export.py scrive weights.bin → il laptop lo carica nella RAM. Anche la binarizzazione dell'immagine la fa il laptop, prima di inviarla.)

[Whiteboard: 1. add  2. rescale  3. multiply-add, argmax]

**For each digit the engine does three things.**

**One**: for each of the 32 hidden neurons, it goes through the 784 pixels and adds the weight of every lit pixel. A typical digit has about 105 lit pixels, so that is around 3,400 additions.

**Two**: it **rescales** the 32 results with the multiply-and-shift I just showed you.

**Three**: it computes the ten output scores. Here we really need multiplications, 320 of them. The compiler turns each one into a call to a small routine that multiplies with shifts and additions, like long multiplication on paper. It is slow, but these are about 350 multiplications against 25,000 pixel checks, so we accepted it. The answer is just the output with the highest score.



How do we know it is correct? We wrote the same integer network in Python and compared. On 105 test cases, in the emulator (and on this board), the Z80 gives exactly the same results, not just the final digit but every value in between.

One digit takes about 4.6 million clock cycles. On this board, at 3.69 MHz, that is about a second and a quarter.

[Hand over to Federico: communication with the Z80 and the interface]

## Likely questions

- **Why one scale per layer, not one per neuron?** Simpler: a single M0 and shift for the whole layer, instead of 32. The loss is already only 0.05 points.
- **Why not quantization-aware training?** Quantizing after training lost only 0.05 points, so it was not needed.
- **Did binarization cost accuracy?** We trained on binarized images from the start, so the 96.01% already includes it.
- **Why quantize the hidden values?** Not for memory (only 32 of them), but for speed: 8-bit × 8-bit products fit in 16 bits.
- **Why calibrate s_h on data?** The range of the hidden values depends on the input, so it cannot be read from the model. The theoretical maximum (about 70.4) is never reached by real digits and would make the steps 2.7 times coarser.
- **What if a hidden value goes above 127?** It is capped at 127. That only happens for an image that produces a larger hidden value than any training image; on the 10,000 test images it never happens.
- **How many test images change answer?** 0.33%: 33 of the 10,000.
- **Why are biases 32-bit?** They are added to 32-bit sums, in the units of those sums. It costs 168 bytes in total.
- **Why 16-bit multiplications in layer 2 and 32-bit in the rescaling?** An 8-bit weight times a value from 0 to 127 fits in 16 bits; acc1 · M0 needs 32.
- **Memory:** W1q 25,088 bytes + W2q 320 + b1q 128 + b2q 40 + M0 and shift 5 = 25,581 bytes.
- **Training:** Adam, learning rate 0.001, batch 64, 10 epochs. A pixel is on when its brightness is above 0.5 (byte ≥ 128).
- **Multiplications per digit:** 320 in layer 2 and 32 in the rescaling, through z88dk's shift-and-add routines.
- **Cycles:** 4.1 to 5.5 million on 100 test digits.
- **Why does the report say 7.37 MHz and 0.6 s?** It was written before the board was built. We mounted a 3.69 MHz oscillator, so the board runs at half that speed (about 1.25 s per digit) and the serial line at 57,600 baud. The firmware did not change: it does not depend on the clock. (Il report dice anche ROM da 8 KB: la nostra EEPROM AT28C256 è da 32 KB.)
- **Test cases:** 100 MNIST images and 5 edge cases (all black, all white, only the first pixel, only the last pixel, and the image that pushes one hidden neuron to 6,965), passing in the emulator and on the board.



Schema per me e per le domande: cosa calcola lo Z80, passo per passo, con i bit.)

```
x                784 pixels, 0 or 1 (1 bit used, 8 stored)
  │
  │  LAYER 1, for each of 32 neurons:
  │    acc1 = b1q                    b1q: 32 bits
  │    for each lit pixel:
  │      acc1 = acc1 + W1q           W1q: 8 bits (signed) → widened to 32, added byte by byte
  ▼
acc1             32 values, 32 bits (−7,275 … 6,965)
  │
  │  ReLU:      max(acc1, 0)                          32 bits
  │  RESCALE:   (acc1 × M0 + 2²¹) >> 22               M0: 32 bits, product: 32 bits
  │  CAP:       min(…, 127)
  ▼
h_q              32 values, 8 bits (unsigned, 0 … 127)
  │
  │  LAYER 2, for each of 10 outputs:
  │    acc2 = b2q                    b2q: 32 bits
  │    for each of the 32 h_q:
  │      p = W2q × h_q               W2q: 8 bits × h_q: 8 bits → p: 16 bits (≤ 16,129)
  │      acc2 = acc2 + p             p widened to 32
  ▼
acc2             10 scores, 32 bits (−92,149 … 53,277 worst case)
  │
  │  ARGMAX: index of the largest score
  ▼
digit            0 … 9
```

**First layer** (for each of the 32 neurons)
- acc1 **starts at** b1q (32 bits): the bias is the starting value of the sum, not added at the end.
- 784 checks: is the pixel lit? 784 × 32 = 25,088 checks in total.
- Only for lit pixels: acc1 += W1q, an 8-bit weight added into the 32-bit sum. About 105 lit pixels per image, so about 3,400 additions in total, not 25,088.
- → acc1 (32 bits) → ReLU(acc1)

**Between the layers** (rescale)
- (ReLU(acc1) · M0 + 2²¹) >> 22, computed in **32 bits**
- → capped at 127 → **h_q, 8 bits** (0 to 127). Only the intermediate result is 32-bit.

**Second layer** (for each of the 10 outputs)
- acc2 **starts at** b2q (32 bits).
- 32 products: W2q (8 bits) × h_q (8 bits) = a **16-bit** result, at most 127 × 127 = 16,129. 10 × 32 = 320 products in total.
- Each product is added into the 32-bit sum.
- → acc2 (32 bits)

**Output**
- digit = argmax(acc2): the largest of the 10 scores.

| Value | Bits |
|---|---|
| x (pixels) | 1 used (0 or 1), stored in 8 |
| W1q, W2q | 8, signed |
| b1q, b2q, acc1, acc2 | 32 |
| acc1 · M0 (rescale) | 32 |
| h_q | 8, unsigned (0–127) |
| W2q × h_q (product) | 16 |

(Perché 32 bit per somme e bias: acc2 nel caso peggiore va da −92,149 a 53,277, oltre i 16 bit (±32,767); acc1 da solo starebbe in 16 bit, da −7,275 a 6,965, ma poi va moltiplicato per M0. I bias vivono dentro la somma, nella sua unità: 42 bias × 4 byte = 168 byte. Lo Z80 somma 32 bit un byte alla volta con il riporto, ADD e poi ADC: lo genera il compilatore, senza chiamate di libreria.)