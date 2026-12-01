# Presentation script: training, quantization, inference engine

About 4 minutes, roughly 2 per section. No slides: lines in [brackets] say what to write on the whiteboard or show on the board, and are not read. Notes in (parentheses) are for me.

## 1. Training and quantization (about 2 min)

[Whiteboard: draw 784 → 32 → 10]

Our network is small on purpose. It takes a 28 by 28 image, so 784 pixels, has one hidden layer of 32 neurons, and ten outputs, one per digit. We trained it in Python with PyTorch on MNIST, ten epochs, nothing exotic.

The interesting part is what the Z80 cannot do. It has no multiplication instruction, no floating point, and our board has only 32 KB of RAM. So we made two choices.

The first is binarization: every pixel becomes 0 or 1, on if it is brighter than half. Almost all the work is in the first layer, about 25,000 weights. With pixels that are 0 or 1, "pixel times weight" becomes "add the weight if the pixel is on". So the biggest layer needs no multiplications at all.

The second is quantization. A float takes 4 bytes, so layer 1 alone would be about 100 KB, three times our RAM. We store every weight as an 8-bit integer instead: in each layer the largest weight becomes 127, and all the others are scaled by the same factor and rounded. Now all the weights take about 25 KB, and they fit.

(Se c'è tempo: qui la versione precisa alla lavagna, sezione 1b, al posto del paragrafo seguente. Sennò tienila per le domande, che quasi sicuramente farà.)

[Whiteboard: × 0.0488 ≈ × 204,643 / 2²²]

There is one catch. Layer 1 produces big sums, but layer 2 expects small values, so in between we have to scale them back to 0–127. That means multiplying by 0.0488, a decimal number. We replace it with an integer multiplication followed by a shift, which only moves bits. Same result, integers only.

And the accuracy barely moved: 96.01% for the float network, 95.96% for the integer one, and they give the same answer on 99.67% of the test images.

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

**Hidden values h.** These are not weights, they are what the neurons produce, so we cannot read their range from the model: we measured it. We passed the whole training set through layer 1 and took the largest hidden value, h_max = 26.3. Its scale is s_h = h_max / 127 = 0.207. (Si chiama calibrazione. Training set e non test set, così il test resta mai visto.) We want h_q = round(h / s_h). Since h = s1 · acc1, that is h_q = round(acc1 · s1 / s_h) = round(acc1 · M), with M = s1 / s_h = 0.0488. The result is capped at 127, in case a new image goes beyond h_max. (h_q sta tra 0 e 127, mai negativo per la ReLU. 127 e non 255: così ogni prodotto del layer 2 sta in 16 bit, 127 × 127 = 16,129.)

**M0 and shift.** 0.0488 is not an integer, so we write it as a fraction with a power of two at the bottom: M ≈ M0 / 2²², with M0 = 204,643. Dividing by 2²² just shifts the bits 22 places to the right, so the Z80 computes h_q = (acc1 · M0 + 2²¹) >> 22. (2²¹ è metà di 2²²: serve ad arrotondare invece di troncare. Errore relativo su M: circa 2 su un milione.) Why 22? A bigger shift gives a bigger M0, so more precision, but acc1 · M0 must fit in 32 bits, below 2³¹, about 2.1 billion. The largest acc1 possible is 6,965, when every pixel with a positive weight is lit: 6,965 × 204,643 is about 1.4 billion, so it fits. With 23 it would be 2.9 billion, an overflow. So 22 is the largest safe shift, and Python picks it automatically. (Uno dei 105 test case è proprio l'immagine che porta un neurone a 6,965.)

**W2.** Same as W1: s2 = max|W2| / 127 = 0.0111, W2q = round(W2 / s2), 8-bit.

**b2.** Now each term W2q · h_q has two scaled factors, so the sum is in units of s2 · s_h, and the bias goes into those units: b2q = round(b2 / (s2 · s_h)). Then acc2 is the true score y divided by s2 · s_h. (Stesso principio di b1: la stessa unità di misura della somma. b2q sta tra −101 e 99, anche lui a 32 bit.)

**Output.** acc2 is the true score multiplied by a positive constant, about 433, so the largest score is still the largest: argmax(acc2) = argmax(y). We never need to convert back to decimals. (Per questo dopo il layer 2 non serve un altro M0 e shift.)

[Whiteboard: leave this summary up]

```
W1q = round(W1 / s1)           s1  = max|W1| / 127 = 0.0101    int8
b1q = round(b1 / s1)                                           int32
h_q = min(127, (acc1·M0 + 2²¹) >> 22)     M = s1/s_h ≈ M0 / 2²²
W2q = round(W2 / s2)           s2  = max|W2| / 127 = 0.0111    int8
b2q = round(b2 / (s2·s_h))     s_h = h_max / 127   = 0.207     int32
digit = argmax(acc2)
```

## 2. Inference engine (about 2 min)

[Point at the board: the EEPROM and the RAM chip]

Now, how does the Z80 run this? It has no operating system, so no Python. We wrote the engine in C and compiled it for the Z80 with z88dk. The firmware is about 4 KB and sits in this ROM. The weights are not in the ROM: the laptop sends them into this RAM when the board starts, so retraining does not mean reprogramming the chip.

[Whiteboard: 1. add  2. rescale  3. multiply-add, argmax]

For each digit the engine does three things.

One: for each of the 32 hidden neurons, it goes through the 784 pixels and adds the weight of every lit pixel. A typical digit has about 105 lit pixels, so that is around 3,400 additions.

Two: it rescales the 32 results with the multiply-and-shift I just showed you.

Three: it computes the ten output scores. Here we really need multiplications, 320 of them. The compiler turns each one into a call to a small routine that multiplies with shifts and additions, like long multiplication on paper. It is slow, but these are about 350 multiplications against 25,000 pixel checks, so we accepted it. The answer is just the output with the highest score.

How do we know it is correct? We wrote the same integer network in Python and compared. On 105 test cases, in the emulator and on this board, the Z80 gives exactly the same results, not just the final digit but every value in between.

One digit takes about 4.6 million clock cycles. On this board, at 3.69 MHz, that is about a second and a quarter.

[Hand over to Federico: communication with the Z80 and the interface]

## Likely questions

- **Why one scale per layer, not one per neuron?** Simpler: a single M0 and shift for the whole layer, instead of 32. The loss is already only 0.05 points.
- **Why not quantization-aware training?** Quantizing after training lost only 0.05 points, so it was not needed.
- **Did binarization cost accuracy?** We trained on binarized images from the start, so the 96.01% already includes it.
- **What if a hidden value goes above 127?** It is capped at 127. That only happens for an image that produces a larger hidden value than any training image.
- **How many test images change answer?** 0.33%: 33 of the 10,000.
- **Why are biases 32-bit?** They are added to 32-bit sums, in the units of those sums. It costs 168 bytes in total.
- **Why 16-bit multiplications in layer 2 and 32-bit in the rescaling?** An 8-bit weight times a value from 0 to 127 fits in 16 bits; acc1 · M0 needs 32.
- **Memory:** W1q 25,088 bytes + W2q 320 + b1q 128 + b2q 40 + M0 and shift 5 = 25,581 bytes.
- **Training:** Adam, learning rate 0.001, batch 64, 10 epochs. A pixel is on when its brightness is above 0.5 (byte ≥ 128).
- **Multiplications per digit:** 320 in layer 2 and 32 in the rescaling, through z88dk's shift-and-add routines.
- **Cycles:** 4.1 to 5.5 million on 100 test digits.
- **Why does the report say 7.37 MHz and 0.6 s?** It was written before the board was built. We mounted a 3.69 MHz oscillator, so the board runs at half that speed (about 1.25 s per digit) and the serial line at 57,600 baud. The firmware did not change: it does not depend on the clock. (Il report dice anche ROM da 8 KB: la nostra EEPROM AT28C256 è da 32 KB.)
- **Test cases:** 100 MNIST images and 5 edge cases (all black, all white, only the first pixel, only the last pixel, and the image that pushes one hidden neuron to 6,965), passing in the emulator and on the board.
