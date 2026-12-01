# Presentation script: training, quantization, inference engine

About 4 minutes, roughly 2 per section. Lines in [brackets] are cues, not to be read.

## 1. Training and quantization (about 2 min)

[Slide: the network, 784 → 32 → 10]

Our network is small on purpose. It takes a 28 by 28 image, so 784 pixels, has one hidden layer of 32 neurons, and ten outputs, one per digit. We trained it in Python with PyTorch on MNIST, ten epochs, nothing exotic.

The interesting part is what the Z80 cannot do. It has no multiplication instruction, no floating point, and our board has only 32 KB of RAM. So we made two choices.

The first is binarization: every pixel becomes 0 or 1, on if it is brighter than half. Almost all the work is in the first layer, about 25,000 weights. With pixels that are 0 or 1, "pixel times weight" becomes "add the weight if the pixel is on". So the biggest layer needs no multiplications at all.

The second is quantization. A float takes 4 bytes, so layer 1 alone would be about 100 KB, three times our RAM. We store every weight as an 8-bit integer instead: in each layer the largest weight becomes 127, and all the others are scaled by the same factor and rounded. Now all the weights take about 25 KB, and they fit.

[Slide: the rescaling, × 0.0488 ≈ × 204,643 / 2²²]

There is one catch. Layer 1 produces big sums, but layer 2 expects small values, so in between we have to scale them back to 0–127. That means multiplying by 0.0488, a decimal number. We replace it with an integer multiplication followed by a shift, which only moves bits. Same result, integers only.

And the accuracy barely moved: 96.01% for the float network, 95.96% for the integer one, and they give the same answer on 99.67% of the test images.

## 2. Inference engine (about 2 min)

[Slide: laptop → serial → Z80, ROM 8 KB, RAM 32 KB]

Now, how does the Z80 run this? It has no operating system, so no Python. We wrote the engine in C and compiled it for the Z80 with z88dk. The firmware is about 4 KB and sits in the ROM. The weights do not fit there, so the laptop sends them into RAM when the board starts. As a bonus, retraining does not mean reprogramming the chip.

[Slide: the three steps]

For each digit the engine does three things.

One: for each of the 32 hidden neurons, it goes through the 784 pixels and adds the weight of every lit pixel. A typical digit has about 105 lit pixels, so that is around 3,400 additions.

Two: it rescales the 32 results with the multiply-and-shift I just showed you.

Three: it computes the ten output scores. Here we really need multiplications, 320 of them. The compiler turns each one into a call to a small routine that multiplies with shifts and additions, like long multiplication on paper. It is slow, but these are about 350 multiplications against 25,000 pixel checks, so we accepted it. The answer is just the output with the highest score.

[Slide: Python reference vs Z80, 105/105 identical]

How do we know it is correct? We wrote the same integer network in Python and compared. On 105 test cases the Z80 gives exactly the same results, not just the final digit but every value in between.

One digit takes about 4.6 million clock cycles. On our board, at 3.69 MHz, that is about a second and a quarter.

[Hand over to Federico: communication with the Z80 and the interface]

## Numbers for questions

- Pixel on: brightness above 0.5 (byte ≥ 128). Training: Adam, learning rate 0.001, batch 64, 10 epochs.
- Weight scale per layer: s = max|W| / 127, weight = round(W / s), clipped to ±127. Biases are 32-bit integers.
- Hidden rescaling: × 0.0488 ≈ × 204,643 / 2²², rounded, capped at 127. The hidden-output scale comes from the largest value seen on the training set.
- Multiplications per digit: 320 in layer 2 (16-bit) and 32 in the rescaling (32-bit), through z88dk's shift-and-add routines.
- Weights: 25,581 bytes. Cycles: 4.1 to 5.5 million on 100 test digits.
- Test cases: 100 MNIST images and 5 edge cases (all black, all white, only the first pixel, only the last pixel, and the image that pushes one hidden neuron to its overflow limit), on both the emulator build and the board ROM.
