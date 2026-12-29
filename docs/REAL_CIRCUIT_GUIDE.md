# Real circuit test guide

**Status: not done yet.** This is the plan. Do not describe it as finished until you have readings.

**Safety:** use only a signal generator at about 1 V. Never connect this circuit to mains power or to medical equipment.

## Parts
100 Ω resistor, 10 mH inductor, 100 nF capacitor, 10 Ω resistor (to sense current), a breadboard, a signal generator and a two-channel oscilloscope.

## Steps
1. Measure every part, including the inductor's own resistance.
2. Connect in series: generator, R, L, C, 10 Ω, ground.
3. At 1, 2, 3, 4, 5, 6, 8 and 12 kHz, measure to ground: the input, the point where L meets C, and the top of the 10 Ω resistor.
4. Enter everything on the **Real circuit check** page and download the comparison.
5. Swap one part for a clearly different value. Take readings again.
6. Open **Investigate**, choose **My own readings**, and enter the original design values as the healthy circuit. Add the 10 Ω and the inductor's resistance to R.
   For the output voltage there, use the voltage across C alone (output minus sense on the oscilloscope's math channel).
7. Note whether the AI finds the part you changed. **Report the result even if it is wrong.**

## What to write down
Date, place, instruments, part values, all readings, the AI's answer, the true change, and anything that did not match.
