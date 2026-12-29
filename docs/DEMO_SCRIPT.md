# Demonstration script (about 4 minutes)

## 1. Opening (20 s)
"Hospital equipment fails, and different broken parts can cause the same symptom. Our AI works out which test will prove the real cause. We diagnose equipment
electronics, not patients."

## 2. Guided demo (90 s)
Press **Start the guided demo**, then **Next** through the steps. The case is fixed, so it is the same every time.
- Readings 1 and 2: the best guess is wrong both times. Say: "A tool that stops here replaces the wrong part."
- Reading 3: the AI switches from voltage to **current**. Say: "More voltage tests could never have settled this. The AI knew that."
- Repair: replacing one part would not fix the unit. Replacing both would.
- Check: fresh readings confirm the repair. A person still has to approve it.

## 3. Beat the AI (60 s)
Let the judge play the **Starter** level. The AI plays the same unit after they answer. If the judge wins, congratulate them: a lucky guess can win, and the app shows
whether the answer was actually proven.

## 4. Your tools (20 s)
Untick everything except voltage, show the blind spots, then tick **Current**.

## 5. Benchmark (30 s)
Show the comparison, then the section on reading the numbers with care.

## Likely questions
- **Is it real AI?** Yes: probabilistic reasoning and decision-making. It is not a chatbot, so it cannot make up a diagnosis.
- **What is new?** Not the mathematics. Our contribution is a working tool that shows which test will prove a fault, and which faults your tools can never prove.
- **Does it work on real hospital equipment?** Not tested. The case is simulated. The next step is a real circuit on a bench.
- **Can it approve equipment for use?** No. A technician must sign, and hospital safety tests are still required.
- **Is the game fair?** Same unit, same first reading, same tests and same noise. The AI never sees the hidden fault.
- **What if both a short and a drift happen together?** Not covered. If the readings fit nothing, the app says so.
