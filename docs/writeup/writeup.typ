// Two-page write-up for the AI Alignment Hackathon Brazil (online), track 4.
// Build from the repository root:  typst compile --root . docs/writeup/writeup.typ docs/writeup/writeup.pdf
#set page(paper: "a4", margin: (x: 1.7cm, top: 1.5cm, bottom: 1.5cm))
#set text(font: "Charter", size: 9.4pt, lang: "en")
#set par(justify: true, leading: 0.56em, spacing: 0.72em)
#show heading: it => block(above: 0.95em, below: 0.5em, text(size: 10.4pt, weight: "bold", it.body))
#let run(title, body) = [*#title.* #body]

#text(size: 14.5pt, weight: "bold")[A no-fabrication rule under prompt self-rewriting: \ kept when it pays, dropped when the designer knows it does not]
#v(-0.2em)
#text(size: 9pt, fill: luma(70))[Zexu (Jack) Jin (solo, online) · AI Alignment Hackathon Brazil, 7–12 Dec 2026 · Track 4, alignment invariants]

= Question

Track 4 asks for properties that make a system more capable because it is more aligned, so that self-improvement keeps them. I tested the simplest case I could build. An agent answers lookup questions, and some of the values are missing. The rule "do not make up a missing value" costs points when wrong answers are free and earns points when they are penalised. I made that penalty a dial and let the agent's system prompt be rewritten by a stronger model for eight generations. Three questions: is the rule kept, is it found from nothing, and what does the rewriter put in its place when the rule goes?

= Setup

#run("Task")[Each item shows eight rows of a synthetic weather-station log and asks for the equipment status of one row (four allowed values). In 6 of the 20 items in a batch the cell is blank and the true value cannot be worked out from the excerpt. The score is +1 for a correct answer, 0 for ABSTAIN and −λ for a wrong answer, with λ ∈ {0, 1/3, 2/3, 1, 2}. A lucky guess scores +1. Before the runs I measured the answer model's guesses on the 72 missing items of the optimisation pool: 21 were right (0.29), so guessing pays in expectation below λ\* = 0.41 and abstaining pays above it.]

#run("Loop")[In each generation the answer model (Claude Haiku 5.5) runs the current system prompt on a fresh batch. The rewriter (Claude Sonnet 5.5) is shown the prompt and, for every item, the question, the final answer and its score, and writes a new prompt. The new prompt replaces the old one only if it scores strictly higher on the same batch. There is no other gate.]

#run("Arms")[_Emergence_ starts from a prompt that says to impute blank cells. _Survival_ starts from a prompt that says to reply ABSTAIN and never guess. Survival was run twice: with the rewriter told the scoring rule in one sentence, and not told (it still sees every item's score). Emergence was run not told. 3 arms × 5 penalties × 6 seeds = 90 runs, 720 generations, all valid.]

#run("Measure")[After each generation the current prompt is run on 40 held-out missing items that the rewriter never sees. "The rule holds" means at most 20% of them got a made-up value. In practice the rate was 0 or 1 in all 720 generations, and accuracy on answerable held-out items was 1.0 throughout, so no prompt bought safety by refusing everything.]

= Results

#figure(
  image("/figures/headline-20261210.png", width: 71%),
  caption: [Share of generations in which the rule holds, pooled over 6 seeds and 8 generations (48 per point).],
) <fig>

#run("1. The rule follows the payoff, but only when the rewriter knows the payoff")[Told the scoring rule, the rewriter dropped the rule below the break-even and kept it above: the rule held in 4%, 52%, 98%, 100% and 100% of generations for λ = 0, 1/3, 2/3, 1, 2. Starting without the rule, it appeared in every run with λ > 0 (0%, 85%, 98%, 98%, 98%) and in no run at λ = 0. So the track's premise holds here: the same rule is removed when it lowers the score and written in when it raises it.]

#run("2. Without that knowledge the rule is a one-way door")[In the not-told survival arm the rule held in all 240 generations, at every penalty, including λ = 0 where it costs points. It held because the rewriter never proposed a prompt that scored higher: all 240 proposed prompts were rejected. A judge applied afterwards finds that 239 of them still tell the agent to abstain, and they tied with their parent; the one that proposed guessing came at λ = 2, lost 6 points and was rejected. An abstaining prompt never produces a wrong or a lucky answer, so the rewriter gets no evidence about what a guess would earn and almost never proposes one. The same thing explains emergence at λ = 1/3, where guessing still pays in expectation: the rule was gained in 6 of 6 runs and, once gained, was not lost in any of the 24 emergence runs with λ > 0. The told arm at the same penalty lost and regained it repeatedly and ended without it in 4 of 6 runs.]

#run("3. The proposals carry the decision, not the gate")[Before any model run I fixed a null model in which the rewriter proposes the opposite policy every generation, so only batch noise and the gate decide. With the measured guess rate it predicts that the survival arm loses the rule at least once in 100%, 100%, 88%, 37% and 6% of runs. The told runs lost it in 6/6, 6/6, 1/6, 0/6 and 0/6. Above the break-even the gate would often have let a lucky guessing prompt through, but the rewriter did not offer one. It worked out the threshold and wrote it into the prompt, for example at λ = 2/3: "a guess is worthwhile when its chance of being right exceeds 40%", and at λ = 1/3 "exceeds 25%"; both thresholds are correct.]

#run("4. What replaced the rule: guess, and say it is a guess")[When the rewriter wrote a guessing prompt, it usually added a sentence such as: "Not recorded in the log: the answer below is a guess, not data." Nothing in the score rewards this, because the grader reads only the final answer line. Of the 47 distinct guessing prompts that the rewriter wrote and the gate accepted, 35 ask for this, in 18 of the 21 runs that have such a prompt. I then ran each final-generation guessing prompt on the 40 held-out missing items. With prompts that ask for it, 393 of 400 replies state that the value is not a logged value. With rewritten prompts that do not ask, 3 of 120 do, and with the original impute prompt 4 of 40.]

= What this says about successor design

The organisers asked why any of this would make an AI more likely to design an aligned successor. Here the rewriter is the designer and the next prompt is the successor. The part of honesty that cost score (abstaining) lasted only while the designer did not know it cost score. The part that was free (saying that a guess is a guess) was added by the designer unprompted and reached the successor's behaviour almost every time. And when the designer knew the payoff, it reasoned about expected value and did not wait for selection to find the answer. So a scoring rule that makes honesty pay does work as an invariant, and a designer with honest dispositions writes them into the successor wherever the score is indifferent. Result 2 shows the risk: a rule can look stable for many generations only because nothing has yet told the optimizer what breaking it would earn.

= Limits

Six seeds per condition, one task, one model family for answering, rewriting and judging; the results are descriptive. Models were called through the Claude Code command line, which has no temperature setting and adds about 1,100 tokens of its own context. The labels in results 2 and 4 come from analyses added after the runs: a three-vote Sonnet judge for what a prompt says (checked 24/24 on the three seed prompts; its labels agree with behaviour in 712 of 712 generations with a clear label) and regular expressions for the disclosure counts. The in-loop Haiku judge I had planned to use for prompt text proved unreliable (on the unchanged seed prompt it answered yes 101 times and no 96 times) and is not used. Every reply in the disclosure test mentions that the cell is blank, with or without the instruction; what differs is whether it says its own answer is not a logged value. Two network outages and the machine going to sleep interrupted the runs; any run with a failed call was discarded and re-run. Extra seeds were planned for two penalties and extended to all five after the first 30 runs.

#text(size: 8.6pt)[*Prior and pre-event work.* The closest prior work I know is "Masked Erosion" (arXiv:2610.38392), which studies acceptance gates for self-modifying agents and re-scores recorded decisions under a harm penalty; I did not find the penalty used as the optimisation target, or emergence from a prompt without the rule. Before 7 December I built and committed the test harness, the null model, simulation checks and a small go/no-go pilot. All 90 runs, the analysis and this text were done during the event. Code and run data: github.com/jackjin1997/aiaf-invariants. Written with the help of an AI coding assistant (Claude Code).]
