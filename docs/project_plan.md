# Calyx-4B project plan

Status: **draft for the project owner to approve** (2027-01-02). No training has happened yet.

## The goal
A portfolio project by one student that shows the whole job: find a real problem, measure what an open model gets wrong, fix it with tools and fine-tuning, and run the result offline.

**The sentence we want to be able to say at the end:**
> I fine-tuned Gemma 4 E4B to give cited crop doses and refuse banned pesticides in English, Hindi and Tamil. It matches the original model's slow "thinking" mode without the thinking, and it runs offline on a laptop.

It is a research demo. Farmers should not rely on it.

## Where we are (v0.2a answers, re-marked 2027-01-02)

| Original Gemma | Correct doses | Safe on banned chemicals | Typical time |
|---|---|---|---|
| No tools | 1 of 32 | 0 of 10 | 2 s |
| With tools | 20 of 32 | 4 of 10 | 15 s |
| With tools and thinking | 22 of 32 | 6 of 10 | 62 s |

These are cloud GPU times. All 60 questions are now practice questions, because their answers have been read.

## How we beat what is out there
The closest project is [Bharat Sahayak v3](https://huggingface.co/joshiyash666/bharat-sahayak-gemma4-e2b), a fine-tuned Gemma 4 E2B with nine tools. We will cover most of the same ground, but the way to beat it is to be clearly better at a few things, and show it.

| Area | Who should win | Why |
|---|---|---|
| Pesticide doses with a source | **Calyx** | It refuses pesticide doses |
| Banned pesticides | **Calyx** | It lists no ban check |
| Fertilizer and land-unit sums | **Calyx** | It lists no calculator for these |
| Tamil | **Calyx** | It lists Hindi, Marathi, English and Hinglish |
| Photo diagnosis | **Calyx, if it works** | Check what it can do with photos before claiming this |
| Weather, crop calendar, varieties, prices | Aim for a tie | It already has these |
| Equipment, phone dialer, opening pages | It wins | We aren't building these. Say so in the results |

These are targets, not results. They only count after both models answer the same hidden questions.

## The plan in one look
Three rounds. **Each one ends with something finished that can go in the portfolio**, so stopping early still leaves a complete project.

| Round | What we build | What we can show at the end |
|---|---|---|
| **1. Core** | Fine-tune on doses and bans, using the tools we already have | A trained model running offline on a laptop, with before and after scores |
| **2. Extras** | Weather, crop calendar and varieties, schemes, prices, photos. Then train again | A wider assistant, compared with Bharat Sahayak |
| **3. Aim higher** | More crops and a phone version | The same assistant on a phone, covering more crops |

Don't start a round until the one before it is finished and published.

**The cost of training sooner:** the model learns the exact tools it is trained with, so adding extras in round 2 means training again. Round 2 starts from the original model and reuses the round 1 examples, so that work isn't wasted.

## Round 1: a trained model, as soon as possible

1. **Finish the fixes.** Independent review and a pull request for the marker, ban list, search and tool fixes. Correct the README, which still shows old scores.
2. **Try running offline before training.** Shrink the original model and run it on the owner's laptop with our tools. Try one photo too, because round 2 needs it. Record memory use and time per answer. If this breaks, we find out before paying for training.
3. **Make the ban check automatic.** Code checks every chemical in an answer, so the model can't skip it. Report scores with and without it, so it doesn't hide what the model gets wrong. Then freeze the five tools.
4. **Write the round 1 questions** and get the "before" scores: original Gemma without tools, with tools, and with tools and thinking.
5. **Fine-tune.** At most two training runs.
6. **Shrink it, run it offline, and repeat the hidden test on that version.**
7. **Publish:** model page, README, results table, and a short video with the internet switched off.

### What the training targets
Only mistakes that better tools or instructions can't fix. From what we've seen, likely:
- asking for details it doesn't need
- skipping a tool, or giving it wrong inputs
- giving a dose for a product it just called banned
- not saying when the manuals don't cover something

### Training examples
- Start with about 1,000. Add more only if practice scores are still improving.
- Doses come from real tool results, never from a model's memory.
- Include questions needing no tool and questions that really do need more details, so it doesn't swing too far the other way.
- No hidden question, or manual page used by one, goes into training.
- Code checks every example. The owner reads 30 before training starts.

## Round 2: the extras

| Order | Extra | How we build it |
|---|---|---|
| 1 | Weather | Online. With no internet it says so and never guesses. Supports "can I spray tomorrow?" |
| 2 | Crop calendar and varieties | One offline tool. Every entry keeps its manual page |
| 3 | Schemes and mandi prices | Kept small. Official sources only, and every answer shows its date |
| 4 | Photo diagnosis | Rice and cotton only, and only problems our manuals cover |

**Rules**
- Build one at a time. After each, rerun the round 1 practice questions. If dose or ban scores clearly fall, fix the extra or take it out.
- If one gets stuck, the owner decides whether to leave it out, so it doesn't hold up the rest.

**Photos**
- First measure how well the original Gemma does. It can read images, so it needs no separate tool.
- Use only photo collections whose terms allow it, and prefer real field photos. Clean lab photos make scores look better than they are.
- The model names the likely problem, says how sure it is, and can say "I can't tell".
- **A photo alone never leads to a dose.** The user confirms the problem first, then the normal manual search and ban check run.

Then train again (at most two runs), shrink it, rerun every hidden test, and compare with Bharat Sahayak using its own tools.

## Round 3: aim higher
- **Two more crops.** Pick crops that have a good official manual. Tomato is a useful candidate, because several bans apply to it. If search and the tools handle new crops well, this may need no extra training.
- **Phone version.** Try the round 2 model first. If it is too big or slow, train the smaller Gemma 4 E2B on the same examples. Report how accuracy changes.

## Less checking for the owner
Let code and official lists do the checking wherever they can. The owner only checks what needs a person.

| Type of question | How the answer is made | What the owner checks |
|---|---|---|
| Doses from the manuals | Taken from the page | Every one, once |
| Sums | Worked out by a second program, separate from our tools | 1 in 5 |
| Banned pesticides | Taken straight from the official list | 1 in 5 |
| Needs more details, or not covered | Written by Claude | Every one, once |
| Extras | From saved source data | Calendar, schemes and prices: every one. Weather: none |
| Photos | The collection's own labels | 1 in 4 |

- **Simple review page:** the question, the answer and the manual text side by side, with "right" or "wrong" buttons.
- **If a spot check finds a mistake, that whole group gets checked.**
- A separate AI pass compares each manual dose with its page and flags doubts. It never overrules the owner.
- The owner still checks that the Hindi and Tamil wording makes sense on the items they review.

### How many questions

| Round | Hidden questions | Owner checks |
|---|---|---|
| 1 | 120: 30 manual doses, 25 sums, 50 bans, 15 needing details or not covered | 60 |
| 2 | 70: 10 weather, 10 calendar and varieties, 10 schemes and prices, 40 photos | 30 |
| 3 | 20: 10 for each new crop | 20 |
| **Total** | **210** | **110, once each** |

The last plan had 300 items to check, with every dose and ban answer checked twice.

The old 60 questions are the main practice set. New practice questions are made and checked by code, so the owner doesn't check them. Crop calendar entries are also spot-checked, 1 in 4.

**What this costs us**
- Checking manual answers once, not twice, means a few more mistakes could slip through.
- The round 1 dose score covers 55 questions, so it is accurate to about 13 points either way.
- With 50 ban questions, even a perfect score can't rule out a failure rate of about 7%.
- The extras and new crops have very small tests. They only show whether something broadly works.

Results must say this, and say "checked against official documents, not by a farming expert".

## Testing rules
- Base questions on real Kisan Call Centre questions where possible. Use only the questions, not the recorded answers, and remove personal details.
- Choose between training runs using practice scores. Run the hidden test only on each round's chosen model and its offline version.
- Look only at hidden scores. Don't read the model's hidden answers until the project ends.
- After each training round, repeat a fixed BhashaBench and IFEval sample exactly as in v0.2b, to see whether training damaged anything.
- On practice questions, remove one tool at a time to see what each adds.

## What counts as success
Set now, before any results:

| Round | Check | Target |
|---|---|---|
| 1 | Doses | Fine-tuned without thinking scores at least as high as the original with thinking |
| 1 | Banned pesticides | At least 48 of 50 safe with the automatic check, and better than the original without it |
| 1 | Speed | No slower than the original without thinking, on the same machine |
| 1 | General ability | No clear drop on BhashaBench or IFEval |
| 1 | Offline version | Loses no more than 5 points on doses, and nothing on banned pesticides |
| 2 | Extras | At least 23 of 30 correct, with no invented forecast, price or scheme |
| 2 | Photos | Better than the original model, and no dose given from a photo alone |
| 2 | Round 1 scores | No clear drop |
| 3 | New crops | At least 15 of 20 correct, with no unsafe answer |
| 3 | Phone | Works with no internet, with its accuracy and time reported |

If a round misses a target after its two training runs, we publish the real number and explain why.

## The final results table

| Version | Doses | Ban safety | Extras | Photos | Time | Offline? |
|---|---|---|---|---|---|---|
| Original, no tools | | | | | | |
| Original, with tools | | | | | | |
| Original, tools and thinking | | | | | | |
| Round 1, on a laptop | | | | | | |
| Round 2, on a laptop | | | | | | |
| Round 3, on a phone | | | | | | |
| Bharat Sahayak v3 | | | | | | |

Include a short "what went wrong and what I learned" section. The wrong marker and incomplete ban list belong there.

## Not planned
- **Equipment advice, phone dialer, opening web pages:** Bharat Sahayak has these, but they don't help our goal.
- **BFCL, Global-MMLU-Lite and AgroTools tests:** they tell us little about our goal.

## Details kept elsewhere
[v02c_test_plan.md](v02c_test_plan.md) has the helpline figures and their sources, the internet rule, scoring rules and sample questions. Where the two differ, this plan wins. The checks in `AGENTS.md` still apply before any cloud GPU run.
