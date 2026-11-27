# Real notebooks: per flaw type

Labels: one labeller, every flaw type marked per notebook (`data/real/labelling_guide.md`); 29 audited notebooks re-labelled + 92 new. Code only. Unclear labels are left out of that type; n.a. counts as not present. 95% bootstrap intervals over notebooks.

## all

| model | notebooks run | answered | micro F1 [95% CI] | micro precision | micro recall | any-flaw agreement |
|---|---|---|---|---|---|---|
| Fixed rules (no model) | 121 | 121 | 41% [32%–50%] | 47% | 36% | 69% |
| Untrained Qwen3-4B | 121 | 120 | 43% [36%–50%] | 41% | 46% | 71% |
| Claude Sonnet 5.5, prompted | 121 | 121 | 65% [56%–72%] | 80% | 54% | 87% |
| GRPO v6 | 121 | 121 | 32% [25%–39%] | 27% | 40% | 65% |
| GRPO v7a | 121 | 120 | 34% [26%–42%] | 39% | 30% | 60% |
| GRPO v7b | 121 | 120 | 38% [30%–47%] | 47% | 33% | 58% |
| SFT v7 (ours) | 121 | 121 | 45% [37%–53%] | 47% | 43% | 71% |

F1 per type (all; positives in brackets):

| model | costs missing | same bar fill | lookahead shift | fwd label overlap | shuffled cv | full sample fit | in sample report | hindsight universe | publication lag |
|---|---|---|---|---|---|---|---|---|---|
| Fixed rules (no model) | 57% (P 60%, R 55%; 56) | 13% (P 100%, R 7%; 14) | 22% (P 17%, R 33%; 3) | 0% (P –, R 0%; 2) | 80% (P 67%, R 100%; 2) | 26% (P 15%, R 100%; 4) | 52% (P 67%, R 43%; 14) | 11% (P 100%, R 6%; 34) | – (P –, R –; 0) |
| Untrained Qwen3-4B | 68% (P 58%, R 80%; 56) | 12% (P 11%, R 14%; 14) | 0% (P 0%, R 0%; 3) | 0% (P 0%, R 0%; 2) | 67% (P 100%, R 50%; 2) | 21% (P 13%, R 50%; 4) | 46% (P 50%, R 43%; 14) | 15% (P 60%, R 9%; 34) | 0% (P 0%, R –; 0) |
| Claude Sonnet 5.5, prompted | 84% (P 90%, R 79%; 56) | 27% (P 38%, R 21%; 14) | 0% (P 0%, R 0%; 3) | 0% (P –, R 0%; 2) | 100% (P 100%, R 100%; 2) | 57% (P 67%, R 50%; 4) | 76% (P 73%, R 79%; 14) | 37% (P 89%, R 24%; 34) | – (P –, R –; 0) |
| GRPO v6 | 53% (P 56%, R 50%; 56) | 22% (P 15%, R 43%; 14) | 0% (P 0%, R 0%; 3) | 67% (P 100%, R 50%; 2) | 0% (P 0%, R 0%; 2) | 32% (P 20%, R 75%; 4) | 59% (P 50%, R 71%; 14) | 13% (P 15%, R 12%; 34) | 0% (P 0%, R –; 0) |
| GRPO v7a | 52% (P 65%, R 43%; 56) | 20% (P 15%, R 29%; 14) | 0% (P 0%, R 0%; 3) | 0% (P 0%, R 0%; 2) | 67% (P 100%, R 50%; 2) | 20% (P 17%, R 25%; 4) | 40% (P 45%, R 36%; 14) | 19% (P 50%, R 12%; 34) | 0% (P 0%, R –; 0) |
| GRPO v7b | 61% (P 74%, R 52%; 56) | 27% (P 20%, R 43%; 14) | 29% (P 25%, R 33%; 3) | 0% (P 0%, R 0%; 2) | 67% (P 100%, R 50%; 2) | 0% (P –, R 0%; 4) | 40% (P 67%, R 29%; 14) | 5% (P 25%, R 3%; 34) | 0% (P 0%, R –; 0) |
| SFT v7 (ours) | 72% (P 78%, R 68%; 56) | 33% (P 22%, R 64%; 14) | 25% (P 20%, R 33%; 3) | 0% (P –, R 0%; 2) | 67% (P 100%, R 50%; 2) | 0% (P 0%, R 0%; 4) | 42% (P 50%, R 36%; 14) | 9% (P 22%, R 6%; 34) | 0% (P 0%, R –; 0) |

Paired difference in micro F1, SFT v7 (ours) minus each model on the same notebooks:

| vs | notebooks | difference [95% CI] |
|---|---|---|
| Fixed rules (no model) | 121 | +4 pts [-7, +15] P(>0)=0.75 |
| Untrained Qwen3-4B | 121 | +2 pts [-7, +10] P(>0)=0.67 |
| Claude Sonnet 5.5, prompted | 121 | -19 pts [-31, -8] P(>0)=0.00 |
| GRPO v6 | 121 | +13 pts [+3, +22] P(>0)=0.99 |
| GRPO v7a | 121 | +11 pts [+2, +21] P(>0)=0.99 |
| GRPO v7b | 121 | +7 pts [-1, +15] P(>0)=0.95 |

## trading

| model | notebooks run | answered | micro F1 [95% CI] | micro precision | micro recall | any-flaw agreement |
|---|---|---|---|---|---|---|
| Fixed rules (no model) | 80 | 80 | 43% [33%–53%] | 57% | 35% | 71% |
| Untrained Qwen3-4B | 80 | 79 | 47% [39%–54%] | 48% | 46% | 75% |
| Claude Sonnet 5.5, prompted | 80 | 80 | 68% [60%–75%] | 88% | 55% | 90% |
| GRPO v6 | 80 | 80 | 40% [32%–47%] | 39% | 40% | 88% |
| GRPO v7a | 80 | 79 | 36% [27%–45%] | 43% | 31% | 54% |
| GRPO v7b | 80 | 79 | 42% [33%–51%] | 58% | 33% | 54% |
| SFT v7 (ours) | 80 | 80 | 48% [40%–55%] | 52% | 44% | 69% |

F1 per type (trading; positives in brackets):

| model | costs missing | same bar fill | lookahead shift | fwd label overlap | shuffled cv | full sample fit | in sample report | hindsight universe | publication lag |
|---|---|---|---|---|---|---|---|---|---|
| Fixed rules (no model) | 64% (P 76%, R 55%; 56) | 13% (P 100%, R 7%; 14) | 0% (P 0%, R 0%; 2) | 0% (P –, R 0%; 2) | 100% (P 100%, R 100%; 1) | 19% (P 11%, R 100%; 2) | 57% (P 86%, R 43%; 14) | 11% (P 100%, R 6%; 33) | – (P –, R –; 0) |
| Untrained Qwen3-4B | 78% (P 75%, R 80%; 56) | 13% (P 12%, R 14%; 14) | 0% (P 0%, R 0%; 2) | 0% (P –, R 0%; 2) | 0% (P –, R 0%; 1) | 12% (P 7%, R 50%; 2) | 46% (P 50%, R 43%; 14) | 16% (P 75%, R 9%; 33) | 0% (P 0%, R –; 0) |
| Claude Sonnet 5.5, prompted | 85% (P 94%, R 79%; 56) | 32% (P 60%, R 21%; 14) | 0% (P 0%, R 0%; 2) | 0% (P –, R 0%; 2) | 100% (P 100%, R 100%; 1) | 50% (P 50%, R 50%; 2) | 85% (P 92%, R 79%; 14) | 38% (P 89%, R 24%; 33) | – (P –, R –; 0) |
| GRPO v6 | 62% (P 80%, R 50%; 56) | 31% (P 24%, R 43%; 14) | 0% (P 0%, R 0%; 2) | 67% (P 100%, R 50%; 2) | 0% (P 0%, R 0%; 1) | 22% (P 14%, R 50%; 2) | 65% (P 59%, R 71%; 14) | 17% (P 31%, R 12%; 33) | 0% (P 0%, R –; 0) |
| GRPO v7a | 53% (P 71%, R 43%; 56) | 21% (P 17%, R 29%; 14) | 0% (P 0%, R 0%; 2) | 0% (P 0%, R 0%; 2) | 0% (P –, R 0%; 1) | 29% (P 20%, R 50%; 2) | 40% (P 45%, R 36%; 14) | 20% (P 57%, R 12%; 33) | 0% (P 0%, R –; 0) |
| GRPO v7b | 65% (P 88%, R 52%; 56) | 33% (P 27%, R 43%; 14) | 40% (P 33%, R 50%; 2) | 0% (P –, R 0%; 2) | 0% (P –, R 0%; 1) | 0% (P –, R 0%; 2) | 40% (P 67%, R 29%; 14) | 6% (P 33%, R 3%; 33) | 0% (P 0%, R –; 0) |
| SFT v7 (ours) | 75% (P 83%, R 68%; 56) | 38% (P 26%, R 64%; 14) | 0% (P 0%, R 0%; 2) | 0% (P –, R 0%; 2) | 0% (P –, R 0%; 1) | 0% (P 0%, R 0%; 2) | 43% (P 56%, R 36%; 14) | 10% (P 33%, R 6%; 33) | 0% (P 0%, R –; 0) |

Paired difference in micro F1, SFT v7 (ours) minus each model on the same notebooks:

| vs | notebooks | difference [95% CI] |
|---|---|---|
| Fixed rules (no model) | 80 | +5 pts [-8, +17] P(>0)=0.75 |
| Untrained Qwen3-4B | 80 | +1 pts [-8, +10] P(>0)=0.57 |
| Claude Sonnet 5.5, prompted | 80 | -20 pts [-32, -8] P(>0)=0.00 |
| GRPO v6 | 80 | +8 pts [-2, +18] P(>0)=0.93 |
| GRPO v7a | 80 | +12 pts [+2, +22] P(>0)=0.99 |
| GRPO v7b | 80 | +6 pts [-3, +14] P(>0)=0.89 |

## new 92

| model | notebooks run | answered | micro F1 [95% CI] | micro precision | micro recall | any-flaw agreement |
|---|---|---|---|---|---|---|
| Fixed rules (no model) | 92 | 92 | 40% [29%–51%] | 42% | 38% | 70% |
| Untrained Qwen3-4B | 92 | 92 | 45% [36%–53%] | 40% | 52% | 70% |
| Claude Sonnet 5.5, prompted | 92 | 92 | 65% [54%–75%] | 75% | 57% | 89% |
| GRPO v6 | 92 | 92 | 28% [20%–37%] | 22% | 41% | 57% |
| GRPO v7a | 92 | 91 | 37% [26%–47%] | 39% | 35% | 65% |
| GRPO v7b | 92 | 91 | 39% [29%–49%] | 44% | 36% | 62% |
| SFT v7 (ours) | 92 | 92 | 43% [34%–52%] | 44% | 42% | 73% |

F1 per type (new 92; positives in brackets):

| model | costs missing | same bar fill | lookahead shift | fwd label overlap | shuffled cv | full sample fit | in sample report | hindsight universe | publication lag |
|---|---|---|---|---|---|---|---|---|---|
| Fixed rules (no model) | 57% (P 58%, R 56%; 39) | 0% (P –, R 0%; 7) | 25% (P 20%, R 33%; 3) | 0% (P –, R 0%; 1) | 67% (P 50%, R 100%; 1) | 17% (P 9%, R 100%; 2) | 46% (P 60%, R 38%; 8) | 18% (P 100%, R 10%; 20) | – (P –, R –; 0) |
| Untrained Qwen3-4B | 65% (P 54%, R 79%; 39) | 18% (P 13%, R 29%; 7) | 0% (P 0%, R 0%; 3) | 0% (P 0%, R 0%; 1) | 100% (P 100%, R 100%; 1) | 17% (P 10%, R 50%; 2) | 50% (P 50%, R 50%; 8) | 24% (P 60%, R 15%; 20) | 0% (P 0%, R –; 0) |
| Claude Sonnet 5.5, prompted | 83% (P 86%, R 79%; 39) | 0% (P 0%, R 0%; 7) | 0% (P 0%, R 0%; 3) | 0% (P –, R 0%; 1) | 100% (P 100%, R 100%; 1) | 50% (P 50%, R 50%; 2) | 78% (P 70%, R 88%; 8) | 46% (P 100%, R 30%; 20) | – (P –, R –; 0) |
| GRPO v6 | 51% (P 50%, R 51%; 39) | 15% (P 9%, R 43%; 7) | 0% (P 0%, R 0%; 3) | 100% (P 100%, R 100%; 1) | 0% (P –, R 0%; 1) | 17% (P 10%, R 50%; 2) | 60% (P 50%, R 75%; 8) | 9% (P 8%, R 10%; 20) | 0% (P 0%, R –; 0) |
| GRPO v7a | 57% (P 68%, R 49%; 39) | 17% (P 12%, R 29%; 7) | 0% (P 0%, R 0%; 3) | 0% (P 0%, R 0%; 1) | 100% (P 100%, R 100%; 1) | 25% (P 17%, R 50%; 2) | 31% (P 40%, R 25%; 8) | 23% (P 50%, R 15%; 20) | 0% (P 0%, R –; 0) |
| GRPO v7b | 60% (P 71%, R 51%; 39) | 28% (P 18%, R 57%; 7) | 33% (P 33%, R 33%; 3) | 0% (P 0%, R 0%; 1) | 100% (P 100%, R 100%; 1) | 0% (P –, R 0%; 2) | 36% (P 67%, R 25%; 8) | 8% (P 25%, R 5%; 20) | 0% (P 0%, R –; 0) |
| SFT v7 (ours) | 71% (P 76%, R 67%; 39) | 29% (P 19%, R 71%; 7) | 33% (P 33%, R 33%; 3) | 0% (P –, R 0%; 1) | 100% (P 100%, R 100%; 1) | 0% (P –, R 0%; 2) | 0% (P 0%, R 0%; 8) | 7% (P 12%, R 5%; 20) | 0% (P 0%, R –; 0) |

Paired difference in micro F1, SFT v7 (ours) minus each model on the same notebooks:

| vs | notebooks | difference [95% CI] |
|---|---|---|
| Fixed rules (no model) | 92 | +3 pts [-11, +15] P(>0)=0.66 |
| Untrained Qwen3-4B | 92 | -2 pts [-13, +8] P(>0)=0.34 |
| Claude Sonnet 5.5, prompted | 92 | -22 pts [-35, -8] P(>0)=0.00 |
| GRPO v6 | 92 | +14 pts [+3, +26] P(>0)=0.99 |
| GRPO v7a | 92 | +6 pts [-5, +17] P(>0)=0.86 |
| GRPO v7b | 92 | +3 pts [-6, +13] P(>0)=0.74 |

## audited 29

| model | notebooks run | answered | micro F1 [95% CI] | micro precision | micro recall | any-flaw agreement |
|---|---|---|---|---|---|---|
| Fixed rules (no model) | 29 | 29 | 43% [28%–59%] | 62% | 33% | 66% |
| Untrained Qwen3-4B | 29 | 28 | 39% [27%–51%] | 44% | 35% | 76% |
| Claude Sonnet 5.5, prompted | 29 | 29 | 64% [51%–75%] | 89% | 50% | 79% |
| GRPO v6 | 29 | 29 | 41% [28%–54%] | 43% | 40% | 93% |
| GRPO v7a | 29 | 29 | 29% [15%–42%] | 41% | 23% | 45% |
| GRPO v7b | 29 | 29 | 36% [19%–52%] | 54% | 27% | 45% |
| SFT v7 (ours) | 29 | 29 | 49% [35%–63%] | 54% | 46% | 66% |

F1 per type (audited 29; positives in brackets):

| model | costs missing | same bar fill | lookahead shift | fwd label overlap | shuffled cv | full sample fit | in sample report | hindsight universe | publication lag |
|---|---|---|---|---|---|---|---|---|---|
| Fixed rules (no model) | 58% (P 64%, R 53%; 17) | 25% (P 100%, R 14%; 7) | 0% (P 0%, R –; 0) | 0% (P –, R 0%; 1) | 100% (P 100%, R 100%; 1) | 57% (P 40%, R 100%; 2) | 60% (P 75%, R 50%; 6) | 0% (P –, R 0%; 14) | – (P –, R –; 0) |
| Untrained Qwen3-4B | 76% (P 70%, R 82%; 17) | 0% (P 0%, R 0%; 7) | 0% (P 0%, R –; 0) | 0% (P –, R 0%; 1) | 0% (P –, R 0%; 1) | 29% (P 20%, R 50%; 2) | 40% (P 50%, R 33%; 6) | 0% (P –, R 0%; 14) | – (P –, R –; 0) |
| Claude Sonnet 5.5, prompted | 87% (P 100%, R 76%; 17) | 55% (P 75%, R 43%; 7) | – (P –, R –; 0) | 0% (P –, R 0%; 1) | 100% (P 100%, R 100%; 1) | 67% (P 100%, R 50%; 2) | 73% (P 80%, R 67%; 6) | 24% (P 67%, R 14%; 14) | – (P –, R –; 0) |
| GRPO v6 | 59% (P 80%, R 47%; 17) | 43% (P 43%, R 43%; 7) | 0% (P 0%, R –; 0) | 0% (P –, R 0%; 1) | 0% (P 0%, R 0%; 1) | 57% (P 40%, R 100%; 2) | 57% (P 50%, R 67%; 6) | 24% (P 67%, R 14%; 14) | 0% (P 0%, R –; 0) |
| GRPO v7a | 38% (P 56%, R 29%; 17) | 25% (P 22%, R 29%; 7) | 0% (P 0%, R –; 0) | 0% (P –, R 0%; 1) | 0% (P –, R 0%; 1) | 0% (P –, R 0%; 2) | 50% (P 50%, R 50%; 6) | 12% (P 50%, R 7%; 14) | – (P –, R –; 0) |
| GRPO v7b | 64% (P 82%, R 53%; 17) | 27% (P 25%, R 29%; 7) | 0% (P 0%, R –; 0) | 0% (P –, R 0%; 1) | 0% (P –, R 0%; 1) | 0% (P –, R 0%; 2) | 44% (P 67%, R 33%; 6) | 0% (P –, R 0%; 14) | 0% (P 0%, R –; 0) |
| SFT v7 (ours) | 75% (P 80%, R 71%; 17) | 38% (P 29%, R 57%; 7) | 0% (P 0%, R –; 0) | 0% (P –, R 0%; 1) | 0% (P –, R 0%; 1) | 0% (P 0%, R 0%; 2) | 77% (P 71%, R 83%; 6) | 13% (P 100%, R 7%; 14) | – (P –, R –; 0) |

Paired difference in micro F1, SFT v7 (ours) minus each model on the same notebooks:

| vs | notebooks | difference [95% CI] |
|---|---|---|
| Fixed rules (no model) | 29 | +6 pts [-15, +27] P(>0)=0.70 |
| Untrained Qwen3-4B | 29 | +10 pts [-2, +23] P(>0)=0.94 |
| Claude Sonnet 5.5, prompted | 29 | -15 pts [-35, +6] P(>0)=0.09 |
| GRPO v6 | 29 | +8 pts [-7, +24] P(>0)=0.85 |
| GRPO v7a | 29 | +20 pts [+4, +38] P(>0)=1.00 |
| GRPO v7b | 29 | +13 pts [+1, +30] P(>0)=0.99 |

