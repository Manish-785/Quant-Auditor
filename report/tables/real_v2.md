# Real notebooks: per flaw type

Labels: one labeller, every flaw type marked per notebook (`data/real/labelling_guide.md`); 29 audited notebooks re-labelled + 92 new. Code only. Unclear labels are left out of that type; n.a. counts as not present. 95% bootstrap intervals over notebooks.

## all

| model | notebooks run | answered | micro F1 [95% CI] | micro precision | micro recall | any-flaw agreement |
|---|---|---|---|---|---|---|
| Fixed rules (no model) | 121 | 121 | 41% [32%–50%] | 47% | 36% | 69% |
| Untrained Qwen3-4B | 121 | 120 | 43% [36%–50%] | 41% | 46% | 71% |
| Claude Sonnet 5.5, prompted | 121 | 121 | 65% [56%–72%] | 80% | 54% | 87% |
| GRPO v6 (ours) | 121 | 121 | 32% [25%–39%] | 27% | 40% | 65% |

F1 per type (all; positives in brackets):

| model | costs missing | same bar fill | lookahead shift | fwd label overlap | shuffled cv | full sample fit | in sample report | hindsight universe | publication lag |
|---|---|---|---|---|---|---|---|---|---|
| Fixed rules (no model) | 57% (P 60%, R 55%; 56) | 13% (P 100%, R 7%; 14) | 22% (P 17%, R 33%; 3) | 0% (P –, R 0%; 2) | 80% (P 67%, R 100%; 2) | 26% (P 15%, R 100%; 4) | 52% (P 67%, R 43%; 14) | 11% (P 100%, R 6%; 34) | – (P –, R –; 0) |
| Untrained Qwen3-4B | 68% (P 58%, R 80%; 56) | 12% (P 11%, R 14%; 14) | 0% (P 0%, R 0%; 3) | 0% (P 0%, R 0%; 2) | 67% (P 100%, R 50%; 2) | 21% (P 13%, R 50%; 4) | 46% (P 50%, R 43%; 14) | 15% (P 60%, R 9%; 34) | 0% (P 0%, R –; 0) |
| Claude Sonnet 5.5, prompted | 84% (P 90%, R 79%; 56) | 27% (P 38%, R 21%; 14) | 0% (P 0%, R 0%; 3) | 0% (P –, R 0%; 2) | 100% (P 100%, R 100%; 2) | 57% (P 67%, R 50%; 4) | 76% (P 73%, R 79%; 14) | 37% (P 89%, R 24%; 34) | – (P –, R –; 0) |
| GRPO v6 (ours) | 53% (P 56%, R 50%; 56) | 22% (P 15%, R 43%; 14) | 0% (P 0%, R 0%; 3) | 67% (P 100%, R 50%; 2) | 0% (P 0%, R 0%; 2) | 32% (P 20%, R 75%; 4) | 59% (P 50%, R 71%; 14) | 13% (P 15%, R 12%; 34) | 0% (P 0%, R –; 0) |

Paired difference in micro F1, GRPO v6 (ours) minus each model on the same notebooks:

| vs | notebooks | difference [95% CI] |
|---|---|---|
| Fixed rules (no model) | 121 | -9 pts [-18, -0] P(>0)=0.02 |
| Untrained Qwen3-4B | 121 | -11 pts [-19, -3] P(>0)=0.00 |
| Claude Sonnet 5.5, prompted | 121 | -32 pts [-41, -23] P(>0)=0.00 |

## new 92

| model | notebooks run | answered | micro F1 [95% CI] | micro precision | micro recall | any-flaw agreement |
|---|---|---|---|---|---|---|
| Fixed rules (no model) | 92 | 92 | 40% [29%–51%] | 42% | 38% | 70% |
| Untrained Qwen3-4B | 92 | 92 | 45% [36%–53%] | 40% | 52% | 70% |
| Claude Sonnet 5.5, prompted | 92 | 92 | 65% [54%–75%] | 75% | 57% | 89% |
| GRPO v6 (ours) | 92 | 92 | 28% [20%–37%] | 22% | 41% | 57% |

F1 per type (new 92; positives in brackets):

| model | costs missing | same bar fill | lookahead shift | fwd label overlap | shuffled cv | full sample fit | in sample report | hindsight universe | publication lag |
|---|---|---|---|---|---|---|---|---|---|
| Fixed rules (no model) | 57% (P 58%, R 56%; 39) | 0% (P –, R 0%; 7) | 25% (P 20%, R 33%; 3) | 0% (P –, R 0%; 1) | 67% (P 50%, R 100%; 1) | 17% (P 9%, R 100%; 2) | 46% (P 60%, R 38%; 8) | 18% (P 100%, R 10%; 20) | – (P –, R –; 0) |
| Untrained Qwen3-4B | 65% (P 54%, R 79%; 39) | 18% (P 13%, R 29%; 7) | 0% (P 0%, R 0%; 3) | 0% (P 0%, R 0%; 1) | 100% (P 100%, R 100%; 1) | 17% (P 10%, R 50%; 2) | 50% (P 50%, R 50%; 8) | 24% (P 60%, R 15%; 20) | 0% (P 0%, R –; 0) |
| Claude Sonnet 5.5, prompted | 83% (P 86%, R 79%; 39) | 0% (P 0%, R 0%; 7) | 0% (P 0%, R 0%; 3) | 0% (P –, R 0%; 1) | 100% (P 100%, R 100%; 1) | 50% (P 50%, R 50%; 2) | 78% (P 70%, R 88%; 8) | 46% (P 100%, R 30%; 20) | – (P –, R –; 0) |
| GRPO v6 (ours) | 51% (P 50%, R 51%; 39) | 15% (P 9%, R 43%; 7) | 0% (P 0%, R 0%; 3) | 100% (P 100%, R 100%; 1) | 0% (P –, R 0%; 1) | 17% (P 10%, R 50%; 2) | 60% (P 50%, R 75%; 8) | 9% (P 8%, R 10%; 20) | 0% (P 0%, R –; 0) |

Paired difference in micro F1, GRPO v6 (ours) minus each model on the same notebooks:

| vs | notebooks | difference [95% CI] |
|---|---|---|
| Fixed rules (no model) | 92 | -12 pts [-23, -0] P(>0)=0.02 |
| Untrained Qwen3-4B | 92 | -16 pts [-25, -8] P(>0)=0.00 |
| Claude Sonnet 5.5, prompted | 92 | -36 pts [-48, -25] P(>0)=0.00 |

## audited 29

| model | notebooks run | answered | micro F1 [95% CI] | micro precision | micro recall | any-flaw agreement |
|---|---|---|---|---|---|---|
| Fixed rules (no model) | 29 | 29 | 43% [28%–59%] | 62% | 33% | 66% |
| Untrained Qwen3-4B | 29 | 28 | 39% [27%–51%] | 44% | 35% | 76% |
| Claude Sonnet 5.5, prompted | 29 | 29 | 64% [51%–75%] | 89% | 50% | 79% |
| GRPO v6 (ours) | 29 | 29 | 41% [28%–54%] | 43% | 40% | 93% |

F1 per type (audited 29; positives in brackets):

| model | costs missing | same bar fill | lookahead shift | fwd label overlap | shuffled cv | full sample fit | in sample report | hindsight universe | publication lag |
|---|---|---|---|---|---|---|---|---|---|
| Fixed rules (no model) | 58% (P 64%, R 53%; 17) | 25% (P 100%, R 14%; 7) | 0% (P 0%, R –; 0) | 0% (P –, R 0%; 1) | 100% (P 100%, R 100%; 1) | 57% (P 40%, R 100%; 2) | 60% (P 75%, R 50%; 6) | 0% (P –, R 0%; 14) | – (P –, R –; 0) |
| Untrained Qwen3-4B | 76% (P 70%, R 82%; 17) | 0% (P 0%, R 0%; 7) | 0% (P 0%, R –; 0) | 0% (P –, R 0%; 1) | 0% (P –, R 0%; 1) | 29% (P 20%, R 50%; 2) | 40% (P 50%, R 33%; 6) | 0% (P –, R 0%; 14) | – (P –, R –; 0) |
| Claude Sonnet 5.5, prompted | 87% (P 100%, R 76%; 17) | 55% (P 75%, R 43%; 7) | – (P –, R –; 0) | 0% (P –, R 0%; 1) | 100% (P 100%, R 100%; 1) | 67% (P 100%, R 50%; 2) | 73% (P 80%, R 67%; 6) | 24% (P 67%, R 14%; 14) | – (P –, R –; 0) |
| GRPO v6 (ours) | 59% (P 80%, R 47%; 17) | 43% (P 43%, R 43%; 7) | 0% (P 0%, R –; 0) | 0% (P –, R 0%; 1) | 0% (P 0%, R 0%; 1) | 57% (P 40%, R 100%; 2) | 57% (P 50%, R 67%; 6) | 24% (P 67%, R 14%; 14) | 0% (P 0%, R –; 0) |

Paired difference in micro F1, GRPO v6 (ours) minus each model on the same notebooks:

| vs | notebooks | difference [95% CI] |
|---|---|---|
| Fixed rules (no model) | 29 | -2 pts [-19, +14] P(>0)=0.40 |
| Untrained Qwen3-4B | 29 | +2 pts [-14, +17] P(>0)=0.60 |
| Claude Sonnet 5.5, prompted | 29 | -23 pts [-39, -6] P(>0)=0.00 |

