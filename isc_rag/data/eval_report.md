# Test questions (not used to improve the rules: this is the honest score)

38 questions, 30 with an expected answer. Model: intfloat/multilingual-e5-large. LLM fallback: on.

## All answerable questions

| Method | Right service first | Service P@5 | Chunk P@5 | Chunk R@5 | MRR | Hit@5 | Checklist complete | Facts found |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| unfiltered | 50% | 35% | 25% | 42% | 0.52 | 77% | 17% | 81% |
| + rewritten query | 63% | 56% | 29% | 43% | 0.49 | 80% | 59% | 88% |
| content type | 53% | 27% | 26% | 45% | 0.60 | 77% | 17% | 81% |
| legal structure | 57% | 38% | 26% | 44% | 0.54 | 77% | 17% | 81% |
| content type + structure | 53% | 29% | 27% | 47% | 0.60 | 77% | 17% | 81% |
| hierarchical | 83% | 83% | 80% | 69% | 0.80 | 80% | 86% | 94% |

Chunk-level relevance uses the same service and content-type labels as the router's filters, so it favours the router. "Facts found" does not.

## Facts found, by language

| Method | en | ar | arz | mixed |
| --- | ---: | ---: | ---: | ---: |
| unfiltered | 100% | 40% | 100% | 100% |
| + rewritten query | 83% | 100% | 75% | 100% |
| content type | 100% | 40% | 100% | 100% |
| legal structure | 100% | 40% | 100% | 100% |
| content type + structure | 100% | 40% | 100% | 100% |
| hierarchical | 83% | 100% | 100% | 100% |

## Router decisions

| Question type | Right | Asked or declined instead | Wrong service |
| --- | ---: | ---: | ---: |
| several services | 3/5 | 1 | 1 |
| one service | 21/25 | 2 | 2 |
| should ask back | 4/4 | 0 | 0 |
| out of scope | 4/4 | 0 | 0 |
| all | 32/38 | 3 | 3 |

Missed:
- q69 "What must be filed to put a partnership into liquidation?": expected III.J + III.K, got clarify
- q75 "Is there a way to get our investment incentives approved?": expected VIII.A, got VIII.B
- q78 "steps to merge two companies and fees to publish the merger in the gazette": expected III.H + VI.G, got VI.G
- q93 "البنت اللي بتساعدني في البيت أجنبية وعايز أجددلها الإقامة": expected V.G, got V.C
- q94 "عندي مصنع وعايز أشتغل بنظام الاستثمار الداخلي بدل المنطقة الحرة": expected III.G, got clarify
- q96 "محتاج أعمل renew لـ work permit بتاع مدير الفرع الأجنبي": expected V.O, got clarify

## Latency per question (ms)

| Method | Median | 95th percentile |
| --- | ---: | ---: |
| unfiltered | 87 | 128 |
| + rewritten query | 127 | 162 |
| content type | 162 | 240 |
| legal structure | 150 | 206 |
| content type + structure | 157 | 223 |
| hierarchical | 61 | 712 |

# Dev questions (used to improve the rules, so expect a flattering score)

66 questions, 50 with an expected answer. Model: intfloat/multilingual-e5-large. LLM fallback: on.

## All answerable questions

| Method | Right service first | Service P@5 | Chunk P@5 | Chunk R@5 | MRR | Hit@5 | Checklist complete | Facts found |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| unfiltered | 46% | 36% | 25% | 49% | 0.54 | 76% | 45% | 61% |
| + rewritten query | 78% | 64% | 27% | 54% | 0.57 | 74% | 53% | 64% |
| content type | 46% | 30% | 30% | 59% | 0.62 | 84% | 54% | 74% |
| legal structure | 50% | 41% | 28% | 55% | 0.59 | 84% | 50% | 63% |
| content type + structure | 52% | 32% | 32% | 61% | 0.67 | 88% | 56% | 76% |
| hierarchical | 94% | 94% | 87% | 89% | 0.90 | 90% | 99% | 100% |

Chunk-level relevance uses the same service and content-type labels as the router's filters, so it favours the router. "Facts found" does not.

## Facts found, by language

| Method | en | ar | arz | mixed |
| --- | ---: | ---: | ---: | ---: |
| unfiltered | 78% | 40% | 50% | 50% |
| + rewritten query | 69% | 50% | 88% | 0% |
| content type | 89% | 60% | 62% | 50% |
| legal structure | 78% | 50% | 62% | 0% |
| content type + structure | 89% | 60% | 75% | 50% |
| hierarchical | 100% | 100% | 100% | 100% |

## Router decisions

| Question type | Right | Asked or declined instead | Wrong service |
| --- | ---: | ---: | ---: |
| one service | 39/41 | 2 | 0 |
| several services | 8/9 | 1 | 0 |
| should ask back | 8/8 | 0 | 0 |
| out of scope | 8/8 | 0 | 0 |
| all | 63/66 | 3 | 0 |

Missed:
- q16 "our llc wants to have parts manufactured by another factory": expected IV.H, got clarify
- q20 "documents for a general partnership and for a sole proprietorship": expected I.C + I.D, got clarify
- q44 "عندي شركة أجنبية وعايز أفتح ليها فرع هنا في مصر": expected V.M, got clarify

## Latency per question (ms)

| Method | Median | 95th percentile |
| --- | ---: | ---: |
| unfiltered | 82 | 116 |
| + rewritten query | 118 | 152 |
| content type | 144 | 201 |
| legal structure | 130 | 187 |
| content type + structure | 140 | 182 |
| hierarchical | 54 | 642 |
