# Study Reports & Pre-Registrations

Every empirical number in `README.md` and `MODEL_CARD.md` comes from one of the reports below. Pre-registrations (`*_prereg.md`) were committed before running the corresponding training jobs so model and hyperparameter choices stay locked to validation data. All reports are in English; corpus examples remain in Azerbaijani.

| Report | Scope |
|---|---|
| [`01_data_audit.md`](01_data_audit.md) | WikiANN `az` split statistics, exact/template/near-duplicate train→test leakage audit, and survey of public Azerbaijani NER datasets |
| [`04_azwikiner.md`](04_azwikiner.md) | Silver (WikiANN `az`) vs human-corrected gold (azWikiNER 1.0.0) comparison on 908 matched test sentences (`F1 = 80.5%`, `ORG` precision `60.3%`) and clean gold subset |
| [`05_negatives_prereg.md`](05_negatives_prereg.md) | Pre-registered protocol and validation rule for mixing entity-free negative sentences (`0%`, `10%`, `20%`) |
| [`05_negatives.md`](05_negatives.md) | 3-seed entity-free negative experiment results (`neg_test_fp` reduced 21× from `0.3469` to `0.0163`; ~1 F1 trade-off on silver WikiANN, no loss on gold) |
| [`06_resplit_prereg.md`](06_resplit_prereg.md) | Pre-registered protocol for the union-find leak-free group re-split and controlled silver-vs-gold arms (`A`, `B`, `C`, `C+neg`) |
| [`06_resplit.md`](06_resplit.md) | Group re-split statistics (`16,740` sentences → `14,266` clusters), leakage checks, 3-seed cluster bootstrap results (`B > A` by `+10.3` F1), and `-194` capped-template sensitivity check |
| [`07_v2_generalization_prereg.md`](07_v2_generalization_prereg.md) | Pre-registered protocol for v2 generalization (`LinearChainCRF`, homoglyph folding, train-only `ORG`/hard-empty/case augmentations, Arm D vs Arm E) |
| [`07_v2_generalization.md`](07_v2_generalization.md) | Validation selection (`Arm E` `xlm-roberta-large + CRF`), one-shot test evaluation (`test_gold`, `generalization_test`, `az_negatives_test`), error breakdown, and `DATE` smoke test |
