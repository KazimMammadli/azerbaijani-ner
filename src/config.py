SEED = 42
LABELS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}
MODELS = {"xlmr": "xlm-roberta-base", "xlmr_large": "xlm-roberta-large", "mbert": "bert-base-multilingual-cased"}
TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT = "az-ner"
# Optional external doubly-annotated test corpus (passed unless --skip-own-test is set; see Roadmap)
OWN_TEST = "data/annotated/test_v1_1.conll"
ENTITY_TYPES = {"PER", "ORG", "LOC"}
