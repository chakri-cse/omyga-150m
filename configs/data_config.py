from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    path: str
    name: str | None
    split: str
    text_field: str
    # Actual pretraining allocation
    token_budget: int
    # Separate held-out evaluation allocation
    validation_token_budget: int
    revision: str | None = None


DATASETS = (
    DatasetSpec(
        key="fineweb_edu",
        path="HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        text_field="text",
        token_budget=1_350_000_000,
        validation_token_budget=1_350_000,
    ),
    DatasetSpec(
        key="dclm",
        path="mlfoundations/dclm-baseline-1.0",
        name=None,
        split="train",
        text_field="text",
        token_budget=1_000_000_000,
        validation_token_budget=1_000_000,
    ),
    DatasetSpec(
        key="finemath",
        path="HuggingFaceTB/finemath",
        name="finemath-4plus",
        split="train",
        text_field="text",
        token_budget=300_000_000,
        validation_token_budget=300_000,
    ),
    DatasetSpec(
        key="wikipedia",
        path="wikimedia/wikipedia",
        name="20231101.en",
        split="train",
        text_field="text",
        token_budget=225_000_000,
        validation_token_budget=225_000,
    ),
    DatasetSpec(
        key="openwebmath",
        path="open-web-math/open-web-math",
        name=None,
        split="train",
        text_field="text",
        token_budget=125_000_000,
        validation_token_budget=125_000,
    ),
)


DATASETS_BY_KEY = {spec.key: spec for spec in DATASETS}

TOTAL_TOKEN_BUDGET = sum(
    spec.token_budget for spec in DATASETS
)

TOTAL_VALIDATION_TOKEN_BUDGET = sum(
    spec.validation_token_budget for spec in DATASETS
)

assert TOTAL_TOKEN_BUDGET == 3_000_000_000
assert TOTAL_VALIDATION_TOKEN_BUDGET == 3_000_000