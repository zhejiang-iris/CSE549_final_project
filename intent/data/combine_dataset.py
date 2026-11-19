import ast
import json
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR / "intent_grasp" / "raw_data"

ACID_DIR = RAW_DIR / "acid"
CLINC_PATH = RAW_DIR / "clinc" / "data_full.json"
BLENDX_PATH = RAW_DIR / "blendx" / "BlendCLINC150.jsonl"
BITEXT_PATH = DATA_DIR / "bitext_insurance" / "bitext-insurance-llm-chatbot-training-dataset.csv"

OUTPUT_PATH = DATA_DIR / "insurance_intent.csv"

UTTERANCE_COL = "utterance"
LABEL_COL = "label"


# ---------------------------------------------------------------------------
# ACID/CLINC/BLENDX/BITEXT label -> InsuranceQA label
# ---------------------------------------------------------------------------

ACID_LABELS = {
    # life-insurance
    "INFO_LIFE_BENEFICIARY_CHANGE" : "life-insurance",
    "INFO_LIFE_CASH_OUT" : "life-insurance",
    "INFO_LIFE_INCR_COV" : "life-insurance",
    "INFO_LIFE_POLICY_AMT_DUE" : "life-insurance",
    "INFO_LIFE_POLICY_AUTO_PYMT" : "life-insurance",
    "INFO_LIFE_POLICY_CANCEL" : "life-insurance",
    "INFO_LIFE_POLICY_CANNOT_SEE" : "life-insurance",
    "INFO_LIFE_QUESTION_GENERAL" : "life-insurance",
    "INFO_LIFE_REFUND" : "life-insurance",
    "INFO_LIFE_UPDATE_CONTACT_INFO" : "life-insurance",
    "INFO_PAY_LIFE_INS" : "life-insurance",
    # auto-insurance
    "INFO_ADD_REMOVE_VEHICLE" : "auto-insurance",
    "INFO_AUTO_COV_QUESTION" : "auto-insurance",
    "INFO_AUTO_INS_CANADA" : "auto-insurance",
    "INFO_AUTO_POLICY_CANT_SEE_IN_ACCT" : "auto-insurance",
    "INFO_COLL_COV_EXPLAN" : "auto-insurance",
    "INFO_COMP_COV_EXPLAN" : "auto-insurance",
    "INFO_GLASS_COV" : "auto-insurance",
    "INFO_GAP_COVERAGE" : "auto-insurance",
    "INFO_GET_A_QUOTE_AUTO" : "auto-insurance",
    "INFO_GET_A_QUOTE_AUTO_NONOWNER" : "auto-insurance",
    "INFO_MEXICO_AUTO_INS" : "auto-insurance",
    "INFO_NEW_VEHICLE_GRACE_PERIOD" : "auto-insurance",
    "INFO_POLICY_TRANS_TO_RENTAL" : "auto-insurance",
    "INFO_RIDESHARE_COV" : "auto-insurance",
    "INFO_SALVAGE_VEHICLE" : "auto-insurance",
    "INFO_UPDATE_LIENHOLDER" : "auto-insurance",
    "INFO_srtwentytwo" : "auto-insurance",
    "INFO_ERS" : "auto-insurance",
    "INFO_ERS_CONTACT" : "auto-insurance",
    "INFO_ERS_REIMBURSE" : "auto-insurance",
    "INFO_KNOWYOURDRIVE" : "auto-insurance",
    "INFO_KNOWYOURDRIVE_DEVICE_ACTIVATE" : "auto-insurance",
    "INFO_KNOWYOURDRIVE_DEVICE_RETURN" : "auto-insurance",
    "INFO_KNOWYOURDRIVE_ERRORS" : "auto-insurance",
    "INFO_TEEN_SAFE_DRIVER_SIGNUP" : "auto-insurance",
    "INFO_CL_FNOL_AUTO_HAIL" : "auto-insurance",
    "INFO_CL_GLASS_SAFELITE" : "auto-insurance",
    "INFO_CL_RENTAL" : "auto-insurance",
    "INFO_CL_DRP_ASSIGN" : "auto-insurance",
    "INFO_CL_DRP_JOIN" : "auto-insurance",
    "INFO_ADD_VEHICLE_PROPERTY_PAPERLESS_BILLING" : "auto-insurance",
    "INFO_INS_CARD_PRINT" : "auto-insurance",
    "INFO_INS_CARD_PROOF" : "auto-insurance",
    "INFO_INS_CARD_SEND" : "auto-insurance",
    # health-insurance
    "INFO_HEALTH_INS_QUOTE" : "health-insurance",
    # home-insurance
    "INFO_ADD_HOUSE" : "home-insurance",
    "INFO_FLOOD_INS_EXPLAN" : "home-insurance",
    "INFO_MORTGAGE_CO_POI" : "home-insurance",
    "INFO_HOMESITE_CONTACT" : "home-insurance",
    "INFO_CL_HRP_JOIN" : "home-insurance",
    # other-insurance
    "INFO_ATV_INS_EXPLAN" : "other-insurance",
    "INFO_BOAT_COV_EXPLAN" : "other-insurance",
    "INFO_RV_INS_EXPLAN" : "other-insurance",
    "INFO_TRAVEL_INS_EXPLAN" : "other-insurance",
    "INFO_GET_A_QUOTE_CFR" : "other-insurance",
    "INFO_CFR_QUESTION_GENERAL" : "other-insurance",
    "INFO_BUSINESS_POLICY_CANT_SEE" : "other-insurance",
    "INFO_CANT_SEE_FARM_RANCH_POLICY" : "other-insurance",
}

CLINC_LABELS = {
    "insurance" : "health-insurance",
    "insurance_change" : "health-insurance",
    "rollover_401k" : "retirement-plans",
}

BLENDX_LABELS = CLINC_LABELS

BITEXT_LABELS = {
    "information_life_insurance" : "life-insurance",
    "information_auto_insurance" : "auto-insurance",
    "information_health_insurance" : "health-insurance",
    "information_home_insurance" : "home-insurance",
    "information_pet_insurance" : "other-insurance",
    "information_travel_insurance" : "other-insurance",
}


# ---------------------------------------------------------------------------
# Load Dataset [utterance, label]
# ---------------------------------------------------------------------------

def _frame(utterances, labels):
    return pd.DataFrame({UTTERANCE_COL: utterances, LABEL_COL: labels})


def load_acid():
    df = pd.concat([pd.read_csv(ACID_DIR / "train.csv"), pd.read_csv(ACID_DIR / "test.csv")], ignore_index=True)

    df = df[df["INTENT_NAME"].isin(ACID_LABELS)]

    return _frame(df["UTTERANCES"], df["INTENT_NAME"].map(ACID_LABELS))


def load_clinc():
    data = json.loads(CLINC_PATH.read_text(encoding="utf-8"))

    utterances = []
    labels = []
    for split in ("train", "val", "test"):
        for utterance, intent in data[split]:
            if intent in CLINC_LABELS:
                utterances.append(utterance)
                labels.append(CLINC_LABELS[intent])

    return _frame(utterances, labels)


def load_blendx():
    utterances, labels = [], []

    with BLENDX_PATH.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            intents = ast.literal_eval(row["intent"])
            label_hits = set()
            for intent in intents:
                if intent in BLENDX_LABELS:
                    label_hits.add(BLENDX_LABELS[intent])

            # Same utterance with different labels -> drop this copy
            if len(label_hits) != 1:
                continue

            utterances.append(row["utterance"])
            labels.append(label_hits.pop())

    return _frame(utterances, labels)


def load_bitext():
    df = pd.read_csv(BITEXT_PATH)

    df = df[df["intent"].isin(BITEXT_LABELS)]

    return _frame(df["instruction"], df["intent"].map(BITEXT_LABELS))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    df = pd.concat([load_acid(), load_clinc(), load_blendx(), load_bitext()], ignore_index=True)

    # Drop empty copies
    df[UTTERANCE_COL] = df[UTTERANCE_COL].astype(str).str.strip()
    df = df[df[UTTERANCE_COL] != ""]

    # Some utterance appear in multiple dataset -> keep one copy
    df = df.drop_duplicates(subset=[UTTERANCE_COL, LABEL_COL])

    # Same utterance with different labels -> drop all copies
    ambiguous = df[UTTERANCE_COL].duplicated(keep=False)
    if ambiguous.any():
        df = df[~ambiguous]

    df = df.reset_index(drop=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print(df[LABEL_COL].value_counts().to_string())
    print(f"Total: {len(df)} utterances")


if __name__ == "__main__":
    main()
