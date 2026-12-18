import pytest

from src.data.text import canonical_report
from src.nlp import vocab
from src.nlp.labeler import RuleBasedLabeler
from src.nlp.sentences import preprocess, split_sentences

L = RuleBasedLabeler(window=10)


def lab(text: str) -> dict[str, str]:
    return {k: v for k, v in L.label_report(text).as_dict().items() if v != "UNM"}


@pytest.mark.parametrize("text,label,state", [
    ("There is cardiomegaly.", "Cardiomegaly", "POS"),
    ("The heart is enlarged.", "Cardiomegaly", "POS"),
    ("Heart is not enlarged.", "Cardiomegaly", "NEG"),
    ("Possible mild cardiomegaly.", "Cardiomegaly", "UNC"),
    ("Widened mediastinum.", "Enlarged Cardiomediastinum", "POS"),
    ("Right basilar opacity.", "Lung Opacity", "POS"),
    ("No focal airspace opacity.", "Lung Opacity", "NEG"),
    ("Calcified granuloma in the right upper lobe.", "Lung Lesion", "POS"),
    ("No suspicious pulmonary nodule.", "Lung Lesion", "NEG"),
    ("Mild interstitial edema.", "Edema", "POS"),
    ("No pulmonary edema.", "Edema", "NEG"),
    ("Right lower lobe consolidation.", "Consolidation", "POS"),
    ("Pneumonia cannot be excluded.", "Pneumonia", "UNC"),
    ("No evidence of pneumonia.", "Pneumonia", "NEG"),
    ("Left basilar atelectasis.", "Atelectasis", "POS"),
    ("Likely atelectasis at the left base.", "Atelectasis", "UNC"),
    ("Small right apical pneumothorax.", "Pneumothorax", "POS"),
    ("Pneumothorax is not seen.", "Pneumothorax", "NEG"),
    ("Small left pleural effusion.", "Pleural Effusion", "POS"),
    ("Blunting of the left costophrenic angle.", "Pleural Effusion", "POS"),
    ("No pericardial effusion.", "Pleural Effusion", "UNM"),
    ("Right apical pleural thickening.", "Pleural Other", "POS"),
    ("Healed right rib fracture.", "Fracture", "POS"),
    ("No acute fracture.", "Fracture", "NEG"),
    ("Cardiac pacemaker in place.", "Support Devices", "POS"),
    ("Left PICC line in place.", "Support Devices", "POS"),
    ("Heart size is upper limits of normal.", "Cardiomegaly", "UNC"),
])
def test_single_label_states(text, label, state):
    assert L.label_report(text).as_dict()[label] == state


def test_negation_scope_terminates_at_but():
    out = lab("No effusion but there is atelectasis at the left base.")
    assert out["Pleural Effusion"] == "NEG" and out["Atelectasis"] == "POS"


def test_negation_scope_terminates_at_new_clause_comma():
    out = lab("No pneumothorax, the heart is enlarged.")
    assert out["Pneumothorax"] == "NEG" and out["Cardiomegaly"] == "POS"


def test_coordinated_negation_list():
    out = lab("Lungs are clear without focal airspace disease, pneumothorax, or pleural effusion.")
    assert out["Lung Opacity"] == "NEG" and out["Pneumothorax"] == "NEG" and out["Pleural Effusion"] == "NEG"


def test_pseudo_negation_does_not_negate():
    assert lab("No change in cardiomegaly.")["Cardiomegaly"] == "POS"


def test_aggregation_priority_pos_over_unc_over_neg():
    assert lab("No pleural effusion. Possible left pleural effusion.")["Pleural Effusion"] == "UNC"
    assert lab("Possible effusion. Small left pleural effusion.")["Pleural Effusion"] == "POS"


def test_no_finding_derivation():
    assert lab("The heart size is normal. The lungs are clear.")["No Finding"] == "POS"
    assert lab("There is cardiomegaly.")["No Finding"] == "NEG"
    assert lab("Possible small pneumothorax.")["No Finding"] == "NEG"
    assert lab("Cardiac pacemaker in place. Lungs are clear.")["No Finding"] == "POS"  # devices excluded
    assert L.label_report("Comparison none.").as_dict()["No Finding"] == "UNM"  # uninformative report


# --- normal-phrase safety -----------------------------------------------------------------------
@pytest.mark.parametrize("sentence,expected", [
    ("heart size is normal", {"Cardiomegaly"}),
    ("normal heart size", {"Cardiomegaly"}),
    ("the cardiomediastinal silhouette is within normal limits", {"Enlarged Cardiomediastinum"}),
    ("normal mediastinal contours", {"Enlarged Cardiomediastinum"}),
    ("the lungs are clear", {"Lung Opacity"}),
    ("clear lungs", {"Lung Opacity"}),
])
def test_each_normal_phrase_row_sets_only_its_labels(sentence, expected):
    out = lab(sentence + ".")
    neg = {k for k, v in out.items() if v == "NEG"}
    assert neg == expected


def test_normal_phrase_table_rows_are_all_neg_assignments():
    for _, assignment in vocab.NORMAL_PHRASES:
        assert set(assignment.values()) == {"NEG"}


def test_generic_normal_sets_no_label_negative():
    r = L.label_report("No acute cardiopulmonary abnormality.")
    out = r.as_dict()
    assert r.normal_statement
    assert all(v == "UNM" for k, v in out.items() if k != "No Finding")
    assert out["No Finding"] == "POS"


def test_normal_phrase_blocked_by_borderline_wording():
    assert lab("Heart size is upper limits of normal.").get("Cardiomegaly") == "UNC"


# --- de-identification handling -----------------------------------------------------------------
def test_deid_token_masked_only_in_nlp_copy():
    text = canonical_report("XXXX XXXX are normal.", "No acute disease.")
    assert "XXXX" in text  # canonical text unchanged
    assert "xxxx" not in preprocess(text) and "[deid]" in preprocess(text)


def test_deid_token_matches_no_label():
    assert all(v == "UNM" for v in L.label_report("XXXX XXXX XXXX.").as_dict().values())


def test_deid_near_mention_flagged_in_trace():
    r = L.label_report("XXXX opacity in the right lung.")
    assert any(t.deid_in_window for t in r.traces)


def test_sentence_splitting_protects_decimals():
    assert split_sentences(preprocess("A 1.5 cm nodule. No effusion.")) == ["a 1.5 cm nodule", "no effusion"]
