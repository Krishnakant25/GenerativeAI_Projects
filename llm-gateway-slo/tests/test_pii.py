"""PII redaction: detection, reversible masking, dedupe, placeholder isolation."""

from gateway.pii import Redactor, redact, restore


def test_email_phone_pan_aadhaar_card_detected():
    text = (
        "mail a@b.com call +91 98765 43210 pan ABCDE1234F "
        "aadhaar 2345 6789 0123 card 4111111111111111"
    )
    r = redact(text)
    kinds = {p.split("_")[1] for p in r.mapping}
    assert {"EMAIL", "PHONE", "PAN", "AADHAAR", "CREDIT"} <= kinds


def test_roundtrip_restores_original():
    text = "email john.doe@example.com or call 9876543210"
    r = redact(text)
    assert "john.doe@example.com" not in r.text
    assert restore(r.text, r.mapping) == text


def test_same_value_reuses_placeholder():
    text = "a@b.com then c@d.com then a@b.com"
    r = redact(text)
    assert r.text.count("<PII_EMAIL_1>") == 2
    assert r.text.count("<PII_EMAIL_2>") == 1
    assert len(r.mapping) == 2


def test_card_not_swallowed_by_aadhaar():
    r = redact("card 4111 1111 1111 1111 end")
    assert any(p.startswith("<PII_CREDIT_CARD") for p in r.mapping)
    assert not any(p.startswith("<PII_AADHAAR") for p in r.mapping)


def test_no_pii_is_noop():
    text = "how do I write a for loop in python"
    r = redact(text)
    assert r.found is False
    assert r.text == text


def test_redactor_shares_placeholders_across_messages():
    # Same value in two messages must map to the same placeholder (unambiguous restore).
    red = Redactor()
    m1 = red.feed("send to a@b.com")
    m2 = red.feed("confirm a@b.com")
    assert "<PII_EMAIL_1>" in m1 and "<PII_EMAIL_1>" in m2
    assert len(red.mapping) == 1
