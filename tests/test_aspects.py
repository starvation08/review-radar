from src.aspects import tag

def test_splits_at_but():
    found = tag("Battery dies fast but the case fits well.")
    assert found == [("battery", "Battery dies fast"),
                     ("fit", "the case fits well.")]

def test_no_aspect():
    assert tag("I love the colour.") == []

def test_build_quality():
    assert tag("It cracked.")[0][0] == "build quality"