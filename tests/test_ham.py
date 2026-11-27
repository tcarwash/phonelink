from phonelink.ham import expand_callsigns


def test_callsign_spelling():
    s = expand_callsigns("CQ CQ AG7SU you are five nine.")
    assert s == "CQ CQ Alpha Golf Seven Sierra Uniform you are five nine."


def test_noncall_not_expanded():
    assert expand_callsigns("CQ QRZ 59 hello.") == "CQ QRZ 59 hello."


def test_multiple_calls():
    assert "Whiskey One Alpha Whiskey" in expand_callsigns("W1AW calling AG7SU.")
