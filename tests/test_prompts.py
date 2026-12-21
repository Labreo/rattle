from rattle.prompts import SYSTEM_V1, SYSTEM_V2

# Spike (spikes/NOTES.md): "Reply with only a JSON object" made gemma4:e2b answer at once
# instead of calling a tool (v2: 2/10 tool calls). Saying the JSON comes after the tool
# calls, plus a v2 rule that the first reply is a tool call, gave 10/10.


def test_json_format_is_the_final_reply_in_both_modes():
    for prompt in (SYSTEM_V1, SYSTEM_V2):
        assert "When you have finished any tool calls, write your final reply" in prompt
        assert "Reply with only a JSON object" not in prompt


def test_only_v2_requires_a_tool_call_first():
    assert "Your first reply in every turn is a tool call" in SYSTEM_V2
    assert "first reply in every turn" not in SYSTEM_V1


def test_both_modes_know_the_phone_is_on_the_machine():
    # Live run: v1 kept asking "which machine?" instead of measuring, so the baseline made
    # no claims to check. v1 still lacks v2's rules; it is told to use its tools.
    for prompt in (SYSTEM_V1, SYSTEM_V2):
        assert "The phone is already on the machine the user is asking about." in prompt
    assert "Use them to answer." in SYSTEM_V1 and "if helpful" not in SYSTEM_V1


def test_v2_says_phone_status_is_not_a_reading():
    # Live run: the model cited "phone_status" as a reading_id; status has no reading, so
    # every such claim was removed as no_evidence.
    assert "phone_status has no reading_id" in SYSTEM_V2


def test_v2_answers_running_from_vibration_detected():
    # Treadmill run: v2 said "I cannot determine if the treadmill is running" with a clear reading.
    assert "vibration_detected" in SYSTEM_V2
    assert "vibration_detected" not in SYSTEM_V1
