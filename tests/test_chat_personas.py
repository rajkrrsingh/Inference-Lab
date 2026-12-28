from inference_lab.chat.personas import BASE_PERSONA, PERSONAS
from inference_lab.gpu.engines import LORA_MODULES
from inference_lab.tools.catalog import INVENTORY


def test_adapter_personas_match_the_loaded_lora_modules() -> None:
    """The adapter name is what both engines know the LoRA by."""
    adapters = {p.adapter for p in PERSONAS.values() if p.adapter}
    assert adapters == set(LORA_MODULES)
    assert PERSONAS[BASE_PERSONA].adapter is None


def test_base_is_reliable_and_adapters_are_flagged_experimental() -> None:
    assert not PERSONAS[BASE_PERSONA].experimental
    assert all(PERSONAS[name].experimental for name in LORA_MODULES)


def test_prompt_follows_the_tools_and_json_settings() -> None:
    persona = PERSONAS[BASE_PERSONA]
    no_tools = persona.prompt(tools=False)
    assert "lookup_order" not in no_tools
    assert "cannot look up" in no_tools
    as_json = persona.prompt(json_output=True)
    assert "JSON object" in as_json
    assert "never JSON" not in as_json


def test_every_prompt_teaches_tool_use_and_plain_text() -> None:
    """Smoke run finding: the 1.5B model only calls tools when the system prompt says so."""
    for persona in PERSONAS.values():
        prompt = persona.system_prompt
        assert "lookup_order" in prompt
        assert "check_inventory" in prompt
        assert "plain" in prompt.lower()  # the fine-tunes drift into JSON otherwise


def test_prompts_are_small_because_context_is_only_4096_tokens() -> None:
    for persona in PERSONAS.values():
        assert len(persona.system_prompt) < 1500


def test_catalog_in_prompt_cannot_drift_from_the_real_catalog() -> None:
    for persona in PERSONAS.values():
        for item in INVENTORY.values():
            assert item.sku in persona.system_prompt


def test_support_persona_forbids_inventing_policy() -> None:
    prompt = PERSONAS["support"].system_prompt.lower()
    assert "never invent" in prompt or "do not invent" in prompt
    assert "30 days" in prompt  # the policy it must stick to
