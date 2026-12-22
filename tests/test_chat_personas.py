from inference_lab.chat.personas import PERSONAS
from inference_lab.gpu.vllm_cmd import BASE_MODEL, LORA_MODULES
from inference_lab.tools.catalog import INVENTORY


def test_personas_match_what_vllm_serves() -> None:
    """The dropdown value IS the OpenAI `model` parameter, so ids must match vLLM's names."""
    assert set(PERSONAS) == {BASE_MODEL, *LORA_MODULES}


def test_base_is_reliable_and_adapters_are_flagged_experimental() -> None:
    assert not PERSONAS[BASE_MODEL].experimental
    assert all(PERSONAS[name].experimental for name in LORA_MODULES)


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
