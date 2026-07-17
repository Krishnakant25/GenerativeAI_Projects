"""RoutingStrategy: static chain resolves config into ordered attempts."""

from gateway.routing import StaticChain
from gateway.schemas import ChatCompletionRequest, ChatMessage


def _request(model_class: str) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model=model_class, messages=[ChatMessage(role="user", content="hi")]
    )


def test_static_chain_preserves_order(config):
    plan = StaticChain().plan(_request("chat-default"), config)
    assert [(a.provider, a.model) for a in plan.attempts] == [
        ("primary", "m-primary"),
        ("secondary", "m-secondary"),
        ("local", "m-local"),
    ]


def test_static_chain_reports_its_reason(config):
    plan = StaticChain().plan(_request("chat-default"), config)
    assert plan.reason == "static"
    assert plan.policy_version is None


def test_unknown_model_class_yields_empty_plan(config):
    plan = StaticChain().plan(_request("does-not-exist"), config)
    assert plan.attempts == []
    assert not plan


def test_static_chain_ignores_prompt_content(config):
    """The chain depends only on the model class — same plan whatever the prompt says."""
    trivial = StaticChain().plan(_request("chat-default"), config)
    hard = ChatCompletionRequest(
        model="chat-default",
        messages=[ChatMessage(role="user", content="prove the Riemann hypothesis")],
    )
    assert StaticChain().plan(hard, config).attempts == trivial.attempts
