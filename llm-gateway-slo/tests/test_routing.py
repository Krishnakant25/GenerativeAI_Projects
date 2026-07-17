"""RoutingStrategy: static chain resolves config into ordered attempts."""

from gateway.routing import StaticChain


def test_static_chain_preserves_order(config):
    plan = StaticChain().plan("chat-default", config)
    assert [(a.provider, a.model) for a in plan] == [
        ("primary", "m-primary"),
        ("secondary", "m-secondary"),
        ("local", "m-local"),
    ]


def test_unknown_model_class_yields_empty_plan(config):
    assert StaticChain().plan("does-not-exist", config) == []
