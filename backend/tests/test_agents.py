from cofoundr.agents.offline import route
from cofoundr.agents.service import run_copilot


def test_offline_router():
    assert route("Quel est notre runway ?")["agents"] == ["analytics"]
    assert route("Quelle est la durée de validité du label startup ?")["agents"] == ["knowledge"]
    both = route("Our revenue increased but our cash position is getting worse. Why?")
    assert set(both["agents"]) == {"analytics", "knowledge"}


def test_offline_copilot_answer_is_verified():
    r = run_copilot("What is our current cash runway?", offline=True)
    assert r["verification"]["verified"]
    assert "calculate_cash_runway" in r["tools_called"]


def test_langgraph_wiring_with_fake_llm(monkeypatch):
    from fake_llm import FakeLLM

    import cofoundr.agents.graph as g
    from cofoundr.config import get_settings

    fake = FakeLLM(plan={"agents": [{"agent": "analytics", "task": "runway"}, {"agent": "knowledge", "task": "terms"}], "reasoning": "test"})
    monkeypatch.setattr(g, "get_llm", lambda *a, **k: fake)
    monkeypatch.setattr(get_settings(), "llm_api_key", "fake")
    multi = run_copilot("Runway and payment terms?", mode="multi")
    assert multi["agents"] == ["analytics", "knowledge"]
    assert multi["verification"]["verified"]
    single = run_copilot("Runway?", mode="single")
    assert single["agents"] == ["single_agent"]
