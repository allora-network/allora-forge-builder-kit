import sys
from enum import Enum
from types import ModuleType, SimpleNamespace

import pytest

from allora_forge_builder_kit.topic_discovery import AlloraTopicDiscovery, TopicInfo


class _StubNetwork(str, Enum):
    TESTNET = "testnet"
    MAINNET = "mainnet"
    OFFCHAIN = "offchain"


def _install_fake_api_client(monkeypatch, *, topics=None, inference_by_id=None, inference_error=None):
    created = []

    class _FakeAPIClient:
        def __init__(self, api_key, **kwargs):
            created.append((api_key, kwargs))
            self.api_key = api_key
            self.kwargs = kwargs

        async def get_all_topics(self):
            return topics if topics is not None else []

        async def get_network_inference(self, topic_id):
            if inference_error is not None:
                raise inference_error
            if inference_by_id is not None:
                return inference_by_id[topic_id]
            return SimpleNamespace(network_inference_normalized="42.5")

    fake_pkg = ModuleType("allora_sdk")
    fake_api = ModuleType("allora_sdk.api_client")
    fake_api.AlloraAPIClient = _FakeAPIClient
    fake_api.Network = _StubNetwork
    fake_pkg.api_client = fake_api
    monkeypatch.setitem(sys.modules, "allora_sdk", fake_pkg)
    monkeypatch.setitem(sys.modules, "allora_sdk.api_client", fake_api)
    return created


def test_init_uses_network_enum_and_forwards_api_key_and_base_url(monkeypatch):
    created = _install_fake_api_client(monkeypatch)

    AlloraTopicDiscovery(api_key="forge_sk_abc", network="mainnet")
    AlloraTopicDiscovery(api_key="forge_sk_abc", network="testnet", base_url="https://staging.example")
    AlloraTopicDiscovery(api_key="forge_sk_abc", network="OFFCHAIN")

    assert created == [
        ("forge_sk_abc", {"network": _StubNetwork.MAINNET}),
        ("forge_sk_abc", {"network": _StubNetwork.TESTNET, "base_url": "https://staging.example"}),
        ("forge_sk_abc", {"network": _StubNetwork.OFFCHAIN}),
    ]


def test_init_reads_env_vars_and_rejects_missing_key_or_bad_network(monkeypatch):
    created = _install_fake_api_client(monkeypatch)
    monkeypatch.setenv("ALLORA_API_KEY", "forge_sk_from_env")
    monkeypatch.setenv("ALLORA_NETWORK", "mainnet")

    AlloraTopicDiscovery()
    assert created == [("forge_sk_from_env", {"network": _StubNetwork.MAINNET})]

    monkeypatch.setenv("ALLORA_API_KEY", "   ")
    with pytest.raises(ValueError, match="ALLORA_API_KEY is required"):
        AlloraTopicDiscovery()

    monkeypatch.delenv("ALLORA_API_KEY")
    with pytest.raises(ValueError, match="ALLORA_API_KEY is required"):
        AlloraTopicDiscovery()

    with pytest.raises(ValueError, match="ALLORA_API_KEY is required"):
        AlloraTopicDiscovery(api_key="   ", network="testnet")

    created.clear()
    AlloraTopicDiscovery(api_key="  forge_sk_padded  ", network="testnet")
    assert created == [("forge_sk_padded", {"network": _StubNetwork.TESTNET})]

    with pytest.raises(ValueError, match="Unsupported network"):
        AlloraTopicDiscovery(api_key="forge_sk_abc", network="devnet")


def test_get_all_topics_and_filters_parse_160_topic_shape(monkeypatch):
    topics = [
        SimpleNamespace(
            id=69,
            metadata="BTC 5min Price Prediction",
            epoch_length=100,
            ground_truth_lag=1,
            loss_method="mse",
        ),
        SimpleNamespace(
            id=90,
            metadata="HYPE 3min Log-Return",
            epoch_length=36,
            ground_truth_lag=1,
            loss_method="mse",
        ),
    ]
    _install_fake_api_client(monkeypatch, topics=topics)

    discovery = AlloraTopicDiscovery(api_key="forge_sk_abc", network="testnet")
    parsed = discovery.get_all_topics()

    assert len(parsed) == 2
    assert isinstance(parsed[0], TopicInfo)
    assert parsed[0].topic_id == 69
    assert parsed[0].description == "BTC 5min Price Prediction"
    assert parsed[0].epoch_length == 100
    assert parsed[0].raw["id"] == 69

    assert discovery.get_topic(90).topic_id == 90
    assert discovery.get_topic(999) is None
    assert [t.topic_id for t in discovery.list_price_topics()] == [69]
    assert [t.topic_id for t in discovery.list_log_return_topics()] == [90]


def test_get_inference_uses_flat_network_inference(monkeypatch):
    payload_69 = SimpleNamespace(network_inference_normalized="98765.43")
    payload_70 = SimpleNamespace(network_inference_normalized="")
    _install_fake_api_client(monkeypatch, inference_by_id={69: payload_69, 70: payload_70})

    discovery = AlloraTopicDiscovery(api_key="forge_sk_abc", network="testnet")

    res_69 = discovery.get_inference(69)
    assert res_69 == {
        "topic_id": 69,
        "network_inference": "98765.43",
        "raw": payload_69,
    }

    res_70 = discovery.get_inference(70)
    assert res_70 == {
        "topic_id": 70,
        "network_inference": None,
        "raw": payload_70,
    }


def test_get_inference_returns_none_on_sdk_error(monkeypatch):
    _install_fake_api_client(monkeypatch, inference_error=RuntimeError("boom"))

    discovery = AlloraTopicDiscovery(api_key="forge_sk_abc", network="testnet")
    assert discovery.get_inference(69) is None


def test_real_sdk_160_api_client_contract():
    api_client = pytest.importorskip("allora_sdk.api_client")
    assert not hasattr(api_client, "ChainID")
    assert hasattr(api_client, "Network")

    with pytest.raises(ValueError, match="forge_sk_"):
        AlloraTopicDiscovery(api_key="UP-legacy-key", network="testnet")

    with pytest.raises(ValueError, match="ALLORA_API_KEY is required"):
        AlloraTopicDiscovery(api_key="   ", network="testnet")

    client = api_client.AlloraAPIClient(
        api_key="forge_sk_test",
        network=api_client.Network.TESTNET,
        base_url="https://api.example",
    )
    assert client.network == api_client.Network.TESTNET
    assert client.base_url == "https://api.example"
    assert hasattr(client, "get_network_inference")
    assert not hasattr(client, "get_inference_by_topic_id")

    topic = api_client.Topic.model_validate(
        {
            "id": 72,
            "creator": "allo1abc",
            "metadata": "BTC 5min Price",
            "loss_method": "mse",
            "epoch_last_ended": 10,
            "epoch_length": 720,
            "ground_truth_lag": 1,
            "worker_submission_window": 10,
        }
    )
    info = AlloraTopicDiscovery._parse_topic(topic)
    assert info.topic_id == 72
    assert info.metadata == "BTC 5min Price"
    assert info.raw["id"] == 72

    inf = api_client.NetworkInference.model_validate(
        {
            "network": "testnet",
            "topic_id": 72,
            "network_inference_normalized": "0.00006678",
        }
    )
    assert inf.network_inference_normalized == "0.00006678"
