from types import SimpleNamespace

import pytest

from allora_forge_builder_kit import worker_runtime
from allora_forge_builder_kit.worker_runtime import (
    _annotated_context_shape,
    _ArtifactCaller,
    _build_network,
    _resolve_wallet_cfg,
    main,
)


class _FakeCtx:
    """Minimal stand-in for the SDK RunContext: only exposes the integer nonce."""

    def __init__(self, nonce: int):
        self.nonce = nonce


def test_build_network_testnet_uses_forge_faucet():
    from allora_sdk.rpc_client.config import DEFAULT_FORGE_URL

    cfg = _build_network("testnet", no_faucet=False)
    assert cfg.faucet_url is None
    assert cfg.forge_url == DEFAULT_FORGE_URL


def test_build_network_mainnet_does_not_set_faucet_or_forge_url():
    cfg = _build_network("mainnet", no_faucet=False)
    assert cfg.faucet_url is None
    assert cfg.forge_url is None


def test_build_network_no_faucet_clears_faucet_and_forge_url():
    for network in ("testnet", "mainnet"):
        cfg = _build_network(network, no_faucet=True)
        assert cfg.faucet_url is None
        assert cfg.forge_url is None


def test_build_network_no_faucet_clears_both_urls_when_preset(monkeypatch):
    fake_testnet = SimpleNamespace(faucet_url="https://old.example", forge_url="https://forge.example")
    fake_mainnet = SimpleNamespace(faucet_url="https://old.example", forge_url="https://forge.example")
    monkeypatch.setattr(
        worker_runtime,
        "AlloraNetworkConfig",
        SimpleNamespace(testnet=lambda: fake_testnet, mainnet=lambda: fake_mainnet),
    )

    for network in ("testnet", "mainnet"):
        cfg = _build_network(network, no_faucet=True)
        assert cfg.faucet_url is None
        assert cfg.forge_url is None


class _FakeWalletConfig:
    """Stand-in for AlloraWalletConfig that records how it is constructed/invoked."""

    last_init_kwargs: dict | None = None
    from_env_calls: int = 0
    from_env_sentinel = object()

    def __init__(self, **kwargs):
        type(self).last_init_kwargs = kwargs

    @classmethod
    def from_env(cls):
        cls.from_env_calls += 1
        return cls.from_env_sentinel


@pytest.fixture
def fake_wallet_config(monkeypatch):
    _FakeWalletConfig.last_init_kwargs = None
    _FakeWalletConfig.from_env_calls = 0
    monkeypatch.setattr(worker_runtime, "AlloraWalletConfig", _FakeWalletConfig)
    return _FakeWalletConfig


def test_resolve_wallet_cfg_managed_calls_from_env(fake_wallet_config):
    cfg = _resolve_wallet_cfg("managed", None)
    assert cfg is fake_wallet_config.from_env_sentinel
    assert fake_wallet_config.from_env_calls == 1
    # Managed routing must not construct a local AlloraWalletConfig(...).
    assert fake_wallet_config.last_init_kwargs is None


def test_resolve_wallet_cfg_managed_ignores_mnemonic_file(fake_wallet_config):
    cfg = _resolve_wallet_cfg("managed", "/tmp/key.txt")
    assert cfg is fake_wallet_config.from_env_sentinel
    assert fake_wallet_config.last_init_kwargs is None


def test_resolve_wallet_cfg_local_builds_from_mnemonic_file(fake_wallet_config):
    _resolve_wallet_cfg("local", "/tmp/key.txt")
    assert fake_wallet_config.from_env_calls == 0
    assert fake_wallet_config.last_init_kwargs == {"mnemonic_file": "/tmp/key.txt"}


def test_resolve_wallet_cfg_local_without_mnemonic_is_none(fake_wallet_config):
    assert _resolve_wallet_cfg("local", None) is None
    assert fake_wallet_config.from_env_calls == 0


def test_resolve_wallet_cfg_managed_validates_env_at_the_seam(fake_wallet_config, monkeypatch):
    # Managed-env diagnostics now travel with the wallet-cfg seam, not only the CLI main(), so a
    # programmatic caller of _resolve_wallet_cfg('managed', ...) gets the same warnings.
    monkeypatch.delenv("FORGE_BACKEND_URL", raising=False)
    monkeypatch.delenv("FEE_GRANTER", raising=False)
    monkeypatch.delenv("FORGE_MASTER_GRANTER_ADDRESS", raising=False)
    with pytest.warns(UserWarning) as records:
        _resolve_wallet_cfg("managed", None)
    msgs = " ".join(str(r.message) for r in records)
    assert "FORGE_BACKEND_URL" in msgs
    assert "fee granter" in msgs.lower()


def test_resolve_wallet_cfg_local_does_not_validate_managed_env(fake_wallet_config, monkeypatch, recwarn):
    monkeypatch.delenv("FORGE_BACKEND_URL", raising=False)
    monkeypatch.delenv("FEE_GRANTER", raising=False)
    _resolve_wallet_cfg("local", None)
    assert len(recwarn) == 0


def test_validate_managed_env_accepts_canonical_granter(monkeypatch, recwarn):
    # The canonical FORGE_MASTER_GRANTER_ADDRESS (the name all sibling SDKs use) must suppress the
    # fee-granter warning; previously only the deprecated FEE_GRANTER did.
    monkeypatch.setenv("FORGE_BACKEND_URL", "https://staging.forge")
    monkeypatch.setenv("FORGE_MASTER_GRANTER_ADDRESS", "allo1granter")
    monkeypatch.delenv("FEE_GRANTER", raising=False)
    worker_runtime._validate_managed_env()
    assert len(recwarn) == 0


def test_validate_managed_env_accepts_deprecated_fee_granter(monkeypatch, recwarn):
    monkeypatch.setenv("FORGE_BACKEND_URL", "https://staging.forge")
    monkeypatch.delenv("FORGE_MASTER_GRANTER_ADDRESS", raising=False)
    monkeypatch.setenv("FEE_GRANTER", "allo1granter")
    worker_runtime._validate_managed_env()
    assert len(recwarn) == 0


def test_validate_managed_env_warns_when_no_granter(monkeypatch):
    monkeypatch.setenv("FORGE_BACKEND_URL", "https://staging.forge")
    monkeypatch.delenv("FORGE_MASTER_GRANTER_ADDRESS", raising=False)
    monkeypatch.delenv("FEE_GRANTER", raising=False)
    with pytest.warns(UserWarning, match="fee granter"):
        worker_runtime._validate_managed_env()


def test_main_managed_with_mnemonic_file_errors(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "worker_runtime",
            "--topic", "1",
            "--artifact", "x.pkl",
            "--custody", "managed",
            "--mnemonic-file", "k.txt",
        ],
    )
    monkeypatch.setenv("FORGE_API_KEY", "fk")
    with pytest.raises(SystemExit):
        main()


def test_main_local_without_mnemonic_file_errors(monkeypatch):
    # Symmetric with the managed branch: local custody requires --mnemonic-file, otherwise the SDK
    # would silently generate a throwaway wallet. Fail at arg-parse time instead.
    monkeypatch.setattr(
        "sys.argv",
        ["worker_runtime", "--topic", "1", "--artifact", "x.pkl", "--custody", "local"],
    )
    with pytest.raises(SystemExit):
        main()


def test_main_managed_without_forge_api_key_errors(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        ["worker_runtime", "--topic", "1", "--artifact", "x.pkl", "--custody", "managed"],
    )
    monkeypatch.delenv("FORGE_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        main()


def test_artifact_caller_legacy_nonce_named_nonce():
    def legacy(nonce):
        return float(nonce)

    assert _ArtifactCaller(legacy)(_FakeCtx(7)) == 7.0


def test_artifact_caller_legacy_nonce_named_ctx_is_not_misrouted():
    # A legacy int-taking fn whose parameter is named `ctx` must still receive the nonce, not the
    # RunContext object — the old name heuristic mis-routed exactly this case.
    seen = {}

    def legacy(ctx):
        seen["arg"] = ctx
        return float(ctx) + 1  # raises TypeError if handed a RunContext object

    assert _ArtifactCaller(legacy)(_FakeCtx(4)) == 5.0
    assert seen["arg"] == 4


def test_artifact_caller_modern_runcontext_named_run_ctx():
    # A modern fn that reads ctx.nonce, with a parameter name outside the old heuristic set.
    def modern(run_ctx):
        return float(run_ctx.nonce * 2)

    assert _ArtifactCaller(modern)(_FakeCtx(3)) == 6.0


def test_artifact_caller_annotated_modern_not_demoted_by_body_typeerror():
    # cubic: a RunContext-annotated artifact whose body raises TypeError on its first call must not
    # be misclassified as legacy (which would then pass an int where a RunContext is expected). The
    # annotation is authoritative, so the shape stays 'context' and the body error propagates.
    class RunContext:
        def __init__(self, nonce):
            self.nonce = nonce

    calls = []

    def modern(ctx: RunContext):
        calls.append(ctx)
        if len(calls) == 1:
            raise TypeError("transient error from the artifact body, not a signature mismatch")
        return float(ctx.nonce)

    caller = _ArtifactCaller(modern)
    with pytest.raises(TypeError):
        caller(_FakeCtx(1))
    # Still routed via the context form; the ctx object is passed on the retry, never an int nonce.
    assert caller(_FakeCtx(2)) == 2.0
    assert all(not isinstance(c, int) for c in calls)


def test_artifact_caller_unannotated_modern_body_typeerror_not_demoted():
    # An *unannotated* single-param modern artifact whose body raises TypeError on its first call
    # must not be permanently demoted to the legacy nonce form: the int fallback fails too, so the
    # original TypeError propagates and the shape stays unresolved (re-probed) instead of caching
    # the wrong legacy contract for the rest of the worker's life.
    calls = []

    def modern(ctx):  # unannotated -> probed at call time
        calls.append(ctx)
        if len(calls) == 1:
            raise TypeError("transient body error, not a signature mismatch")
        return float(ctx.nonce)

    caller = _ArtifactCaller(modern)
    with pytest.raises(TypeError, match="transient body error"):
        caller(_FakeCtx(1))
    # Not demoted: shape stays unresolved, so the next call probes the context form and succeeds.
    assert caller._expects_context is None
    assert caller(_FakeCtx(2)) == 2.0
    assert caller._expects_context is True


def test_artifact_caller_caches_modern_shape_without_reprobe():
    calls = []

    def modern(ctx):
        calls.append(ctx.nonce)
        return float(ctx.nonce)

    call = _ArtifactCaller(modern)
    call(_FakeCtx(1))
    call(_FakeCtx(2))
    # The RunContext form succeeded on the first probe, so the shape is cached and the second
    # call goes straight through — no fallback, each nonce seen exactly once.
    assert calls == [1, 2]


def test_annotated_context_shape_exact_name_not_substring():
    # A distinct type whose name merely *contains* "RunContext" must not be read as the modern
    # form (the old substring check misrouted exactly this).
    class MockRunContext:
        pass

    class RunContext:
        pass

    def fake(ctx: MockRunContext):
        return 0.0

    def real(ctx: RunContext):
        return 0.0

    def legacy(nonce: int):
        return 0.0

    assert _annotated_context_shape(fake) is False
    assert _annotated_context_shape(real) is True
    assert _annotated_context_shape(legacy) is False
    assert _annotated_context_shape(lambda ctx: ctx) is None  # unannotated -> probe at call time


# ---------------------------------------------------------------------------
# _load_api_key resolution order (added post-review)
# ---------------------------------------------------------------------------


def test_load_api_key_explicit_arg_wins(monkeypatch):
    """Explicit arg must win over env and file."""
    from allora_forge_builder_kit.worker_runtime import _load_api_key

    monkeypatch.setenv("ALLORA_API_KEY", "env-key")
    assert _load_api_key("explicit-key") == "explicit-key"


def test_load_api_key_env_takes_precedence_over_file(tmp_path, monkeypatch):
    """Env var must win over file fallback."""
    from allora_forge_builder_kit.worker_runtime import _load_api_key

    (tmp_path / ".allora_api_key").write_text("file-key")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ALLORA_API_KEY", "env-key")
    assert _load_api_key(None) == "env-key"


def test_load_api_key_whitespace_env_treated_as_absent(tmp_path, monkeypatch):
    """A whitespace-only ALLORA_API_KEY must fall back to the file, not be returned raw."""
    from allora_forge_builder_kit.worker_runtime import _load_api_key

    (tmp_path / ".allora_api_key").write_text("file-key")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ALLORA_API_KEY", "   ")
    assert _load_api_key(None) == "file-key"


def test_load_api_key_falls_back_to_file(tmp_path, monkeypatch):
    """When env is unset, _load_api_key must read from the .allora_api_key file."""
    from allora_forge_builder_kit.worker_runtime import _load_api_key

    (tmp_path / ".allora_api_key").write_text("file-key\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ALLORA_API_KEY", raising=False)
    assert _load_api_key(None) == "file-key"
