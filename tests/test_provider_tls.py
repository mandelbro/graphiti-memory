"""Batch 3 (spec tests 21-28): custom CA bundles (D7, E5, E6).

Spec: docs/discovery/independent-llm-embedder-providers.md.
No network: SDK clients are patched in the module that builds them.
"""

import datetime
import os
import re
import ssl
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import openai
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

from src.config import openai_clients, tls
from src.config.embedder_config import GraphitiEmbedderConfig
from src.config.llm_config import GraphitiLLMConfig

pytestmark = pytest.mark.unit

CA_COMMON_NAME = "graphiti-test-ca"
SRC_DIR = Path(__file__).resolve().parent.parent / "src"


@pytest.fixture(scope="module")
def ca_pem_bytes() -> bytes:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, CA_COMMON_NAME)])
    now = datetime.datetime.now(datetime.UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=30))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )
    return cert.public_bytes(serialization.Encoding.PEM)


@pytest.fixture
def ca_file(tmp_path, ca_pem_bytes) -> str:
    path = tmp_path / "corp-ca.pem"
    path.write_bytes(ca_pem_bytes)
    return str(path)


@pytest.fixture
def ca_dir(tmp_path, ca_pem_bytes) -> str:
    directory = tmp_path / "ca-dir"
    directory.mkdir()
    (directory / "corp-ca.pem").write_bytes(ca_pem_bytes)
    return str(directory)


def _assert_strict_verification(context: ssl.SSLContext) -> None:
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname is True


def test_21_ca_file_context_trusts_the_bundle_and_verifies(ca_file):
    context = tls.ssl_context_for(ca_file)

    _assert_strict_verification(context)
    subjects = [rdn for cert in context.get_ca_certs() for rdn in cert["subject"]]
    assert (("commonName", CA_COMMON_NAME),) in subjects


def test_22_ca_directory_is_loaded_via_capath_and_verifies(ca_dir, monkeypatch):
    calls: list[dict] = []
    real = ssl.create_default_context

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(tls.ssl, "create_default_context", spy)

    context = tls.ssl_context_for(ca_dir)

    _assert_strict_verification(context)
    assert calls[-1].get("capath") == ca_dir
    assert calls[-1].get("cafile") is None


def test_23_no_bundle_means_sdk_default_client():
    assert tls.openai_http_client(None) is None


async def test_23b_bundle_builds_an_sdk_default_client_with_strict_verify(
    ca_file, monkeypatch
):
    captured: dict = {}
    real = tls.DefaultAsyncHttpxClient

    def spy(**kwargs):
        captured.update(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(tls, "DefaultAsyncHttpxClient", spy)

    client = tls.openai_http_client(ca_file)
    try:
        assert isinstance(client, httpx.AsyncClient)
        assert isinstance(captured["verify"], ssl.SSLContext)
        _assert_strict_verification(captured["verify"])
        # Outcome: the bundle itself is what the client trusts, not the system store.
        subjects = [r for c in captured["verify"].get_ca_certs() for r in c["subject"]]
        assert (("commonName", CA_COMMON_NAME),) in subjects
        # SDK defaults survive (a bare httpx.AsyncClient would use a 5s timeout).
        assert client.timeout == openai.DEFAULT_TIMEOUT
        assert client.follow_redirects is True
    finally:
        assert client is not None
        await client.aclose()


@pytest.fixture
def role_env(provider_env, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-SENTINEL-never-log")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://az.test")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT_NAME", "deploy")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2024-10-21")
    return provider_env


def _write_provider_yaml(config_dir, provider: str, role: str, lines: str) -> None:
    body = f"{role}:\n" + "".join(f"  {line}\n" for line in lines.splitlines())
    (config_dir / "providers" / f"{provider}.local.yml").write_text(body)


CASES = [
    ("openai", "llm", "AsyncOpenAI", "", False),
    ("openai", "embedder", "AsyncOpenAI", "", False),
    ("azure_openai", "llm", "AsyncAzureOpenAI", "", False),
    # dimension set so the OpenAIEmbedder-wrapping-AsyncAzureOpenAI path is taken
    ("azure_openai", "embedder", "AsyncAzureOpenAI", "dimension: 1536\n", False),
    # managed identity is a second AsyncAzureOpenAI call site; D7 forbids a second path
    ("azure_openai", "llm", "AsyncAzureOpenAI", "", True),
    ("azure_openai", "embedder", "AsyncAzureOpenAI", "dimension: 1536\n", True),
    # E17 (Revision 6): an azure embedder without a dimension no longer loads, so its no-dimension
    # managed-identity case was removed; the dim case above covers the same client path.
]
CASE_IDS = [
    "openai-llm",
    "openai-embedder",
    "azure-llm",
    "azure-embedder",
    "azure-llm-managed-identity",
    "azure-embedder-dim-managed-identity",
]


def _build(role: str):
    config_cls = GraphitiLLMConfig if role == "llm" else GraphitiEmbedderConfig
    return config_cls.from_yaml_and_env().create_client()


def _assert_auth_branch(sdk, sdk_name, managed_identity):
    """Pin which constructor branch ran, so MI cases can't silently use the key branch."""
    if sdk_name != "AsyncAzureOpenAI":
        return
    kwargs = sdk.call_args.kwargs
    if managed_identity:
        assert "azure_ad_token_provider" in kwargs
        assert "api_key" not in kwargs
    else:
        assert "api_key" in kwargs
        assert "azure_ad_token_provider" not in kwargs


def _arrange(role_env, monkeypatch, provider, role, extra, managed_identity):
    monkeypatch.setenv(f"{role.upper()}_PROVIDER", provider)
    if managed_identity:
        monkeypatch.setenv("AZURE_OPENAI_USE_MANAGED_IDENTITY", "true")
        monkeypatch.setattr(
            openai_clients, "create_azure_credential_token_provider", MagicMock()
        )


@pytest.mark.parametrize(
    "provider, role, sdk_name, extra, managed_identity", CASES, ids=CASE_IDS
)
def test_24_every_openai_client_gets_the_http_client_from_openai_http_client(
    role_env, monkeypatch, ca_file, provider, role, sdk_name, extra, managed_identity
):
    _arrange(role_env, monkeypatch, provider, role, extra, managed_identity)
    _write_provider_yaml(role_env, provider, role, f"ca_bundle: {ca_file}\n{extra}")
    http_client = object()
    sdk = MagicMock()
    helper = MagicMock(return_value=http_client)
    monkeypatch.setattr(openai_clients, sdk_name, sdk)
    monkeypatch.setattr(openai_clients, "openai_http_client", helper)

    _build(role)

    helper.assert_called_once_with(ca_file)
    assert sdk.call_args.kwargs["http_client"] is http_client
    _assert_auth_branch(sdk, sdk_name, managed_identity)


@pytest.mark.parametrize(
    "provider, role, sdk_name, extra, managed_identity", CASES, ids=CASE_IDS
)
def test_25_without_a_bundle_the_same_path_passes_none(
    role_env, monkeypatch, provider, role, sdk_name, extra, managed_identity
):
    _arrange(role_env, monkeypatch, provider, role, extra, managed_identity)
    if extra:
        _write_provider_yaml(role_env, provider, role, extra)
    sdk = MagicMock()
    helper = MagicMock(return_value=None)
    monkeypatch.setattr(openai_clients, sdk_name, sdk)
    monkeypatch.setattr(openai_clients, "openai_http_client", helper)

    _build(role)

    helper.assert_called_once_with(None)
    assert "http_client" in sdk.call_args.kwargs
    assert sdk.call_args.kwargs["http_client"] is None
    _assert_auth_branch(sdk, sdk_name, managed_identity)


@pytest.mark.parametrize("provider", ["openai", "azure_openai"])
@pytest.mark.parametrize("role", ["llm", "embedder"])
def test_26_missing_ca_bundle_path_fails_at_config_load(
    role_env, monkeypatch, role, provider
):
    monkeypatch.setenv(f"{role.upper()}_PROVIDER", provider)
    monkeypatch.setenv("AZURE_OPENAI_EMBEDDING_ENDPOINT", "https://az.test")
    monkeypatch.setenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME", "deploy")
    missing = str(role_env / "nope.pem")
    _write_provider_yaml(role_env, provider, role, f"ca_bundle: {missing}")
    config_cls = GraphitiLLMConfig if role == "llm" else GraphitiEmbedderConfig

    with pytest.raises(ValueError) as exc:
        config_cls.from_yaml_and_env()

    assert role in str(exc.value)
    assert missing in str(exc.value)


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read anything")
def test_26b_unreadable_ca_bundle_fails_at_config_load(role_env, monkeypatch, ca_file):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    _write_provider_yaml(role_env, "openai", "llm", f"ca_bundle: {ca_file}")
    os.chmod(ca_file, 0)
    try:
        with pytest.raises(ValueError) as exc:
            GraphitiLLMConfig.from_yaml_and_env()
    finally:
        os.chmod(ca_file, 0o600)

    assert ca_file in str(exc.value)


@pytest.mark.parametrize("role", ["llm", "embedder"])
def test_27_ca_bundle_on_an_ollama_role_is_an_error(role_env, ca_file, role):
    _write_provider_yaml(role_env, "ollama", role, f"ca_bundle: {ca_file}")
    config_cls = GraphitiLLMConfig if role == "llm" else GraphitiEmbedderConfig

    with pytest.raises(ValueError, match="only supported for openai and azure_openai"):
        config_cls.from_yaml_and_env()


@pytest.mark.parametrize(
    "forbidden",
    [
        r"verify\s*=\s*(False|0)\b",
        r"CERT_NONE",
        r"check_hostname\s*=\s*False",
        r"verify_mode\s*=\s*(0|ssl\.CERT_NONE)",
    ],
)
def test_28_src_never_disables_certificate_verification(forbidden):
    pattern = re.compile(forbidden)
    offenders = [
        str(path.relative_to(SRC_DIR))
        for path in SRC_DIR.rglob("*.py")
        if pattern.search(path.read_text())
    ]

    assert offenders == []
