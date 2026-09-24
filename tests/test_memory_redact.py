from yaadein.redact import redact


def test_redacts_aws_access_key():
    out = redact("creds: AKIAIOSFODNN7EXAMPLE done")
    assert "AKIAIOSFODNN7EXAMPLE" not in out
    assert "done" in out


def test_redacts_key_value_assignments():
    out = redact("api_key = sk_live_abc123 and password: hunter2")
    assert "sk_live_abc123" not in out
    assert "hunter2" not in out


def test_redacts_bearer_tokens():
    out = redact("Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9")
    assert "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9" not in out


def test_redacts_private_key_blocks():
    block = "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKC\n-----END RSA PRIVATE KEY-----"
    out = redact(f"here {block} there")
    assert "MIIEowIBAAKC" not in out
    assert "there" in out


def test_redacts_github_and_openai_style_tokens():
    out = redact("use ghp_16C7e42F292c6912E7710c838347Ae178B4a and sk-proj-abcdefghij1234567890")
    assert "ghp_16C7e42F292c6912E7710c838347Ae178B4a" not in out
    assert "sk-proj-abcdefghij1234567890" not in out


def test_redacts_long_high_entropy_tokens():
    out = redact("token was g9X2kQ7vZp4mW8rT1nB5cY3hL6jD0aFs")
    assert "g9X2kQ7vZp4mW8rT1nB5cY3hL6jD0aFs" not in out


def test_leaves_normal_prose_and_paths_alone():
    text = "The user prefers pytest; config lives in /Users/me/workplace/rag-pipeline/config.py"
    assert redact(text) == text


def test_redacts_snake_case_prefixed_labels():
    out = redact("aws_secret_access_key: wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY")
    assert "wJalrXUtnFEMI" not in out


def test_redacts_suffixed_labels():
    out = redact("db_password=hunter2 and stripe_secret_key=abc123xyz")
    assert "hunter2" not in out
    assert "abc123xyz" not in out


def test_redacts_unlabeled_stripe_style_keys():
    out = redact("charge it with sk_live_abc123def456 quickly")
    assert "sk_live_abc123def456" not in out


def test_comma_joined_pairs_redacted_independently():
    out = redact("password=hunter2,api_key=abc123xyz")
    assert "hunter2" not in out
    assert "abc123xyz" not in out
    assert "api_key" in out  # second label survives


def test_redacts_hex_keys_the_entropy_check_cannot_see():
    # Hex entropy tops out at exactly 4.0, so only the explicit pattern catches these (e.g. Serper keys).
    key = "3f9a0c1e5b7d2a4c6e8f0a1b3c5d7e9f1a2b3c4d"
    out = redact(f"API key for serper {key} thanks")
    assert key not in out
    assert "thanks" in out


def test_leaves_short_hex_like_commit_ids_alone():
    assert "abc1234" in redact("fixed in commit abc1234")


def test_redacts_exact_values_of_secret_environment_variables(monkeypatch):
    monkeypatch.setenv("SOME_SERVICE_API_KEY", "plain-looking-secret-2026")
    monkeypatch.setenv("SOME_SERVICE_URL", "http://localhost:9999/not-secret")
    out = redact("I pasted plain-looking-secret-2026 by mistake; server at http://localhost:9999/not-secret")
    assert "plain-looking-secret-2026" not in out
    assert "http://localhost:9999/not-secret" in out, "non-secret variables are left alone"
