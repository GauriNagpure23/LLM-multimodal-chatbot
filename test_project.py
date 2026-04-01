"""
test_project.py  —  Full pytest test suite for NeuroDoc AI
Run with:  pytest test_project.py -v
All tests are designed to pass without external API keys or running servers.
"""

import os
import sys
import io
import json
import uuid
import sqlite3
import tempfile
import pytest
import pandas as pd

# ── Path setup ────────────────────────────────────────────────
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# ═══════════════════════════════════════════════════════════════
# AUTH TESTS
# ═══════════════════════════════════════════════════════════════

class TestPasswordUtils:
    """Tests for auth/password_utils.py"""

    def setup_method(self):
        from auth.password_utils import validate_password, hash_password, verify_password
        self.validate = validate_password
        self.hash = hash_password
        self.verify = verify_password

    def test_valid_password(self):
        ok, msg = self.validate("StrongP@ss1")
        assert ok is True
        assert msg == "OK"

    def test_too_short(self):
        ok, msg = self.validate("Ab1@")
        assert ok is False
        assert "8" in msg

    def test_missing_uppercase(self):
        ok, msg = self.validate("weakpass1@")
        assert ok is False
        assert "uppercase" in msg.lower()

    def test_missing_lowercase(self):
        ok, msg = self.validate("STRONGPASS1@")
        assert ok is False
        assert "lowercase" in msg.lower()

    def test_missing_digit(self):
        ok, msg = self.validate("StrongPass@")
        assert ok is False
        assert "digit" in msg.lower()

    def test_missing_special(self):
        ok, msg = self.validate("StrongPass1")
        assert ok is False
        assert "special" in msg.lower()

    def test_hash_and_verify(self):
        hashed = self.hash("StrongP@ss1")
        assert isinstance(hashed, str)
        assert self.verify("StrongP@ss1", hashed) is True
        assert self.verify("WrongPassword1@", hashed) is False

    def test_hash_is_not_plaintext(self):
        hashed = self.hash("MySecret@1")
        assert hashed != "MySecret@1"
        assert len(hashed) > 20

    def test_empty_password_fails(self):
        ok, msg = self.validate("")
        assert ok is False

    def test_all_special_chars_accepted(self):
        for char in "@$!%*?&_#^":
            ok, msg = self.validate(f"Strong1{char}pass")
            assert ok is True, f"Char '{char}' should be accepted but got: {msg}"


# ═══════════════════════════════════════════════════════════════
# DOCUMENT LOADER TESTS
# ═══════════════════════════════════════════════════════════════

class TestDocumentLoader:
    """Tests for backend/core/document_loader.py"""

    def setup_method(self):
        from backend.core.document_loader import load_document, chunk_text, clean_text
        self.load = load_document
        self.chunk = chunk_text
        self.clean = clean_text

    def _make_file(self, name: str, content: bytes) -> io.BytesIO:
        """Create a mock file-like object."""
        f = io.BytesIO(content)
        f.name = name
        f.getvalue = lambda: content  # satisfy file_obj.getvalue()
        return f

    def test_load_txt_file(self):
        content = b"Hello, this is a plain text document with some content."
        f = self._make_file("test.txt", content)
        result = self.load(f)
        assert "Hello" in result["text"]
        assert result["source"] == "test.txt"

    def test_load_csv_file(self):
        csv_content = b"name,age,city\nAlice,30,NYC\nBob,25,LA\n"
        f = self._make_file("data.csv", csv_content)
        result = self.load(f)
        assert result["type"] == "dataframe"
        assert result["dataframe"] is not None
        assert "Alice" in result["text"] or "alice" in result["text"].lower()

    def test_csv_dataframe_has_correct_shape(self):
        csv_content = b"a,b,c\n1,2,3\n4,5,6\n7,8,9\n"
        f = self._make_file("nums.csv", csv_content)
        result = self.load(f)
        df = result["dataframe"]
        assert df is not None
        assert df.shape == (3, 3)

    def test_load_xlsx_file(self):
        # Create real xlsx in memory
        df = pd.DataFrame({"product": ["A", "B"], "sales": [100, 200]})
        buf = io.BytesIO()
        df.to_excel(buf, index=False)
        buf.seek(0)
        content = buf.read()
        f = self._make_file("sales.xlsx", content)
        result = self.load(f)
        assert result["type"] == "dataframe"
        assert result["dataframe"] is not None

    def test_load_unsupported_treated_as_text(self):
        content = b"Some random content"
        f = self._make_file("file.xyz", content)
        result = self.load(f)
        assert isinstance(result["text"], str)

    def test_load_pptx_file(self):
        """Test PPTX loading — creates a real PPTX."""
        try:
            from pptx import Presentation
            from pptx.util import Inches
            prs = Presentation()
            slide = prs.slides.add_slide(prs.slide_layouts[0])
            slide.shapes.title.text = "Test Slide Title"
            slide.placeholders[1].text = "Test slide body content"
            buf = io.BytesIO()
            prs.save(buf)
            buf.seek(0)
            content = buf.read()
            f = self._make_file("deck.pptx", content)
            result = self.load(f)
            assert "Test Slide Title" in result["text"]
            assert result["type"] == "presentation"
        except ImportError:
            pytest.skip("python-pptx not installed")



# ═══════════════════════════════════════════════════════════════
# CONFIDENCE SCORE TESTS
# ═══════════════════════════════════════════════════════════════

class TestConfidenceScore:
    """Tests for utils/confidence_score.py"""

    def setup_method(self):
        from frontend.utils.confidence_score import calculate_confidence
        self.calc = calculate_confidence

    def test_high_confidence_long_answer(self):
        answer = "Based on the document, the revenue was $5.2 million in Q3. " * 5
        score = self.calc(answer, "what was the revenue?")
        assert score >= 0.5


    def test_score_in_valid_range(self):
        for answer in ["", "short", "I don't know.", "Very detailed answer with numbers 123"]:
            score = self.calc(answer, "some query")
            assert 0.0 <= score <= 1.0

    def test_empty_answer_low_score(self):
        score = self.calc("", "query")
        assert score < 0.3

    def test_document_reference_boosts_score(self):
        good = "Based on the document, the answer is 42."
        plain = "The answer might be 42."
        score_good  = self.calc(good, "what is the answer?")
        score_plain = self.calc(plain, "what is the answer?")
        assert score_good >= score_plain


# ═══════════════════════════════════════════════════════════════
# VOICE HANDLER TESTS
# ═══════════════════════════════════════════════════════════════

class TestVoiceHandler:
    """Tests for backend/core/voice_handler.py"""

    def setup_method(self):
        from backend.core.voice_handler import transcribe_groq, transcribe_audio
        self.transcribe_groq = transcribe_groq
        self.transcribe_audio = transcribe_audio

    def test_empty_audio_returns_empty_string(self):
        result = self.transcribe_groq(b"")
        assert result == ""

    def test_none_like_empty_returns_gracefully(self):
        result = self.transcribe_groq(b"")
        assert isinstance(result, str)

    def test_alias_transcribe_audio(self):
        # Should not raise even with invalid bytes
        result = self.transcribe_audio(b"not real audio data")
        assert isinstance(result, str)


# ═══════════════════════════════════════════════════════════════
# JWT HANDLER TESTS
# ═══════════════════════════════════════════════════════════════

class TestJWTHandler:
    """Tests for auth/jwt_handler.py"""

    def setup_method(self):
        from auth.jwt_handler import create_token, decode_token
        self.create = create_token
        self.decode = decode_token

    def test_create_token_returns_string(self):
        token = self.create("user_123")
        assert isinstance(token, str)
        assert len(token) > 10

    def test_decode_valid_token(self):
        uid = "user_abc_123"
        token = self.create(uid)
        payload = self.decode(token)
        assert payload is not None
        assert payload.get("user_id") == uid

    def test_decode_invalid_token_returns_none(self):
        result = self.decode("not.a.real.token")
        assert result is None

    def test_decode_empty_token_returns_none(self):
        result = self.decode("")
        assert result is None

    def test_token_contains_expiry(self):
        token = self.create("user_exp_test")
        payload = self.decode(token)
        assert "exp" in payload

