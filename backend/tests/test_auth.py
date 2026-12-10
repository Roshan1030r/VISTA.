import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend import auth, storage
from backend.main import app


class TestVistaLocalAuth(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.tmp_dir.name)
        self.users_file = self.data_dir / "users.json"
        self.secret_file = self.data_dir / ".secret_key"
        self.revoked_file = self.data_dir / "revoked_tokens.json"

        self.patches = [
            patch.object(storage, "DATA_DIR", self.data_dir),
            patch.object(storage, "USERS_FILE", self.users_file),
            patch.object(storage, "SECRET_KEY_FILE", self.secret_file),
            patch.object(storage, "REVOKED_TOKENS_FILE", self.revoked_file),
        ]
        for p in self.patches:
            p.start()

        storage.ensure_data_dir()
        self.client = TestClient(app)

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp_dir.cleanup()

    def _sample_signup(self, email="alex.vista@gmail.com"):
        return {
            "full_name": "Alex Rivera",
            "email": email,
            "password": "StrongPassword!123",
            "confirm_password": "StrongPassword!123",
            "security_question": "What was the name of your first school?",
            "security_answer": "Lincoln High",
        }

    def test_protected_routes_require_authentication(self):
        res_me = self.client.get("/api/auth/me")
        self.assertEqual(res_me.status_code, 401)

        res_dash = self.client.get("/api/dashboard/session")
        self.assertEqual(res_dash.status_code, 401)

    def test_signup_hashes_secrets_and_authenticates(self):
        res = self.client.post("/api/auth/signup", json=self._sample_signup())
        self.assertEqual(res.status_code, 201)
        body = res.json()
        self.assertEqual(body["user"]["full_name"], "Alex Rivera")
        self.assertEqual(body["user"]["email"], "alex.vista@gmail.com")
        self.assertIn("vista_session", res.cookies)

        # Verify backend/data/users.json stores Argon2 hashes, never plain text
        stored = json.loads(self.users_file.read_text(encoding="utf-8"))
        self.assertEqual(len(stored), 1)
        record = stored[0]
        self.assertNotEqual(record["password_hash"], "StrongPassword!123")
        self.assertTrue(record["password_hash"].startswith("$argon2"))
        self.assertNotEqual(record["security_answer_hash"], "Lincoln High")
        self.assertTrue(record["security_answer_hash"].startswith("$argon2"))
        self.assertTrue(auth.verify_secret(record["password_hash"], "StrongPassword!123"))
        self.assertTrue(auth.verify_secret(record["security_answer_hash"], "lincoln high"))

    def test_gmail_and_password_validation(self):
        bad_email = self._sample_signup(email="alex@yahoo.com")
        res = self.client.post("/api/auth/signup", json=bad_email)
        self.assertEqual(res.status_code, 422)

        mismatch = self._sample_signup()
        mismatch["confirm_password"] = "DifferentPassword!1"
        res2 = self.client.post("/api/auth/signup", json=mismatch)
        self.assertEqual(res2.status_code, 400)

    def test_duplicate_registration_prevented(self):
        res1 = self.client.post("/api/auth/signup", json=self._sample_signup())
        self.assertEqual(res1.status_code, 201)

        # Case-variant Gmail must still be rejected as duplicate
        res2 = self.client.post(
            "/api/auth/signup",
            json=self._sample_signup(email="Alex.Vista@Gmail.com"),
        )
        self.assertEqual(res2.status_code, 409)

    def test_login_validation_persistence_and_logout(self):
        self.client.post("/api/auth/signup", json=self._sample_signup())
        self.client.post("/api/auth/logout")

        # Incorrect password fails
        bad_login = self.client.post(
            "/api/auth/login",
            json={"email": "alex.vista@gmail.com", "password": "WrongPassword", "remember_me": True},
        )
        self.assertEqual(bad_login.status_code, 401)

        # Unknown account fails
        unknown_login = self.client.post(
            "/api/auth/login",
            json={"email": "nobody@gmail.com", "password": "StrongPassword!123", "remember_me": False},
        )
        self.assertEqual(unknown_login.status_code, 401)

        # Correct login succeeds and sets session cookie
        good_login = self.client.post(
            "/api/auth/login",
            json={"email": "alex.vista@gmail.com", "password": "StrongPassword!123", "remember_me": True},
        )
        self.assertEqual(good_login.status_code, 200)
        session_cookie = good_login.cookies.get("vista_session")
        self.assertIsNotNone(session_cookie)

        # Simulate server restart (new TestClient reading persisted .secret_key & users.json)
        fresh_client = TestClient(app)
        fresh_client.cookies.set("vista_session", session_cookie)
        me_res = fresh_client.get("/api/auth/me")
        self.assertEqual(me_res.status_code, 200)
        self.assertEqual(me_res.json()["user"]["email"], "alex.vista@gmail.com")

        dash_res = fresh_client.get("/api/dashboard/session")
        self.assertEqual(dash_res.status_code, 200)

        # Logout clears session cookie and revokes access
        out_res = fresh_client.post("/api/auth/logout")
        self.assertEqual(out_res.status_code, 200)
        after_logout = fresh_client.get("/api/auth/me")
        self.assertEqual(after_logout.status_code, 401)


if __name__ == "__main__":
    unittest.main()
