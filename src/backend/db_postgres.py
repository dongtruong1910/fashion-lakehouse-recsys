"""PostgreSQL 16 ACID OLTP Store for Fashion E-Commerce Demo (`app_users`, `app_cart_items`, `app_orders`, `app_order_items`).

Implements Section 4.7 of `member2_wp6_backend_serving_brief.md` and `DATA_CONTRACTS.md` Section 6.
Uses `psycopg` (`psycopg[binary]`) with PBKDF2-HMAC-SHA256 salted password hashing and strict ACID
transactions for order creation (`create_order_from_cart`).
"""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import hashlib
import hmac
import os
import secrets
from typing import Any, Callable
import uuid

from src.recsys.feature_utils import age_to_bucket
from src.utils.id_utils import normalize_article_id

PBKDF2_ITERATIONS: int = 100_000


class DuplicateUsernameError(Exception):
    """Raised when registering a username that already exists."""


class InvalidCredentialsError(Exception):
    """Raised when login username or password is invalid."""


class UserNotFoundError(Exception):
    """Raised when a referenced `user_id` does not exist."""


class EmptyCartError(Exception):
    """Raised when attempting to place an order with an empty cart."""


def hash_password(password: str, salt_hex: str | None = None) -> str:
    """Hash a plaintext password using PBKDF2-HMAC-SHA256 with a random 16-byte salt."""
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Constant-time verification for PBKDF2-HMAC-SHA256 hashes."""
    try:
        scheme, iter_str, salt_hex, hash_hex = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def generate_access_token(user_id: str, customer_id: str, secret_key: str | None = None) -> str:
    """Generate a compact HMAC-SHA256 signed bearer token for demo authentication."""
    key = (secret_key or os.getenv("AUTH_SECRET_KEY", "fashion-lakehouse-demo-secret")).encode("utf-8")
    payload = f"{user_id}:{customer_id}".encode("utf-8")
    sig = hmac.new(key, payload, hashlib.sha256).digest()
    raw = payload + b"." + sig
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _validate_uuid(raw_id: str, field_name: str = "user_id") -> str:
    try:
        return str(uuid.UUID(str(raw_id).strip()))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError(f"Invalid {field_name} '{raw_id}': must be a valid UUID.") from exc


def _format_iso(dt_val: Any) -> str:
    if isinstance(dt_val, datetime):
        if dt_val.tzinfo is None:
            dt_val = dt_val.replace(tzinfo=timezone.utc)
        return dt_val.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return str(dt_val)


class PostgresOLTPStore:
    """ACID OLTP repository backed by PostgreSQL 16 (`psycopg`)."""

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        dbname: str | None = None,
        user: str | None = None,
        password: str | None = None,
        connect_timeout: int = 3,
        connection_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.host = host or os.getenv("POSTGRES_HOST", "localhost")
        self.port = int(port or os.getenv("POSTGRES_PORT", "5432"))
        self.dbname = dbname or os.getenv("POSTGRES_DB", "fashion_app")
        self.user = user or os.getenv("POSTGRES_USER", "fashion_user")
        self.password = password or os.getenv("POSTGRES_PASSWORD", "fashion_pass")
        self.connect_timeout = int(connect_timeout)
        self._connection_factory = connection_factory

    def _connect(self) -> Any:
        if self._connection_factory is not None:
            return self._connection_factory()
        import psycopg

        return psycopg.connect(
            host=self.host,
            port=self.port,
            dbname=self.dbname,
            user=self.user,
            password=self.password,
            connect_timeout=self.connect_timeout,
            autocommit=False,
        )

    def check_ready(self) -> dict[str, Any]:
        """Ping PostgreSQL with `SELECT 1` without raising unhandled exceptions."""
        try:
            conn = self._connect()
            try:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
                    cur.fetchone()
                return {
                    "status": "ok",
                    "host": self.host,
                    "port": self.port,
                    "db": self.dbname,
                }
            finally:
                conn.close()
        except Exception as exc:
            return {
                "status": "error",
                "host": self.host,
                "port": self.port,
                "db": self.dbname,
                "error": str(exc),
            }

    def register_user(
        self,
        username: str,
        password: str,
        age: int | None = 25,
    ) -> dict[str, Any]:
        clean_user = username.strip()
        if not clean_user:
            raise ValueError("username must be non-empty.")

        user_id = str(uuid.uuid4())
        customer_id = f"demo_{uuid.uuid4().hex[:12]}"
        pw_hash = hash_password(password)
        age_bucket = age_to_bucket(age)

        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT 1 FROM app_users WHERE username = %s", (clean_user,))
                if cur.fetchone() is not None:
                    raise DuplicateUsernameError(f"Username '{clean_user}' already exists.")
                cur.execute(
                    """
                    INSERT INTO app_users (user_id, username, password_hash, customer_id, age, age_bucket)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (user_id, clean_user, pw_hash, customer_id, age, age_bucket),
                )
            conn.commit()
        except DuplicateUsernameError:
            conn.rollback()
            raise
        except Exception as exc:
            conn.rollback()
            if "unique" in str(exc).lower() or "duplicate" in str(exc).lower():
                raise DuplicateUsernameError(f"Username '{clean_user}' already exists.") from exc
            raise
        finally:
            conn.close()

        return {
            "user_id": user_id,
            "username": clean_user,
            "customer_id": customer_id,
            "age": age,
            "age_bucket": age_bucket,
            "access_token": generate_access_token(user_id, customer_id),
        }

    def authenticate_user(self, username: str, password: str) -> dict[str, Any]:
        clean_user = username.strip()
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT user_id, username, password_hash, customer_id, age, age_bucket
                    FROM app_users
                    WHERE username = %s
                    """,
                    (clean_user,),
                )
                row = cur.fetchone()
        finally:
            conn.close()

        if row is None:
            raise InvalidCredentialsError("Invalid username or password.")

        user_id, db_username, pw_hash, customer_id, age, age_bucket = row
        if not verify_password(password, str(pw_hash)):
            raise InvalidCredentialsError("Invalid username or password.")

        uid_str = str(user_id)
        cid_str = str(customer_id)
        return {
            "user_id": uid_str,
            "username": str(db_username),
            "customer_id": cid_str,
            "age": int(age) if age is not None else None,
            "age_bucket": str(age_bucket or age_to_bucket(age)),
            "access_token": generate_access_token(uid_str, cid_str),
        }

    def get_user_by_id(self, user_id: str) -> dict[str, Any] | None:
        uid = _validate_uuid(user_id, "user_id")
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT user_id, username, customer_id, age, age_bucket
                    FROM app_users
                    WHERE user_id = %s
                    """,
                    (uid,),
                )
                row = cur.fetchone()
        finally:
            conn.close()

        if row is None:
            return None
        return {
            "user_id": str(row[0]),
            "username": str(row[1]),
            "customer_id": str(row[2]),
            "age": int(row[3]) if row[3] is not None else None,
            "age_bucket": str(row[4] or age_to_bucket(row[3])),
        }

    @staticmethod
    def _enrich_line_item(
        article_id: str,
        quantity: int,
        unit_price: float,
        catalog_store: Any | None,
    ) -> dict[str, Any]:
        norm_aid = normalize_article_id(article_id)
        meta = catalog_store.get_item(norm_aid) if catalog_store is not None else None
        meta = meta or {}
        qty = int(quantity)
        price = round(max(0.0, float(unit_price)), 6)
        subtotal = round(qty * price, 6)
        return {
            "article_id": norm_aid,
            "prod_name": str(meta.get("prod_name", "")),
            "detector_class": str(meta.get("detector_class", "other")),
            "colour_group_name": str(meta.get("colour_group_name", "")),
            "image_rel_path": str(meta.get("image_rel_path", "")),
            "quantity": qty,
            "unit_price": price,
            "subtotal": subtotal,
        }

    def _fetch_cart_on_cursor(
        self,
        cur: Any,
        user_id: str,
        catalog_store: Any | None,
    ) -> dict[str, Any]:
        cur.execute(
            """
            SELECT article_id, quantity, unit_price
            FROM app_cart_items
            WHERE user_id = %s
            ORDER BY added_at DESC, cart_item_id DESC
            """,
            (user_id,),
        )
        rows = cur.fetchall() or []
        items = [
            self._enrich_line_item(str(r[0]).strip(), int(r[1]), float(r[2]), catalog_store)
            for r in rows
        ]
        total_items = sum(it["quantity"] for it in items)
        total_amount = round(sum(it["subtotal"] for it in items), 6)
        return {
            "user_id": user_id,
            "items": items,
            "total_items": total_items,
            "total_amount": total_amount,
        }

    def get_cart(self, user_id: str, catalog_store: Any | None = None) -> dict[str, Any]:
        uid = _validate_uuid(user_id, "user_id")
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                return self._fetch_cart_on_cursor(cur, uid, catalog_store)
        finally:
            conn.close()

    def upsert_cart_item(
        self,
        user_id: str,
        article_id: str | int,
        quantity: int,
        unit_price: float,
        catalog_store: Any | None = None,
    ) -> tuple[dict[str, Any], str]:
        """Upsert item into `app_cart_items` and return `(latest_cart_dict, customer_id)`."""
        uid = _validate_uuid(user_id, "user_id")
        norm_aid = normalize_article_id(article_id)
        qty = int(quantity)
        if qty <= 0:
            raise ValueError("quantity must be > 0.")
        price = round(max(0.0, float(unit_price)), 4)

        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT customer_id FROM app_users WHERE user_id = %s", (uid,))
                u_row = cur.fetchone()
                if u_row is None:
                    raise UserNotFoundError(f"User '{uid}' not found.")
                customer_id = str(u_row[0])

                cur.execute(
                    """
                    INSERT INTO app_cart_items (user_id, article_id, quantity, unit_price)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (user_id, article_id)
                    DO UPDATE SET
                        quantity = app_cart_items.quantity + EXCLUDED.quantity,
                        unit_price = EXCLUDED.unit_price,
                        added_at = NOW()
                    """,
                    (uid, norm_aid, qty, price),
                )
                cart = self._fetch_cart_on_cursor(cur, uid, catalog_store)
            conn.commit()
            return cart, customer_id
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def remove_cart_item(
        self,
        user_id: str,
        article_id: str | int,
        catalog_store: Any | None = None,
    ) -> dict[str, Any]:
        uid = _validate_uuid(user_id, "user_id")
        norm_aid = normalize_article_id(article_id)
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM app_cart_items WHERE user_id = %s AND article_id = %s",
                    (uid, norm_aid),
                )
                cart = self._fetch_cart_on_cursor(cur, uid, catalog_store)
            conn.commit()
            return cart
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def set_cart_item_quantity(
        self,
        user_id: str,
        article_id: str | int,
        quantity: int,
        catalog_store: Any | None = None,
    ) -> dict[str, Any]:
        """Set exact quantity for a cart item (or delete it if `quantity <= 0`)."""
        uid = _validate_uuid(user_id, "user_id")
        norm_aid = normalize_article_id(article_id)
        qty = int(quantity)
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                if qty <= 0:
                    cur.execute(
                        "DELETE FROM app_cart_items WHERE user_id = %s AND article_id = %s",
                        (uid, norm_aid),
                    )
                else:
                    cur.execute(
                        """
                        UPDATE app_cart_items
                        SET quantity = %s, added_at = NOW()
                        WHERE user_id = %s AND article_id = %s
                        """,
                        (qty, uid, norm_aid),
                    )
                cart = self._fetch_cart_on_cursor(cur, uid, catalog_store)
            conn.commit()
            return cart
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def create_order_from_cart(
        self,
        user_id: str,
        sales_channel_id: int = 2,
        catalog_store: Any | None = None,
        after_order_insert_hook: Callable[[], None] | None = None,
    ) -> tuple[dict[str, Any], str]:
        """Atomically convert cart into a PAID order and clear cart inside a single ACID transaction.

        If any step raises an exception (including `after_order_insert_hook` used in rollback tests),
        the transaction is rolled back cleanly and the user's cart remains untouched.
        """
        uid = _validate_uuid(user_id, "user_id")
        channel = 1 if int(sales_channel_id) == 1 else 2
        order_id = str(uuid.uuid4())

        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT customer_id FROM app_users WHERE user_id = %s", (uid,))
                u_row = cur.fetchone()
                if u_row is None:
                    raise UserNotFoundError(f"User '{uid}' not found.")
                customer_id = str(u_row[0])

                cur.execute(
                    """
                    SELECT article_id, quantity, unit_price
                    FROM app_cart_items
                    WHERE user_id = %s
                    ORDER BY cart_item_id ASC
                    FOR UPDATE
                    """,
                    (uid,),
                )
                cart_rows = cur.fetchall() or []
                if not cart_rows:
                    raise EmptyCartError("Cart is empty; cannot create order.")

                order_items = [
                    self._enrich_line_item(str(r[0]).strip(), int(r[1]), float(r[2]), catalog_store)
                    for r in cart_rows
                ]
                total_amount = round(sum(it["subtotal"] for it in order_items), 4)

                cur.execute(
                    """
                    INSERT INTO app_orders (order_id, user_id, total_amount, sales_channel_id, status)
                    VALUES (%s, %s, %s, %s, 'PAID')
                    RETURNING created_at
                    """,
                    (order_id, uid, total_amount, channel),
                )
                created_row = cur.fetchone()
                created_at = _format_iso(created_row[0] if created_row else datetime.now(timezone.utc))

                if after_order_insert_hook is not None:
                    after_order_insert_hook()

                for it in order_items:
                    cur.execute(
                        """
                        INSERT INTO app_order_items (order_id, article_id, quantity, unit_price)
                        VALUES (%s, %s, %s, %s)
                        """,
                        (order_id, it["article_id"], it["quantity"], it["unit_price"]),
                    )

                cur.execute("DELETE FROM app_cart_items WHERE user_id = %s", (uid,))

            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

        order_dict = {
            "order_id": order_id,
            "user_id": uid,
            "total_amount": round(float(total_amount), 6),
            "sales_channel_id": channel,
            "status": "PAID",
            "created_at": created_at,
            "items": order_items,
        }
        return order_dict, customer_id

    def list_orders(self, user_id: str, catalog_store: Any | None = None) -> dict[str, Any]:
        uid = _validate_uuid(user_id, "user_id")
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT order_id, total_amount, sales_channel_id, status, created_at
                    FROM app_orders
                    WHERE user_id = %s
                    ORDER BY created_at DESC
                    """,
                    (uid,),
                )
                order_rows = cur.fetchall() or []
                orders: list[dict[str, Any]] = []
                for o_row in order_rows:
                    oid = str(o_row[0])
                    cur.execute(
                        """
                        SELECT article_id, quantity, unit_price
                        FROM app_order_items
                        WHERE order_id = %s
                        ORDER BY order_item_id ASC
                        """,
                        (oid,),
                    )
                    item_rows = cur.fetchall() or []
                    items = [
                        self._enrich_line_item(str(r[0]).strip(), int(r[1]), float(r[2]), catalog_store)
                        for r in item_rows
                    ]
                    orders.append(
                        {
                            "order_id": oid,
                            "user_id": uid,
                            "total_amount": round(float(o_row[1]), 6),
                            "sales_channel_id": int(o_row[2]),
                            "status": str(o_row[3]),
                            "created_at": _format_iso(o_row[4]),
                            "items": items,
                        }
                    )
        finally:
            conn.close()

        return {"user_id": uid, "orders": orders}

    def get_purchased_article_ids(self, user_id: str) -> set[str]:
        """Return distinct normalized `article_id`s previously purchased by `user_id`."""
        uid = _validate_uuid(user_id, "user_id")
        conn = self._connect()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT DISTINCT oi.article_id
                    FROM app_order_items oi
                    JOIN app_orders o ON o.order_id = oi.order_id
                    WHERE o.user_id = %s
                    """,
                    (uid,),
                )
                rows = cur.fetchall() or []
        finally:
            conn.close()

        purchased: set[str] = set()
        for r in rows:
            try:
                purchased.add(normalize_article_id(str(r[0]).strip()))
            except ValueError:
                continue
        return purchased
