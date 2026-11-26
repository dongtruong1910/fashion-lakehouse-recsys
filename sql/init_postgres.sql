-- sql/init_postgres.sql — ACID OLTP Schema for Fashion E-Commerce Demo (DATA_CONTRACTS.md Section 6)
-- Executed automatically on first PostgreSQL 16 container startup via /docker-entrypoint-initdb.d/

CREATE TABLE IF NOT EXISTS app_users (
    user_id UUID PRIMARY KEY,
    username VARCHAR(64) UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    customer_id VARCHAR(64) UNIQUE NOT NULL,
    age SMALLINT,
    age_bucket VARCHAR(16),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS app_cart_items (
    cart_item_id BIGSERIAL PRIMARY KEY,
    user_id UUID NOT NULL REFERENCES app_users(user_id) ON DELETE CASCADE,
    article_id CHAR(10) NOT NULL,
    quantity INT NOT NULL CHECK (quantity > 0),
    unit_price NUMERIC(10, 4) NOT NULL DEFAULT 0,
    added_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (user_id, article_id)
);

CREATE TABLE IF NOT EXISTS app_orders (
    order_id UUID PRIMARY KEY,
    user_id UUID NOT NULL REFERENCES app_users(user_id) ON DELETE RESTRICT,
    total_amount NUMERIC(12, 4) NOT NULL CHECK (total_amount >= 0),
    sales_channel_id SMALLINT NOT NULL DEFAULT 2 CHECK (sales_channel_id IN (1, 2)),
    status VARCHAR(24) NOT NULL DEFAULT 'PAID',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS app_order_items (
    order_item_id BIGSERIAL PRIMARY KEY,
    order_id UUID NOT NULL REFERENCES app_orders(order_id) ON DELETE CASCADE,
    article_id CHAR(10) NOT NULL,
    quantity INT NOT NULL CHECK (quantity > 0),
    unit_price NUMERIC(10, 4) NOT NULL CHECK (unit_price >= 0)
);

CREATE INDEX IF NOT EXISTS idx_cart_user_id ON app_cart_items(user_id);
CREATE INDEX IF NOT EXISTS idx_orders_user_created ON app_orders(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_order_items_order_id ON app_order_items(order_id);
