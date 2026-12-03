"""Product photos for the demo: which products are wanted, which image is picked, and the map's loader."""

import json
import sqlite3

from cartblanche.env.images import collect, load, pick_image, wanted_products

URL = "https://m.media-amazon.com/images/I/"


def test_load_falls_back_to_an_empty_map(tmp_path):
    assert load(tmp_path / "missing.json") == {}
    bad = tmp_path / "bad.json"
    bad.write_text("not json")
    assert load(bad) == {}
    bad.write_text("[1, 2]")
    assert load(bad) == {}


def test_load_looks_up_photos_and_keeps_only_https_urls(tmp_path):
    path = tmp_path / "images.json"
    path.write_text(json.dumps({"B01": URL + "a.jpg", "B02": "javascript:alert(1)", "B03": 7}))
    assert load(path) == {"B01": URL + "a.jpg"}


def test_pick_image_prefers_the_first_large():
    images = [{"thumb": URL + "t1.jpg", "hi_res": URL + "h1.jpg", "large": URL + "l1.jpg"},
              {"large": URL + "l2.jpg"}]
    assert pick_image(images) == URL + "l1.jpg"
    assert pick_image([{"thumb": URL + "t.jpg", "hi_res": None, "large": None}]) == URL + "t.jpg"
    assert pick_image([]) is None and pick_image(None) is None


def test_collect_keeps_only_wanted_products_with_a_photo():
    meta = [json.dumps({"parent_asin": "B01", "images": [{"large": URL + "a.jpg"}]}).encode(),
            json.dumps({"parent_asin": "B02", "images": [{"large": URL + "b.jpg"}]}).encode(),
            json.dumps({"parent_asin": "B03", "images": []}).encode()]
    assert collect(meta, {"B01", "B03"}) == {"B01": URL + "a.jpg"}


def test_wanted_products_are_shelves_and_store_users_histories(tmp_path):
    (tmp_path / "beauty.jsonl").write_text(json.dumps({"shelf": ["P1", "P2"]}) + "\n")
    (tmp_path / "beauty_other.jsonl").write_text(json.dumps({"shelf": ["P2", "P3"]}) + "\n\n")
    db = tmp_path / "store.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE users (id TEXT)")
    conn.execute("CREATE TABLE reviews (product_id TEXT, user_id TEXT)")
    conn.execute("INSERT INTO users VALUES ('u1')")
    conn.executemany("INSERT INTO reviews VALUES (?, ?)", [("H1", "u1"), ("X9", "someone-else")])
    conn.commit()
    conn.close()
    assert wanted_products(tmp_path, db) == {"P1", "P2", "P3", "H1"}
    assert wanted_products(tmp_path, tmp_path / "no-store.sqlite") == {"P1", "P2", "P3"}
