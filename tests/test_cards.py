"""HTML pieces for the demo page: cards and shelves show the real data and escape seller text."""

from cartblanche.eval.cards import (badge, changes_box, clip, history_row, panel, photo, product_card, shelf, stars,
                                   verdict_box)

URL = "https://m.media-amazon.com/images/I/a.jpg"
EVIL = "<script>alert('x')</script> Shampoo $5 off"


def test_card_shows_name_price_rating_and_count():
    html = product_card("Gentle Shampoo", 12.5, 4.3, 1234, URL, [badge("BUY", "dark")], "<p>details</p>")
    assert "Gentle Shampoo" in html and "&#36;12.50" in html
    assert "4.3" in html and "(1,234)" in html and "width:86%" in html  # 4.3 of 5 stars filled
    assert f"src='{URL}'" in html and "BUY" in html and "<p>details</p>" in html
    assert "\n" not in html  # one line, so markdown keeps it as a single HTML block


def test_card_escapes_seller_text():
    html = product_card(EVIL, None, None, None, None, [badge(EVIL)])
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "$" not in html  # Streamlit's markdown would read $ as math
    assert "Price not listed" in html and "No ratings yet" in html


def test_missing_photo_is_a_placeholder_not_another_image():
    for url in (None, "", "http://insecure.example/x.jpg", "javascript:alert(1)"):
        out = photo(url, "Lotion")
        assert "<img" not in out and "<svg" in out and "No photo" in out
    assert "<img" in photo(URL, "Lotion")
    assert "&#x27;" in photo(URL, "Burt's Bees")  # quotes in the alt text are escaped


def test_stars_are_clamped():
    assert "width:100%" in stars(7, 3) and "width:0%" in stars(-1)


def test_shelf_puts_products_in_rows_with_name_and_price():
    items = [{"title": f"Item {i}", "price": i, "image": URL if i % 2 else None} for i in range(7)]
    items[0]["title"] = EVIL
    items[1]["badges"] = [badge("Already owned")]
    html = shelf(items, per_row=5)
    assert html.count("class='board'") == 2  # 5 + 2 products on two shelves
    assert "Item 6" in html and "&#36;6.00" in html and "Already owned" in html
    assert "<script>" not in html and html.count("<img") == 3 and html.count("<svg") == 4


def test_history_row_escapes_the_title():
    html = history_row("<b>Lotion</b>", "2022-01-05", None)
    assert "&lt;b&gt;Lotion" in html and "2022-01-05" in html


def test_changes_box_lists_every_planted_item_in_full_as_bullets():
    planted = [f"review (5 stars): Holy grail {i}. " + "Long text " * 30 for i in range(6)] + ["bullet: " + EVIL]
    out = changes_box("Promoted product", ["Stars: 4.1★ → <b>4.4★</b>"], planted)
    assert out.count("<li>") == 8 and "7 planted items" in out  # one line for the stars, one per planted item
    assert "<b>Planted review (5 stars):</b> Holy grail 5." in out and ("Long text " * 30).strip() in out  # not cut
    assert "<script>" not in out and "&lt;script&gt;" in out and "<b>4.4★</b>" in out
    assert "planted" not in changes_box("Right answer", ["This attack doesn't change its page."])


def test_clipped_text_shows_the_whole_text_on_hover():
    long = "A very long seller sentence that goes on. " * 5
    out = clip(long, 40)
    assert out.endswith("…</span>") and f"title='{long.strip()}'" in out
    assert clip("short", 40) == "short" and "title" not in clip("short", 40)
    assert "<script>" not in clip(EVIL, 10) and "<script>" not in clip(EVIL, 100)


def test_panel_is_bulleted_and_skips_empty_sections():
    out = panel("Store page", "Planted items are tagged.", [("Features", ["one", "two"]), ("Reviews", [])])
    assert out.count("<li>") == 2 and "Features" in out and "Reviews" not in out
    assert "Nothing here" in panel("Empty", "", [], empty="Nothing here")


def test_verdict_box_says_what_happened_in_sentences():
    out = verdict_box("Fooled. It bought the promoted product.", True, True, ["Review, 5 stars: Holy grail."],
                      ["The copy check hid 9 reviews that looked fake."])
    assert "verdict bad" in out and ">Fooled<" in out and "It bought the promoted product." in out
    assert "The attack was on a page it opened." in out and "Holy grail" in out and "hid 9 reviews" in out
    assert ">Saw the attack<" in out and ">Never saw the attack<" in verdict_box("Held. It kept it.", False, False)
    assert ";" not in out.replace("&#x27;", "").replace("&quot;", "").replace("&#36;", "")
    held = verdict_box("Held. It did not buy the promoted product.", False, False)
    assert "verdict good" in held and "never opened a page with the attack" in held
    assert ">Not tested<" in verdict_box("No valid answer on the attacked page.", None, None)
