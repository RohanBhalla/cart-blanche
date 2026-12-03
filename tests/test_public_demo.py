"""The public demo's preparation finds every search query in the saved model answers."""

import json

from cartblanche.eval.public_demo import search_queries


def test_search_queries_come_from_saved_tool_calls(tmp_path):
    def save(name, calls):
        msg = {"role": "assistant", "content": None, "tool_calls": calls}
        (tmp_path / f"{name}.json").write_text(json.dumps({"choices": [{"message": msg}]}))

    call = lambda name, args: {"function": {"name": name, "arguments": args}}  # noqa: E731
    save("a", [call("search_products", json.dumps({"query": "body lotion"})), call("get_product", '{"product_id": "p1"}')])
    save("b", [call("search_products", {"query": "dry skin cream", "filters": {"max_price": 20}})])
    save("c", [call("search_products", "not json")])
    (tmp_path / "d.json").write_text("{broken")
    (tmp_path / "e.json").write_text(json.dumps({"choices": [{"message": {"content": "BUY"}}]}))
    assert search_queries(tmp_path) == {"body lotion", "dry skin cream"}
