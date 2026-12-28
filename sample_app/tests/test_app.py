from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from sample_app.main import app, service
from sample_app.service import ItemNotFoundError, ItemService


@pytest.fixture(autouse=True)
def reset_store() -> None:
    service.clear()


def test_service_crud_and_validation() -> None:
    store = ItemService()
    created = store.create_item("Write spec", description="Draft M1", status="todo")
    assert created.id == 1
    assert created.title == "Write spec"
    assert created.status == "todo"

    store.create_item("Build API", status="in_progress")
    assert len(store.list_items()) == 2
    assert [i.id for i in store.list_items(status="in_progress")] == [2]

    updated = store.update_item(1, status="done", title="Final spec")
    assert updated.status == "done"
    assert updated.title == "Final spec"

    with pytest.raises(ValueError):
        store.create_item("   ")
    with pytest.raises(ValueError):
        store.create_item("Bad status", status="blocked")
    with pytest.raises(ValueError):
        store.update_item(1, title="  ")
    with pytest.raises(ItemNotFoundError):
        store.update_item(999, status="done")


def test_api_health_and_items_lifecycle() -> None:
    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json() == {"status": "ok"}

    assert client.get("/items").json() == []

    create_resp = client.post(
        "/items",
        json={"title": "Add pagination", "description": "Workshop issue", "status": "todo"},
    )
    assert create_resp.status_code == 201
    item = create_resp.json()
    assert item["id"] == 1
    assert item["title"] == "Add pagination"
    assert item["status"] == "todo"

    client.post("/items", json={"title": "Ship release", "status": "done"})
    filtered = client.get("/items", params={"status": "done"})
    assert filtered.status_code == 200
    assert len(filtered.json()) == 1
    assert filtered.json()[0]["title"] == "Ship release"

    patch_resp = client.patch("/items/1", json={"status": "in_progress", "title": "Add cursor pagination"})
    assert patch_resp.status_code == 200
    assert patch_resp.json()["status"] == "in_progress"
    assert patch_resp.json()["title"] == "Add cursor pagination"


def test_api_error_responses() -> None:
    client = TestClient(app)

    missing = client.patch("/items/404", json={"status": "done"})
    assert missing.status_code == 404

    blank_title = client.post("/items", json={"title": "   "})
    assert blank_title.status_code == 422

    bad_status = client.post("/items", json={"title": "Valid", "status": "invalid"})
    assert bad_status.status_code == 422

    blank_priority = client.post("/items", json={"title": "Valid", "priority": "   "})
    assert blank_priority.status_code == 422


def test_service_priority_filtering_and_validation() -> None:
    store = ItemService()
    item_default = store.create_item("Default priority")
    assert item_default.priority == "medium"

    item_high_1 = store.create_item("Urgent bug", status="todo", priority="High")
    item_high_2 = store.create_item("Security patch", status="done", priority="high")
    item_low = store.create_item("Refactor docs", status="todo", priority="low")

    assert item_high_1.priority == "high"
    assert len(store.list_items()) == 4
    assert len(store.list_items(priority=None)) == 4
    assert len(store.list_items(priority="")) == 4
    assert len(store.list_items(priority="   ")) == 4

    assert [i.id for i in store.list_items(priority="high")] == [item_high_1.id, item_high_2.id]
    assert [i.id for i in store.list_items(priority="HIGH")] == [item_high_1.id, item_high_2.id]
    assert [i.id for i in store.list_items(priority="low")] == [item_low.id]
    assert store.list_items(priority="nonexistent") == []
    assert [i.id for i in store.list_items(status="todo", priority="high")] == [item_high_1.id]

    updated = store.update_item(item_low.id, priority="HIGH")
    assert updated.priority == "high"
    assert len(store.list_items(priority="high")) == 3

    with pytest.raises(ValueError):
        store.create_item("Empty priority", priority="  ")
    with pytest.raises(ValueError):
        store.update_item(item_default.id, priority="  ")


def test_api_priority_filtering() -> None:
    client = TestClient(app)

    # Seed items with different priorities (2 high, 1 low)
    r1 = client.post("/items", json={"title": "Outage fix", "status": "todo", "priority": "high"})
    r2 = client.post("/items", json={"title": "DB failover", "status": "done", "priority": "high"})
    r3 = client.post("/items", json={"title": "Update README", "status": "todo", "priority": "low"})
    assert r1.status_code == 201
    assert r2.status_code == 201
    assert r3.status_code == 201

    # No filter: returns all seeded items
    all_resp = client.get("/items")
    assert all_resp.status_code == 200
    assert len(all_resp.json()) == 3

    # Active filter: priority=high returns exactly the 2 high items
    high_resp = client.get("/items", params={"priority": "high"})
    assert high_resp.status_code == 200
    high_items = high_resp.json()
    assert len(high_items) == 2
    assert {item["title"] for item in high_items} == {"Outage fix", "DB failover"}
    assert all(item["priority"] == "high" for item in high_items)

    # Case-insensitive query matching
    upper_resp = client.get("/items", params={"priority": "HIGH"})
    assert upper_resp.status_code == 200
    assert len(upper_resp.json()) == 2

    # Combined status + priority filter
    combined_resp = client.get("/items", params={"status": "todo", "priority": "high"})
    assert combined_resp.status_code == 200
    assert [item["title"] for item in combined_resp.json()] == ["Outage fix"]

    # Non-matching/empty result
    none_resp = client.get("/items", params={"priority": "nonexistent_priority"})
    assert none_resp.status_code == 200
    assert none_resp.json() == []

    # Empty priority query string is ignored safely and returns all items
    empty_resp = client.get("/items?priority=")
    assert empty_resp.status_code == 200
    assert len(empty_resp.json()) == 3

