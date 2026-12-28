from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime

VALID_STATUSES = ("todo", "in_progress", "done")


class ItemNotFoundError(KeyError):
    """Raised when an item ID does not exist."""


@dataclass
class Item:
    id: int
    title: str
    description: str
    status: str
    created_at: str
    priority: str = "medium"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class ItemService:
    """In-memory item store with validation."""

    # shortcut: in-memory dict store for PoC, replace with persistent DB for production
    def __init__(self) -> None:
        self._items: dict[int, Item] = {}
        self._next_id = 1

    def list_items(
        self,
        status: str | None = None,
        priority: str | None = None,
    ) -> list[Item]:
        if status is not None and status not in VALID_STATUSES:
            raise ValueError(f"Invalid status: {status}")
        items = list(self._items.values())
        if status is not None:
            items = [item for item in items if item.status == status]
        if priority is not None:
            clean_priority = priority.strip().lower()
            if clean_priority:
                items = [
                    item
                    for item in items
                    if item.priority.strip().lower() == clean_priority
                ]
        return items

    def get_item(self, item_id: int) -> Item:
        item = self._items.get(item_id)
        if item is None:
            raise ItemNotFoundError(f"Item {item_id} not found")
        return item

    def create_item(
        self,
        title: str,
        description: str = "",
        status: str = "todo",
        priority: str = "medium",
    ) -> Item:
        clean_title = title.strip()
        if not clean_title:
            raise ValueError("Title must not be empty")
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid status: {status}")
        clean_priority = priority.strip().lower()
        if not clean_priority:
            raise ValueError("Priority must not be empty")

        item = Item(
            id=self._next_id,
            title=clean_title,
            description=description.strip(),
            status=status,
            created_at=datetime.now(UTC).isoformat(),
            priority=clean_priority,
        )
        self._items[item.id] = item
        self._next_id += 1
        return item

    def update_item(
        self,
        item_id: int,
        *,
        title: str | None = None,
        description: str | None = None,
        status: str | None = None,
        priority: str | None = None,
    ) -> Item:
        item = self.get_item(item_id)
        if title is not None:
            clean_title = title.strip()
            if not clean_title:
                raise ValueError("Title must not be empty")
            item.title = clean_title
        if description is not None:
            item.description = description.strip()
        if status is not None:
            if status not in VALID_STATUSES:
                raise ValueError(f"Invalid status: {status}")
            item.status = status
        if priority is not None:
            clean_priority = priority.strip().lower()
            if not clean_priority:
                raise ValueError("Priority must not be empty")
            item.priority = clean_priority
        return item

    def clear(self) -> None:
        self._items.clear()
        self._next_id = 1
