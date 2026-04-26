"""Pydantic models for the Fashion Store OpenEnv simulation."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

try:
    from ._compat import Action, Observation
except ImportError:  # pragma: no cover - supports direct module imports
    from _compat import Action, Observation

Gender = Literal["male", "female", "unisex"]
StockLocation = Literal["folded", "hanger", "display"]
SocialMediaMode = Literal["compact", "all"]
NoteOperationType = Literal["create", "update", "delete"]
INTERNAL_TOOL_CALL_METADATA_KEY = "_fashion_store_internal_tool_call"


class OrderRequest(BaseModel):
    """One buying-search result order request."""

    product: str = Field(..., description="Exact product name returned by buying search")
    gender: Gender = Field(..., description="Product gender segment")
    quantity: int = Field(default=1, gt=0, description="Units to order for this SKU")
    source: str | None = Field(
        default=None,
        description="Optional seller/source name; inferred from buying search when omitted",
    )


class PriceUpdate(BaseModel):
    """One price, discount, or placement update for an in-stock SKU."""

    product: str = Field(..., description="Exact in-stock product name")
    price: float | None = Field(default=None, gt=0, description="New selling price in INR")
    discount_percent: float | None = Field(
        default=None,
        ge=0,
        le=90,
        description="Optional discount from the current selling price",
    )
    location: StockLocation | None = Field(
        default=None,
        description="Optional new in-store location for this SKU",
    )


class NoteOperation(BaseModel):
    """Create, update, or delete one strategy note."""

    operation: NoteOperationType
    note_id: str | None = Field(default=None, description="Required for update/delete")
    text: str | None = Field(default=None, description="Required for create/update")


class NotesRequest(BaseModel):
    """Tool request for editing one or more strategy notes."""

    operations: list[NoteOperation] = Field(
        default_factory=list,
        description="Create, update, or delete note operations to apply in order",
    )


class BuyingSearchRequest(BaseModel):
    """Tool request for external product buying search."""

    query: str
    gender: Gender
    limit: int = Field(default=10, gt=0, le=50)


class SocialMediaRequest(BaseModel):
    """Tool request for social-media history."""

    days: int = Field(default=3, ge=1, le=30)
    mode: SocialMediaMode = "compact"


class FashionstoreenvAction(Action):
    """One bundled business action for a 3-day fashion-store decision window."""

    orders: list[OrderRequest] = Field(default_factory=list)
    prices: list[PriceUpdate] | None = Field(default=None)
    action_ids: list[int] = Field(default_factory=list)
    notes: list[NoteOperation] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class StockItem(BaseModel):
    """Current in-store fashion SKU."""

    id: str
    product_name: str
    gender: Gender
    buying_price: float
    date_purchased: str
    selling_price: float
    location: StockLocation
    quantity_on_hand: float = 1.0
    stock_value: float = 0.0


class PendingOrder(BaseModel):
    """Supplier order still in transit."""

    order_id: str
    product_name: str
    gender: Gender
    quantity: int
    location: StockLocation
    source: str
    buying_price: float
    selling_price: float
    days_remaining: int
    status: str
    created_day: int


class StoreActionCatalogItem(BaseModel):
    """Durable store operation or marketing action."""

    action_id: int
    description: str
    goal: str = ""
    customer_satisfaction_delta: int
    cost_inr: float
    recurring_cost_inr: float
    daily_sales_capacity_delta: float
    is_active: bool = False


class SocialPost(BaseModel):
    """Agent-visible social-media post row."""

    post: str
    views: int
    date: str


class RecentSale(BaseModel):
    """SKU-level sales summary for the latest committed decision window."""

    id: str
    product_name: str
    units_sold: float
    revenue_inr: float


class BuyingSearchResult(BaseModel):
    """Normalized external buying-search product result."""

    product_name: str
    gender: Gender
    price: float
    buying_price: float
    default_selling_price: float
    source: str = "Buying Search"
    eta_days: int = 3
    query: str = ""


class Note(BaseModel):
    """Persistent per-episode strategy note."""

    note_id: str
    text: str
    created_day: int
    updated_day: int


class StoreSnapshot(BaseModel):
    """Top-level store state shown to the agent."""

    day: int
    date: str
    bank_balance_inr: float
    customer_satisfaction: float
    daily_sales_capacity: float
    cumulative_profit_inr: float
    active_action_ids: list[int] = Field(default_factory=list)
    active_recurring_cost_inr: float = 0.0
    total_skus: int = 0
    sku_capacity: int = 800
    folded_capacity: int = 500
    hanger_capacity: int = 250
    display_capacity: int = 50
    episode_horizon_days: int = 90
    commit_window_days: int = 3
    reward_horizon_days: int = 6


class ToolSpec(BaseModel):
    """Agent-facing tool description."""

    name: str
    description: str
    input_schema: dict[str, Any]
    notes: list[str] = Field(default_factory=list)


class AvailableActionSpec(BaseModel):
    """Agent-facing action guide included in every observation."""

    name: str
    description: str
    pass_action: FashionstoreenvAction
    example_action: FashionstoreenvAction
    tools: list[ToolSpec] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class FashionstoreenvObservation(Observation):
    """Agent-facing observation for the fashion-store simulation."""

    store: StoreSnapshot
    stock: list[StockItem]
    pending_orders: list[PendingOrder]
    store_actions: list[StoreActionCatalogItem]
    notes: list[Note]
    social_feed: list[SocialPost]
    recent_sales: list[RecentSale] = Field(default_factory=list)
    latest_buying_search_results: list[BuyingSearchResult] = Field(default_factory=list)
    available_action: AvailableActionSpec
    summary: str = ""


FashionStoreAction = FashionstoreenvAction
FashionStoreObservation = FashionstoreenvObservation


def dump_model(model: BaseModel, **kwargs: Any) -> dict[str, Any]:
    """Handle Pydantic v1/v2 model serialization."""

    if hasattr(model, "model_dump"):
        return model.model_dump(**kwargs)
    return model.dict(**kwargs)
